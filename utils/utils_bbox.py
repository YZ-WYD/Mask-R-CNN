# ---------------------------------------------
#  postprocess.py  完整 PyTorch 版（无壳，直接可用）
# ---------------------------------------------
import torch
import torch.nn.functional as F
from torch import Tensor
from typing import Tuple, Optional, List
import numpy as np
from utils.utils import _resize   # 前面已给出 torch 版


# ---------------------------------------------
#  unmold_mask
# ---------------------------------------------
def unmold_mask(mask: Tensor, bbox: Tensor, image_shape: Tuple[int, int]) -> Tensor:
    """
    mask: [H, W]          0~1  Tensor
    bbox: [4]             y1,x1,y2,x2  绝对坐标
    image_shape: (H_ori, W_ori)
    返回: [H_ori, W_ori]  0~1  Tensor
    """
    y1, x1, y2, x2 = bbox.round().int().tolist()
    h_box, w_box = y2 - y1, x2 - x1
    if h_box <= 0 or w_box <= 0:
        return torch.zeros(image_shape, dtype=mask.dtype, device=mask.device)

    mask_resized = _resize(mask.unsqueeze(0).unsqueeze(0),
                           (h_box, w_box),
                           order=1).squeeze()

    full_mask = torch.zeros(image_shape, dtype=mask.dtype, device=mask.device)
    full_mask[y1:y2, x1:x2] = mask_resized
    return full_mask


# ---------------------------------------------
#  norm_boxes
# ---------------------------------------------
def norm_boxes(boxes: Tensor, shape: Tuple[int, int]) -> Tensor:
    """
    boxes: [N, 4]  绝对坐标
    shape: (H, W)
    返回: [N, 4]  0~1
    """
    h, w = shape
    scale = torch.tensor([h - 1, w - 1, h - 1, w - 1], device=boxes.device, dtype=boxes.dtype)
    shift = torch.tensor([0, 0, 1, 1], device=boxes.device, dtype=boxes.dtype)
    return (boxes - shift) / scale


# ---------------------------------------------
#  denorm_boxes
# ---------------------------------------------
def denorm_boxes(boxes: Tensor, shape: Tuple[int, int]) -> Tensor:
    """
    boxes: [N, 4]  0~1
    shape: (H, W)
    返回: [N, 4]  绝对坐标 + round
    """
    h, w = shape
    scale = torch.tensor([h - 1, w - 1, h - 1, w - 1], device=boxes.device, dtype=boxes.dtype)
    shift = torch.tensor([0, 0, 1, 1], device=boxes.device, dtype=boxes.dtype)
    return torch.round(boxes * scale + shift).int()


# ---------------------------------------------
#  postprocess
# ---------------------------------------------
def postprocess(detections: Tensor, mrcnn_mask: Tensor,
                image_shape: Tuple[int, int], input_shape: Tuple[int, int],
                window: Tensor) -> Tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """
    detections: [N, 6]  (y1,x1,y2,x2,class_id,score)
    mrcnn_mask:  [N, H, W, num_classes]  0~1
    image_shape: 原始图高宽 (H_ori, W_ori)
    input_shape: 网络输入高宽 (H_in,  W_in)
    window:      4  绝对坐标 (y1,x1,y2,x2) 在输入图上的裁剪窗口

    返回:
        box_thre:    [K, 4]  绝对坐标
        class_thre:  [K]     得分
        class_ids:   [K]     类别索引（已-1去背景）
        masks_arg:   [H_ori, W_ori]  每个像素所属实例id
        masks_sig:   [H_ori, W_ori, K]  bool  每个实例的mask
    """
    # 去掉 padding
    zero_ix = torch.where(detections[:, 4] == 0)[0]
    N = zero_ix[0] if zero_ix.numel() > 0 else detections.shape[0]
    if N == 0:
        return (torch.empty((0, 4), device=detections.device),
                torch.empty(0, device=detections.device),
                torch.empty(0, dtype=torch.long, device=detections.device),
                torch.zeros(image_shape, dtype=torch.long, device=detections.device),
                torch.zeros(image_shape + (0,), dtype=torch.bool, device=detections.device))

    box_thre = detections[:N, :4]
    class_ids = detections[:N, 4].long()
    class_thre = detections[:N, 5]
    masks = mrcnn_mask[torch.arange(N), :, :, class_ids]  # [N, H, W]

    # 去掉背景（class_id 减 1）
    class_ids = class_ids - 1

    # 将框坐标从输入图窗口还原到原图
    wy1, wx1, wy2, wx2 = norm_boxes(window, input_shape[:2])
    wh, ww = wy2 - wy1, wx2 - wx1
    shift = torch.tensor([wy1, wx1, wy1, wx1], device=box_thre.device)
    scale = torch.tensor([wh, ww, wh, ww], device=box_thre.device)
    box_thre = (box_thre - shift) / scale
    box_thre = denorm_boxes(box_thre, image_shape[:2])

    # 剔除无效框
    keep = (box_thre[:, 2] - box_thre[:, 0]) * (box_thre[:, 3] - box_thre[:, 1]) > 0
    if not keep.any():
        return (torch.empty((0, 4), device=detections.device),
                torch.empty(0, device=detections.device),
                torch.empty(0, dtype=torch.long, device=detections.device),
                torch.zeros(image_shape, dtype=torch.long, device=detections.device),
                torch.zeros(image_shape + (0,), dtype=torch.bool, device=detections.device))

    box_thre = box_thre[keep]
    class_thre = class_thre[keep]
    class_ids = class_ids[keep]
    masks = masks[keep]
    N = class_ids.shape[0]

    # 将 mask 映射回原图
    masks_sigmoid = []
    for i in range(N):
        full_mask = unmold_mask(masks[i], box_thre[i], image_shape)
        masks_sigmoid.append(full_mask)
    masks_sigmoid = torch.stack(masks_sigmoid, dim=-1) if masks_sigmoid else \
        torch.empty(image_shape + (0,), dtype=torch.float32, device=detections.device)

    # 每个像素所属实例 id
    masks_arg = torch.argmax(masks_sigmoid, dim=-1)
    # 二值 mask
    masks_sigmoid = masks_sigmoid > 0.5

    return box_thre, class_thre, class_ids, masks_arg, masks_sigmoid
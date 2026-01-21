# ---------------------------------------------
#  layers.py  修复后：PyTorch 版（无壳，直接可用）
# ---------------------------------------------
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import List, Optional, Tuple, Union
import torchvision.ops


# ========== batch_slice ==========
def batch_slice(inputs: Union[Tensor, List[Tensor]],
                graph_fn,
                batch_size: int,
                names: Optional[List[str]] = None):
    if not isinstance(inputs, list):
        inputs = [inputs]
    outputs = []
    for i in range(batch_size):
        inputs_slice = [x[i] for x in inputs]
        output_slice = graph_fn(*inputs_slice)
        if not isinstance(output_slice, (list, tuple)):
            output_slice = [output_slice]
        outputs.append(output_slice)
    outputs = list(zip(*outputs))
    result = [torch.stack(o, dim=0) for o in outputs]
    return result[0] if len(result) == 1 else result


# ========== apply_box_deltas_graph ==========
def apply_box_deltas_graph(boxes: Tensor, deltas: Tensor) -> Tensor:
    height = boxes[:, 2] - boxes[:, 0]
    width  = boxes[:, 3] - boxes[:, 1]
    center_y = boxes[:, 0] + 0.5 * height
    center_x = boxes[:, 1] + 0.5 * width
    center_y += deltas[:, 0] * height
    center_x += deltas[:, 1] * width
    height *= torch.exp(deltas[:, 2])
    width  *= torch.exp(deltas[:, 3])
    y1 = center_y - 0.5 * height
    x1 = center_x - 0.5 * width
    y2 = y1 + height
    x2 = x1 + width
    return torch.stack([y1, x1, y2, x2], dim=1)


# ========== clip_boxes_graph ==========
def clip_boxes_graph(boxes: Tensor, window: Tensor) -> Tensor:
    wy1, wx1, wy2, wx2 = window[0], window[1], window[2], window[3]
    y1, x1, y2, x2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    y1 = torch.clamp(y1, min=wy1, max=wy2)
    x1 = torch.clamp(x1, min=wx1, max=wx2)
    y2 = torch.clamp(y2, min=wy1, max=wy2)
    x2 = torch.clamp(x2, min=wx1, max=wx2)
    return torch.stack([y1, x1, y2, x2], dim=1)


# ========== ProposalLayer ==========
class ProposalLayer(nn.Module):
    def __init__(self, proposal_count: int, nms_threshold: float, config):
        super().__init__()
        self.config = config
        self.proposal_count = proposal_count
        self.nms_threshold  = nms_threshold

    def forward(self, inputs: List[Tensor]) -> Tensor:
        scores = inputs[0][:, :, 1]
        deltas = inputs[1]
        anchors = inputs[2]
        std = torch.tensor(self.config.RPN_BBOX_STD_DEV, dtype=torch.float32, device=deltas.device)
        deltas = deltas * std.view(1, 1, 4)
        pre_nms_limit = min(self.config.PRE_NMS_LIMIT, anchors.size(1))
        topk_scores, topk_inds = torch.topk(scores, pre_nms_limit, dim=1, largest=True, sorted=True)
        batch_size = anchors.size(0)
        topk_anchors = torch.gather(anchors, 1, topk_inds.unsqueeze(-1).expand(-1, -1, 4))
        topk_deltas  = torch.gather(deltas,  1, topk_inds.unsqueeze(-1).expand(-1, -1, 4))
        refined = batch_slice([topk_anchors, topk_deltas],
                              apply_box_deltas_graph,
                              batch_size,
                              names=["refined_anchors"])
        window = torch.tensor([0., 0., 1., 1.], dtype=torch.float32, device=refined.device)
        clipped = batch_slice(refined,
                              lambda x: clip_boxes_graph(x, window),
                              batch_size,
                              names=["refined_anchors_clipped"])
        proposals = []
        for b in range(batch_size):
            boxes_b = clipped[b]
            scores_b = topk_scores[b]
            keep = torchvision.ops.nms(boxes_b, scores_b, self.nms_threshold)[:self.proposal_count]
            proposals_b = boxes_b[keep]
            pad_num = self.proposal_count - proposals_b.size(0)
            if pad_num > 0:
                proposals_b = F.pad(proposals_b, (0, 0, 0, pad_num), value=0)
            proposals.append(proposals_b.unsqueeze(0))
        return torch.cat(proposals, dim=0)


# ========== log2_graph ==========
def log2_graph(x: Tensor) -> Tensor:
    return torch.log(x) / torch.log(torch.tensor(2.0, device=x.device, dtype=x.dtype))


# ========== parse_image_meta_graph ==========
def parse_image_meta_graph(meta: Tensor) -> dict:
    image_id   = meta[:, 0]
    original_image_shape = meta[:, 1:4]
    image_shape = meta[:, 4:7]
    window      = meta[:, 7:11]
    scale       = meta[:, 11]
    active_class_ids = meta[:, 12:]
    return {
        "image_id": image_id,
        "original_image_shape": original_image_shape,
        "image_shape": image_shape,
        "window": window,
        "scale": scale,
        "active_class_ids": active_class_ids,
    }


# ========== PyramidROIAlign ==========
class PyramidROIAlign(nn.Module):
    def __init__(self, pool_shape):
        super().__init__()
        # 兼容 int
        if isinstance(pool_shape, int):
            pool_shape = (pool_shape, pool_shape)
        self.pool_shape = tuple(pool_shape)

    def forward(self, inputs: List[Tensor]) -> Tensor:
        boxes = inputs[0]
        image_meta = inputs[1]
        feature_maps = inputs[2:]

        B, num_rois, _ = boxes.shape
        device = boxes.device
        dtype = boxes.dtype

        image_shape = parse_image_meta_graph(image_meta)['image_shape'][0]
        image_area = image_shape[0] * image_shape[1]

        y1, x1, y2, x2 = boxes[:, :, 0], boxes[:, :, 1], boxes[:, :, 2], boxes[:, :, 3]
        h = y2 - y1
        w = x2 - x1
        roi_level = torch.log2(torch.sqrt(h * w) / (224.0 / torch.sqrt(image_area)))
        roi_level = torch.floor(roi_level + 4).clamp(2, 5).long()

        pooled = []
        box_to_level = []
        for i, level in enumerate(range(2, 6)):
            fm = feature_maps[i]
            level_mask = roi_level == level
            if level_mask.sum() == 0:
                continue
            ix = torch.where(level_mask)
            level_boxes = boxes[ix[0], ix[1]]
            box_indices = ix[0]
            level_boxes = norm_boxes_graph(level_boxes, image_shape[:2])
            pooled.append(torchvision.ops.roi_align(
                fm, level_boxes, self.pool_shape,
                spatial_scale=1.0, sampling_ratio=-1
            ))
            box_to_level.append(ix[1])

        if len(pooled) == 0:
            C = feature_maps[0].size(1)
            return torch.zeros((B, num_rois, C, self.pool_shape[0], self.pool_shape[1]),
                               device=device, dtype=dtype)

        pooled = torch.cat(pooled, dim=0)
        box_to_level = torch.cat(box_to_level, dim=0)
        _, restore_ix = torch.sort(box_to_level)
        pooled = pooled[restore_ix]

        C = pooled.size(1)
        return pooled.view(B, num_rois, C, self.pool_shape[0], self.pool_shape[1])


# ========== refine_detections_graph ==========
def refine_detections_graph(rois: Tensor, probs: Tensor, deltas: Tensor,
                            window: Tensor, config) -> Tensor:
    class_ids = torch.argmax(probs, dim=1)
    indices = torch.stack([torch.arange(probs.size(0), device=probs.device), class_ids], dim=1)
    class_scores = probs[indices[:, 0], indices[:, 1]]
    deltas_specific = deltas[indices[:, 0], indices[:, 1]]
    refined_rois = apply_box_deltas_graph(rois, deltas_specific * torch.tensor(config.BBOX_STD_DEV, device=deltas.device))
    refined_rois = clip_boxes_graph(refined_rois, window)

    keep = class_ids > 0
    if hasattr(config, 'DETECTION_MIN_CONFIDENCE') and config.DETECTION_MIN_CONFIDENCE:
        conf_keep = class_scores >= config.DETECTION_MIN_CONFIDENCE
        keep = keep & conf_keep
    if keep.sum() == 0:
        return torch.zeros((config.DETECTION_MAX_INSTANCES, 6), device=refined_rois.device)

    refined_rois = refined_rois[keep]
    class_ids = class_ids[keep]
    class_scores = class_scores[keep]

    unique_class_ids = torch.unique(class_ids)
    nms_keep = []
    for cls_id in unique_class_ids:
        cls_mask = class_ids == cls_id
        cls_boxes = refined_rois[cls_mask]
        cls_scores = class_scores[cls_mask]
        cls_keep = torchvision.ops.nms(cls_boxes, cls_scores, config.DETECTION_NMS_THRESHOLD)
        nms_keep.append(cls_keep)

    nms_keep = torch.cat(nms_keep) if len(nms_keep) else torch.empty(0, dtype=torch.long, device=refined_rois.device)
    keep_mask = torch.zeros(class_ids.size(0), dtype=torch.bool, device=class_ids.device)
    keep_mask[nms_keep] = True
    keep = keep_mask & keep

    roi_count = config.DETECTION_MAX_INSTANCES
    class_scores_keep = class_scores[keep]
    num_keep = min(class_scores_keep.size(0), roi_count)
    top_ids = torch.topk(class_scores_keep, k=num_keep, largest=True, sorted=True)[1]
    keep_indices = torch.where(keep)[0][top_ids]

    detections = torch.cat([
        refined_rois[keep_indices],
        class_ids[keep_indices].float().unsqueeze(1),
        class_scores[keep_indices].unsqueeze(1)
    ], dim=1)

    gap = roi_count - detections.size(0)
    if gap > 0:
        detections = F.pad(detections, (0, 0, 0, gap), value=0)
    return detections


# ========== norm_boxes_graph ==========
def norm_boxes_graph(boxes: Tensor, shape: Tensor) -> Tensor:
    h, w = shape[0], shape[1]
    scale = torch.tensor([h, w, h, w], device=boxes.device, dtype=boxes.dtype) - 1.0
    shift = torch.tensor([0., 0., 1., 1.], device=boxes.device, dtype=boxes.dtype)
    return (boxes - shift) / scale


# ========== DetectionLayer ==========
class DetectionLayer(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

    def forward(self, inputs: List[Tensor]) -> Tensor:
        rois = inputs[0]
        mrcnn_class = inputs[1]
        mrcnn_bbox = inputs[2]
        image_meta = inputs[3]

        B = rois.size(0)
        device = rois.device
        m = parse_image_meta_graph(image_meta)
        image_shape = m['image_shape'][0]
        window = norm_boxes_graph(m['window'], image_shape[:2])

        detections_batch = []
        for b in range(B):
            detections = refine_detections_graph(
                rois[b], mrcnn_class[b], mrcnn_bbox[b],
                window[b], self.config
            )
            detections_batch.append(detections.unsqueeze(0))

        return torch.cat(detections_batch, dim=0)
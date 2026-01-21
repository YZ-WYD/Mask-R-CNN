# ---------------------------------------------
#  anchors.py  完整 PyTorch 版（无壳，直接可用）
# ---------------------------------------------
import math
import torch
from torch import Tensor
from utils.utils_bbox import norm_boxes   # 后续你迁完即可，这里先保留原函数


# ---------------------------------------------
#  generate_anchors
# ---------------------------------------------
def generate_anchors(scales, ratios, shape, feature_stride, anchor_stride):
    # ----------------------------------------------------------#
    #   获得所有框的长度和比例的组合
    # ----------------------------------------------------------#
    scales, ratios = torch.meshgrid(torch.as_tensor(scales),
                                    torch.as_tensor(ratios), indexing='ij')
    scales = scales.flatten()
    ratios = ratios.flatten()
    heights = scales / torch.sqrt(ratios)
    widths = scales * torch.sqrt(ratios)

    # ----------------------------------------------------------#
    #   生成网格中心
    # ----------------------------------------------------------#
    shifts_y = torch.arange(0, shape[0], anchor_stride, dtype=torch.float32) * feature_stride
    shifts_x = torch.arange(0, shape[1], anchor_stride, dtype=torch.float32) * feature_stride
    shifts_x, shifts_y = torch.meshgrid(shifts_x, shifts_y, indexing='xy')

    # ----------------------------------------------------------#
    #   获得先验框的中心和宽高
    # ----------------------------------------------------------#
    box_widths, box_centers_x = torch.meshgrid(widths, shifts_x, indexing='xy')
    box_heights, box_centers_y = torch.meshgrid(heights, shifts_y, indexing='xy')

    # ----------------------------------------------------------#
    #   更变格式
    # ----------------------------------------------------------#
    box_centers = torch.stack([box_centers_y, box_centers_x], dim=2).reshape(-1, 2)
    box_sizes = torch.stack([box_heights, box_widths], dim=2).reshape(-1, 2)

    # ----------------------------------------------------------#
    #   计算出(y1, x1, y2, x2)
    # ----------------------------------------------------------#
    boxes = torch.cat([box_centers - 0.5 * box_sizes,
                       box_centers + 0.5 * box_sizes], dim=1)
    return boxes


# ---------------------------------------------
#  generate_pyramid_anchors
# ---------------------------------------------
def generate_pyramid_anchors(scales, ratios, feature_shapes, feature_strides,
                             anchor_stride):
    """
    生成不同特征层的anchors，并利用concatenate进行堆叠
    """
    # ----------------------------------------------------------#
    #   Anchors
    #   [anchor_count, (y1, x1, y2, x2)]
    #   P2对应的scale是32
    #   P3对应的scale是64
    #   P4对应的scale是128
    #   P5对应的scale是256
    #   P6对应的scale是512
    # ----------------------------------------------------------#
    anchors = []
    for i in range(len(scales)):
        anchors.append(generate_anchors(scales[i], ratios, feature_shapes[i],
                                        feature_strides[i], anchor_stride))

    return torch.cat(anchors, dim=0)


# ---------------------------------------------
#  compute_backbone_shapes
# ---------------------------------------------
def compute_backbone_shapes(config, image_shape):
    return torch.tensor(
        [[int(math.ceil(image_shape[0] / stride)),
          int(math.ceil(image_shape[1] / stride))]
         for stride in config.BACKBONE_STRIDES],
        dtype=torch.float32)


# ---------------------------------------------
#  get_anchors
# ---------------------------------------------
def get_anchors(config, image_shape):
    backbone_shapes = compute_backbone_shapes(config, image_shape)
    # 简单内存缓存（同原逻辑）
    anchor_cache = getattr(get_anchors, '_cache', {})
    key = tuple(image_shape)
    if key not in anchor_cache:
        a = generate_pyramid_anchors(
            config.RPN_ANCHOR_SCALES,
            config.RPN_ANCHOR_RATIOS,
            backbone_shapes,
            config.BACKBONE_STRIDES,
            config.RPN_ANCHOR_STRIDE)
        anchor_cache[key] = norm_boxes(a, image_shape[:2])
        get_anchors._cache = anchor_cache
    return anchor_cache[key]
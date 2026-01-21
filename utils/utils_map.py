# ---------------------------------------------
# utils/utils_map.py  ← 已修复 category_id 反向映射 & 负宽高
# ---------------------------------------------
import json
import os
import os.path as osp
import torch
import numpy as np
import pycocotools.mask as mask_util


class Make_json:
    def __init__(self, map_out_path: str, coco_label_map: dict, model2coco: dict = None):
        """
        coco_label_map: COCO原始id → 模型1基标签
        model2coco:     模型0基索引 → COCO原始id（可选，None时内部计算）
        """
        self.map_out_path = map_out_path
        self.bbox_data = []
        self.mask_data = []

        # 如果没有传反向表，就自己算
        if model2coco is None:
            model2coco = {v - 1: k for k, v in coco_label_map.items()}
        self.model2coco = model2coco

    # --------- bbox ---------
    # --------- bbox ---------
    def add_bbox(self, image_id: int, category_id: int, bbox: list, score: float, map_id: bool = True):
        """map_id=False 表示 category_id 已是 COCO 原始 id，无需再映射"""
        if map_id:
            category_id = self.model2coco[int(category_id)]
        bbox = [round(float(x), 2) for x in bbox]  # 保留两位小数
        self.bbox_data.append(
            {
                'image_id': int(image_id),
                'category_id': int(category_id),
                'bbox': bbox,
                'score': float(score)
            }
        )

    # --------- mask ---------
    def add_mask(self, image_id: int, category_id: int, segmentation: np.ndarray, score: float, map_id: bool = True):
        """map_id=False 表示 category_id 已是 COCO 原始 id，无需再映射"""
        if map_id:
            category_id = self.model2coco[int(category_id)]
        rle = mask_util.encode(np.asfortranarray(segmentation.astype(np.uint8)))
        rle['counts'] = rle['counts'].decode('ascii')
        self.mask_data.append(
            {
                'image_id': int(image_id),
                'category_id': int(category_id),
                'segmentation': rle,
                'score': float(score)
            }
        )

    # --------- dump ---------
    def dump(self):
        dump_arguments = [
            (self.bbox_data, osp.join(self.map_out_path, "bbox_detections.json")),
            (self.mask_data, osp.join(self.map_out_path, "mask_detections.json"))
        ]

        for data, path in dump_arguments:
            os.makedirs(osp.dirname(path), exist_ok=True)
            with open(path, 'w') as f:
                json.dump(data, f, indent=2)


def prep_metrics(pred_boxes: torch.Tensor,
                 pred_confs: torch.Tensor,
                 pred_classes: torch.Tensor,
                 pred_masks: np.ndarray,
                 image_id: int,
                 make_json: Make_json):
    # 统一转 numpy
    pred_boxes   = pred_boxes.cpu().numpy() if isinstance(pred_boxes, torch.Tensor) else pred_boxes
    pred_confs   = pred_confs.cpu().numpy() if isinstance(pred_confs, torch.Tensor) else pred_confs
    pred_classes = pred_classes.cpu().numpy().astype(np.int32) if isinstance(pred_classes, torch.Tensor) else pred_classes.astype(np.int32)
    pred_masks   = pred_masks.cpu().numpy() if isinstance(pred_masks, torch.Tensor) else pred_masks

    for i in range(pred_boxes.shape[0]):
        y1, x1, y2, x2 = pred_boxes[i]
        w = abs(x2 - x1)
        h = abs(y2 - y1)
        if w * h > 0:                       # 面积正才保留
            coco_box = np.array([x1, y1, w, h], dtype=np.float32)
            coco_cat_id = [1, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25][pred_classes[i]]
            make_json.add_bbox(image_id, coco_cat_id, coco_box, pred_confs[i], map_id=False)
            make_json.add_mask(image_id, coco_cat_id, pred_masks[:, :, i], pred_confs[i], map_id=False)
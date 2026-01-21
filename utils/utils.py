# ---------------------------------------------
#  dataset.py  ——  零依赖，IDE 不爆红
# ---------------------------------------------
import math
import os.path as osp
import torch
from torch.utils.data import Dataset
from PIL import Image
import numpy as np
from typing import Tuple, List, Optional, Dict, Any
import h5py
import re

# 提前算出 NUM_CLASSES，IDE 不再爆红
def get_classes(classes_path: str):
    with open(classes_path, encoding='utf-8') as f:
        class_names = [c.strip() for c in f.readlines()]
    return class_names, len(class_names)

CLASS_NAMES, NUM_CLASSES = get_classes('model_data/shengwulei_classes.txt')
NUM_CLASSES += 1   # 背景

# ------------------------------------------------------------------
#  工具函数（全部内置，不再 from utils.utils import）
# ------------------------------------------------------------------
def _resize(img: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """numpy 简易 resize（最近邻）"""
    from PIL import Image
    return np.array(Image.fromarray(img).resize(size, Image.NEAREST))

def letterbox_image(image: np.ndarray, max_dim: int):
    """resize + pad 到正方形，返回 image, window, scale, padding, crop"""
    h, w, _ = image.shape
    scale = min(max_dim / h, max_dim / w)
    new_h, new_w = int(h * scale), int(w * scale)
    image = np.array(Image.fromarray(image.astype(np.uint8)).resize((new_w, new_h), Image.BILINEAR))

    pad_top = (max_dim - new_h) // 2
    pad_bot = max_dim - new_h - pad_top
    pad_left = (max_dim - new_w) // 2
    pad_right = max_dim - new_w - pad_left
    image = np.pad(image, ((pad_top, pad_bot), (pad_left, pad_right), (0, 0)), mode='constant')
    window = (pad_top, pad_left, pad_top + new_h, pad_left + new_w)
    return image, window, scale, (pad_top, pad_bot, pad_left, pad_right), None

def letterbox_mask(mask: np.ndarray, scale: float, padding: Tuple[int, int, int, int], crop=None):
    """同步 resize + pad mask"""
    if crop is not None:
        y, x, h, w = crop
        mask = mask[y:y + h, x:x + w, :]
    else:
        p_top, p_bot, p_left, p_right = padding
        mask = np.pad(mask, ((p_top, p_bot), (p_left, p_right), (0, 0)), mode='constant')
    if scale != 1.0:
        h, w = mask.shape[:2]
        mask = np.stack([_resize(mask[:, :, i], (int(h * scale), int(w * scale))) for i in range(mask.shape[2])], axis=2)
    return mask

def preprocess_input(image: np.ndarray) -> np.ndarray:
    """减 ImageNet 均值"""
    mean = np.array([123.7, 116.8, 103.9], dtype=np.float32)
    return image - mean

def compose_image_meta(image_id: int, original_image_shape: Tuple[int, int, int],
                       image_shape: Tuple[int, int, int], window: Tuple[int, int, int, int],
                       scale: float, active_class_ids: np.ndarray) -> np.ndarray:
    """拼成 meta 向量"""
    meta = np.concatenate([
        np.array([image_id], dtype=np.float32),
        np.array(original_image_shape, dtype=np.float32),
        np.array(image_shape, dtype=np.float32),
        np.array(window, dtype=np.float32),
        np.array([scale], dtype=np.float32),
        active_class_ids.astype(np.float32)
    ])
    return meta

# ------------------------------------------------------------------
#  其余辅助（保持原实现）
# ------------------------------------------------------------------
def minimize_mask(bbox: np.ndarray, mask: np.ndarray, mini_shape: Tuple[int, int]) -> np.ndarray:
    mini_mask = np.zeros(mini_shape + (mask.shape[-1],), dtype=bool)
    for i in range(mask.shape[-1]):
        y1, x1, y2, x2 = bbox[i][:4].astype(int)
        m = mask[y1:y2, x1:x2, i]
        if m.size == 0:
            raise Exception("Invalid bounding box with area of zero")
        m = _resize(m, mini_shape)
        mini_mask[:, :, i] = np.around(m).astype(bool)
    return mini_mask

def compute_iou(box: np.ndarray, boxes: np.ndarray, box_area: float, boxes_area: np.ndarray) -> np.ndarray:
    y1 = np.maximum(box[0], boxes[:, 0])
    y2 = np.minimum(box[2], boxes[:, 2])
    x1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[3], boxes[:, 3])
    intersection = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
    union = box_area + boxes_area[:] - intersection[:]
    return intersection / (union + 1e-8)

def compute_overlaps(boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
    area1 = (boxes1[:, 2] - boxes1[:, 0]) * (boxes1[:, 3] - boxes1[:, 1])
    area2 = (boxes2[:, 2] - boxes2[:, 0]) * (boxes2[:, 3] - boxes2[:, 1])
    overlaps = np.zeros((boxes1.shape[0], boxes2.shape[0]))
    for i in range(overlaps.shape[1]):
        overlaps[:, i] = compute_iou(boxes2[i], boxes1, area2[i], area1)
    return overlaps

def build_rpn_targets(image_shape: Tuple[int, int, int],
                      anchors: np.ndarray,
                      gt_class_ids: np.ndarray,
                      gt_boxes: np.ndarray,
                      config) -> Tuple[np.ndarray, np.ndarray]:
    rpn_match = np.zeros([anchors.shape[0]], dtype=np.int32)
    rpn_bbox = np.zeros((config.RPN_TRAIN_ANCHORS_PER_IMAGE, 4))

    crowd_ix = np.where(gt_class_ids < 0)[0]
    if crowd_ix.shape[0] > 0:
        non_crowd_ix = np.where(gt_class_ids > 0)[0]
        crowd_boxes = gt_boxes[crowd_ix]
        gt_class_ids = gt_class_ids[non_crowd_ix]
        gt_boxes = gt_boxes[non_crowd_ix]
        crowd_overlaps = compute_overlaps(anchors, crowd_boxes)
        crowd_iou_max = np.amax(crowd_overlaps, axis=1)
        no_crowd_bool = (crowd_iou_max < 0.001)
    else:
        no_crowd_bool = np.ones([anchors.shape[0]], dtype=bool)

    overlaps = compute_overlaps(anchors, gt_boxes)
    anchor_iou_argmax = np.argmax(overlaps, axis=1)
    anchor_iou_max = overlaps[np.arange(overlaps.shape[0]), anchor_iou_argmax]
    rpn_match[(anchor_iou_max < 0.3) & (no_crowd_bool)] = -1
    gt_iou_argmax = np.argwhere(overlaps == np.max(overlaps, axis=0))[:, 0]
    rpn_match[gt_iou_argmax] = 1
    rpn_match[anchor_iou_max >= 0.7] = 1

    ids = np.where(rpn_match == 1)[0]
    extra = len(ids) - (config.RPN_TRAIN_ANCHORS_PER_IMAGE // 2)
    if extra > 0:
        ids = np.random.choice(ids, extra, replace=False)
        rpn_match[ids] = 0
    ids = np.where(rpn_match == -1)[0]
    extra = len(ids) - (config.RPN_TRAIN_ANCHORS_PER_IMAGE - np.sum(rpn_match == 1))
    if extra > 0:
        ids = np.random.choice(ids, extra, replace=False)
        rpn_match[ids] = 0

    ids = np.where(rpn_match == 1)[0]
    ix = 0
    for i, a in zip(ids, anchors[ids]):
        gt = gt_boxes[anchor_iou_argmax[i]]
        gt_h, gt_w = gt[2] - gt[0], gt[3] - gt[1]
        gt_cy, gt_cx = gt[0] + 0.5 * gt_h, gt[1] + 0.5 * gt_w
        a_h, a_w = a[2] - a[0], a[3] - a[1]
        a_cy, a_cx = a[0] + 0.5 * a_h, a[1] + 0.5 * a_w
        rpn_bbox[ix] = [
            (gt_cy - a_cy) / np.maximum(a_h, 1),
            (gt_cx - a_cx) / np.maximum(a_w, 1),
            np.log(np.maximum(gt_h / np.maximum(a_h, 1), 1e-5)),
            np.log(np.maximum(gt_w / np.maximum(a_w, 1), 1e-5)),
        ]
        rpn_bbox[ix] /= config.RPN_BBOX_STD_DEV
        ix += 1
    return rpn_match, rpn_bbox

def load_image_gt(image: np.ndarray, mask: np.ndarray, boxes: np.ndarray,
                  class_ids: np.ndarray, image_id: int, config, use_mini_mask: bool = False):
    original_shape = image.shape
    image, window, scale, padding, crop = letterbox_image(image, max_dim=config.IMAGE_MAX_DIM)
    mask = letterbox_mask(mask, scale, padding, crop)
    _idx = np.sum(mask, axis=(0, 1)) * (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0]) > 0
    mask = mask[:, :, _idx]
    boxes = boxes[_idx]
    class_ids = class_ids[_idx]
    if use_mini_mask:
        mask = minimize_mask(boxes, mask, config.MINI_MASK_SHAPE)
    active_class_ids = np.zeros(config.NUM_CLASSES)
    active_class_ids[0] = 1
    for cls_id in class_ids:
        active_class_ids[cls_id] = 1
    image_meta = compose_image_meta(image_id, original_shape, image.shape,
                                    window, scale, active_class_ids)
    return image, image_meta, class_ids, boxes, mask

# ------------------------------------------------------------------
#  Dataset
# ------------------------------------------------------------------
class COCODetection(Dataset):
    def __init__(self, image_path: str, coco, anchors: np.ndarray,
                 batch_size: int, config, COCO_LABEL_MAP: dict = None, augmentation=None):
        self.image_path   = image_path
        self.coco         = coco
        self.ids          = list(self.coco.imgToAnns.keys())
        self.anchors      = anchors
        self.batch_size   = batch_size
        self.config       = config
        self.augmentation = augmentation
        if COCO_LABEL_MAP is None:
            self.label_map = get_coco_label_map(coco, CLASS_NAMES)
        else:
            self.label_map = COCO_LABEL_MAP

    def __len__(self):
        return math.ceil(len(self.ids) / float(self.batch_size))

    def __getitem__(self, idx: int):
        # 取一个 batch
        batch_images, batch_image_meta, batch_rpn_match, batch_rpn_bbox = [], [], [], []
        batch_gt_class_ids, batch_gt_boxes, batch_gt_masks = [], [], []

        for i in range(self.batch_size):
            global_idx = (idx * self.batch_size + i) % len(self.ids)
            image, boxes, mask_gt, num_crowds, image_id = self.pull_item(global_idx)

            class_ids   = boxes[:, -1].astype(np.int32)
            boxes_coord = boxes[:, :-1]

            image, image_meta, gt_class_ids, gt_boxes, gt_masks = \
                load_image_gt(image, mask_gt, boxes_coord, class_ids, image_id,
                              self.config, use_mini_mask=self.config.USE_MINI_MASK)

            if np.sum(gt_class_ids > 0) == 0:
                continue

            rpn_match, rpn_bbox = build_rpn_targets(image.shape, self.anchors,
                                                    gt_class_ids, gt_boxes, self.config)

            if gt_boxes.shape[0] > self.config.MAX_GT_INSTANCES:
                ids = np.random.choice(np.arange(gt_boxes.shape[0]),
                                       self.config.MAX_GT_INSTANCES, replace=False)
                gt_class_ids = gt_class_ids[ids]
                gt_boxes     = gt_boxes[ids]
                gt_masks     = gt_masks[:, :, ids]

            batch_images.append(preprocess_input(image.astype(np.float32)))
            batch_image_meta.append(image_meta)
            batch_rpn_match.append(rpn_match[:, np.newaxis])
            batch_rpn_bbox.append(rpn_bbox)
            batch_gt_class_ids.append(
                np.pad(gt_class_ids, (0, self.config.MAX_GT_INSTANCES - gt_class_ids.shape[0])))
            batch_gt_boxes.append(
                np.pad(gt_boxes, ((0, self.config.MAX_GT_INSTANCES - gt_boxes.shape[0]), (0, 0))))
            batch_gt_masks.append(
                np.pad(gt_masks, ((0, 0), (0, 0), (0, self.config.MAX_GT_INSTANCES - gt_masks.shape[2]))))

        # 转 tensor
        batch_images       = torch.from_numpy(np.stack(batch_images, axis=0))
        batch_image_meta   = torch.from_numpy(np.stack(batch_image_meta, axis=0))
        batch_rpn_match    = torch.from_numpy(np.stack(batch_rpn_match, axis=0))
        batch_rpn_bbox     = torch.from_numpy(np.stack(batch_rpn_bbox, axis=0))
        batch_gt_class_ids = torch.from_numpy(np.stack(batch_gt_class_ids, axis=0))
        batch_gt_boxes     = torch.from_numpy(np.stack(batch_gt_boxes, axis=0))
        batch_gt_masks     = torch.from_numpy(np.stack(batch_gt_masks, axis=0))

        inputs = [batch_images, batch_image_meta, batch_rpn_match, batch_rpn_bbox,
                  batch_gt_class_ids, batch_gt_boxes, batch_gt_masks]
        # dummy losses
        targets = [torch.zeros(batch_images.size(0)) for _ in range(5)]
        return inputs, targets

    def pull_item(self, index: int):
        image_id = self.ids[index]
        target   = self.coco.loadAnns(self.coco.getAnnIds(imgIds=image_id))
        target   = [x for x in target if not x.get('iscrowd', 0)]
        crowds   = [x for x in target if x.get('iscrowd', 0)]
        num_crowds = len(crowds)
        target.extend(crowds)

        image_path = osp.join(self.image_path, self.coco.loadImgs(image_id)[0]['file_name'])
        image = Image.open(image_path).convert('RGB')
        image = np.array(image, dtype=np.float32)
        height, width, _ = image.shape

        if len(target) > 0:
            masks = np.array([self.coco.annToMask(obj).reshape(-1) for obj in target], dtype=np.float32)
            masks = masks.reshape((-1, height, width))

            boxes_classes = []
            for obj in target:
                x, y, w, h = obj['bbox']
                final_box = [y, x, y + h, x + w, self.label_map.get(obj['category_id'], 0)]
                boxes_classes.append(final_box)
            boxes_classes = np.array(boxes_classes, dtype=np.float32)
            boxes_classes[:, [0, 2]] /= height
            boxes_classes[:, [1, 3]] /= width
        else:
            masks = np.zeros((0, height, width), dtype=np.float32)
            boxes_classes = np.zeros((0, 5), dtype=np.float32)

        if self.augmentation and len(boxes_classes) > 0:
            image, masks, boxes, labels_dict = self.augmentation(
                image, masks, boxes_classes[:, :4],
                {'num_crowds': num_crowds, 'labels': boxes_classes[:, 4]})
            num_crowds = labels_dict['num_crowds']
            labels = labels_dict['labels']
            if num_crowds > 0:
                labels[-num_crowds:] = -1
            boxes = np.concatenate([boxes, labels[:, None]], axis=-1)
        else:
            boxes = boxes_classes

        masks = np.transpose(masks, (1, 2, 0))
        outboxes = np.zeros_like(boxes)
        outboxes[:, [0, 2]] = boxes[:, [1, 3]] * self.config.IMAGE_SHAPE[0]
        outboxes[:, [1, 3]] = boxes[:, [0, 2]] * self.config.IMAGE_SHAPE[1]
        outboxes[:, 4] = boxes[:, 4]
        outboxes = outboxes.astype(np.int32)
        return image, outboxes, masks, num_crowds, image_id

# ------------------------------------------------------------------
#  collate_fn
# ------------------------------------------------------------------
def collate_fn(batch):
    inputs_list, targets_list = zip(*batch)
    inputs = [torch.cat([inp[i] for inp in inputs_list], dim=0)
              for i in range(len(inputs_list[0]))]
    losses = [torch.cat([loss[i] for loss in targets_list], dim=0)
              for i in range(len(targets_list[0]))]
    return inputs, losses

# ------------------------------------------------------------------
#  AnchorGenerator
# ------------------------------------------------------------------
def make_anchor_generator(anchor_scales, ratios=(0.5, 1.0, 2.0)):
    from torchvision.models.detection.rpn import AnchorGenerator
    return AnchorGenerator(tuple((s,) for s in anchor_scales), (ratios,) * 5)
# ---------------------------------------------------------
#  以下函数原先在 dataset.py，现迁回 utils/utils.py
# ---------------------------------------------------------
def get_classes(classes_path: str):
    """load class names"""
    with open(classes_path, encoding='utf-8') as f:
        class_names = [c.strip() for c in f.readlines()]
    return class_names, len(class_names)

def get_coco_label_map(coco, class_names: List[str]):
    """COCO category_id -> model class_id"""
    coco_cat_index_map = {cat['name']: cat['id'] for cat in coco.cats.values()}
    return {coco_cat_index_map[name]: (i + 1) for i, name in enumerate(class_names)}
# ---------------------------------------------------------
#  兼容旧接口：cvtColor & resize_image
# ---------------------------------------------------------
# ---------------------------------------------------------
#  Bubbliiiing 版原汁原味实现
# ---------------------------------------------------------
import cv2
import numpy as np
from PIL import Image

def cvtColor(image: Image.Image) -> Image.Image:
    """
    将 PIL 图片转换成 RGB 通道
    如果图片是 PNG/RGBA 或者灰度，会被转成 RGB；
    否则原样返回。
    """
    if image.mode != 'RGB':
        image = image.convert('RGB')
    return image


def resize_image(image, config):
    size = config.IMAGE_MAX_DIM
    iw, ih = image.size
    scale = min(size / iw, size / ih)
    nw, nh = int(iw * scale), int(ih * scale)

    image = image.resize((nw, nh), Image.BICUBIC)
    new_image = Image.new('RGB', (size, size), (128, 128, 128))
    new_image.paste(image, ((size - nw) // 2, (size - nh) // 2))

    return np.array(new_image), np.array([nw, nh, iw, ih], dtype=np.float32)
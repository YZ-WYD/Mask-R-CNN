# ---------------------------------------------
#  augment.py  完整 PyTorch 版（无壳，直接可用）
# ---------------------------------------------
import torch
import torch.nn.functional as F
import kornia
from torch import Tensor
from typing import Tuple, Optional, Dict, Any
import random


# ---------------------------------------------
#  工具：Compose
# ---------------------------------------------
class Compose(object):
    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, img: Tensor, masks: Optional[Tensor] = None,
                 boxes: Optional[Tensor] = None,
                 labels: Optional[Dict[str, Tensor]] = None):
        for t in self.transforms:
            img, masks, boxes, labels = t(img, masks, boxes, labels)
        return img, masks, boxes, labels


# ---------------------------------------------
#  ConvertFromInts
# ---------------------------------------------
class ConvertFromInts(object):
    def __call__(self, image: Tensor, masks=None, boxes=None, labels=None):
        # 输入 uint8 0-255 -> float32 0-255
        if image.dtype != torch.float32:
            image = image.float()
        return image, masks, boxes, labels


# ---------------------------------------------
#  ToAbsoluteCoords
# ---------------------------------------------
class ToAbsoluteCoords(object):
    def __call__(self, image: Tensor, masks=None, boxes=None, labels=None):
        # image: [C, H, W]  boxes: [N, 4]  归一化 -> 绝对坐标
        _, H, W = image.shape
        if boxes is not None:
            boxes = boxes.clone()
            boxes[:, [0, 2]] *= W   # x1, x2
            boxes[:, [1, 3]] *= H   # y1, y2
        return image, masks, boxes, labels


# ---------------------------------------------
#  RandomBrightness
# ---------------------------------------------
class RandomBrightness(object):
    def __init__(self, delta=32.0):
        assert 0.0 <= delta <= 255.0
        self.delta = delta

    def __call__(self, image: Tensor, masks=None, boxes=None, labels=None):
        if random.randint(0, 1):
            delta = random.uniform(-self.delta, self.delta)
            image = image + delta
        return image, masks, boxes, labels


# ---------------------------------------------
#  RandomContrast
# ---------------------------------------------
class RandomContrast(object):
    def __init__(self, lower=0.5, upper=1.5):
        self.lower = lower
        self.upper = upper
        assert self.upper >= self.lower, "contrast upper must be >= lower."
        assert self.lower >= 0, "contrast lower must be non-negative."

    def __call__(self, image: Tensor, masks=None, boxes=None, labels=None):
        if random.randint(0, 1):
            alpha = random.uniform(self.lower, self.upper)
            image = image * alpha
        return image, masks, boxes, labels


# ---------------------------------------------
#  ConvertColor
# ---------------------------------------------
class ConvertColor(object):
    def __init__(self, current='RGB', transform='HSV'):
        self.transform = transform
        self.current = current

    def __call__(self, image: Tensor, masks=None, boxes=None, labels=None):
        # image: [C, H, W]  0-255  float32
        if self.current == 'RGB' and self.transform == 'HSV':
            image = kornia.color.rgb_to_hsv(image / 255.0) * 255.0
        elif self.current == 'HSV' and self.transform == 'RGB':
            image = kornia.color.hsv_to_rgb(image / 255.0) * 255.0
        else:
            raise NotImplementedError
        return image, masks, boxes, labels


# ---------------------------------------------
#  RandomSaturation
# ---------------------------------------------
class RandomSaturation(object):
    def __init__(self, lower=0.5, upper=1.5):
        self.lower = lower
        self.upper = upper
        assert self.upper >= self.lower, "contrast upper must be >= lower."
        assert self.lower >= 0, "contrast lower must be non-negative."

    def __call__(self, image: Tensor, masks=None, boxes=None, labels=None):
        # HSV 空间下第 1 通道是饱和度
        if random.randint(0, 1):
            alpha = random.uniform(self.lower, self.upper)
            image[1, :, :] *= alpha
        return image, masks, boxes, labels


# ---------------------------------------------
#  RandomHue
# ---------------------------------------------
class RandomHue(object):
    def __init__(self, delta=18.0):
        assert 0.0 <= delta <= 360.0
        self.delta = delta

    def __call__(self, image: Tensor, masks=None, boxes=None, labels=None):
        # HSV 空间下第 0 通道是色调
        if random.randint(0, 1):
            delta = random.uniform(-self.delta, self.delta)
            image[0, :, :] += delta
            # 把色调循环到 0-360
            image[0, :, :] = torch.remainder(image[0, :, :], 360.0)
        return image, masks, boxes, labels


# ---------------------------------------------
#  PhotometricDistort
# ---------------------------------------------
class PhotometricDistort(object):
    def __init__(self):
        self.rand_brightness = RandomBrightness()
        self.pd = [
            RandomContrast(),
            ConvertColor(current='RGB', transform='HSV'),
            RandomSaturation(),
            RandomHue(),
            ConvertColor(current='HSV', transform='RGB'),
            RandomContrast()
        ]

    def __call__(self, image: Tensor, masks, boxes, labels):
        im = image.clone()
        im, masks, boxes, labels = self.rand_brightness(im, masks, boxes, labels)
        if random.randint(0, 1):
            distort = Compose(self.pd[:-1])
        else:
            distort = Compose(self.pd[1:])
        im, masks, boxes, labels = distort(im, masks, boxes, labels)
        return im, masks, boxes, labels


# ---------------------------------------------
#  Expand
# ---------------------------------------------
class Expand(object):
    def __call__(self, image: Tensor, masks: Optional[Tensor],
                 boxes: Optional[Tensor], labels: Optional[Dict[str, Tensor]]):
        if random.randint(0, 1):
            return image, masks, boxes, labels

        C, H, W = image.shape
        ratio = random.uniform(1, 4)
        left = int(random.uniform(0, W * ratio - W))
        top = int(random.uniform(0, H * ratio - H))

        expand_image = torch.full((C, int(H * ratio), int(W * ratio)),
                                  128.0, dtype=image.dtype, device=image.device)
        expand_image[:, top:top + H, left:left + W] = image
        image = expand_image

        if masks is not None:
            expand_masks = torch.zeros((masks.size(0), int(H * ratio), int(W * ratio)),
                                       dtype=masks.dtype, device=masks.device)
            expand_masks[:, top:top + H, left:left + W] = masks
            masks = expand_masks

        if boxes is not None:
            boxes = boxes.clone()
            boxes[:, [0, 2]] += left
            boxes[:, [1, 3]] += top

        return image, masks, boxes, labels


# ---------------------------------------------
#  RandomSampleCrop
# ---------------------------------------------
class RandomSampleCrop(object):
    def __init__(self):
        self.sample_options = (
            None,
            (0.1, None),
            (0.3, None),
            (0.7, None),
            (0.9, None),
            (None, None)
        )

    def intersect(self, box_a: Tensor, box_b: Tensor) -> Tensor:
        max_xy = torch.min(box_a[:, 2:], box_b[2:])
        min_xy = torch.max(box_a[:, :2], box_b[:2])
        inter = torch.clamp(max_xy - min_xy, min=0)
        return inter[:, 0] * inter[:, 1]

    def jaccard(self, box_a: Tensor, box_b: Tensor) -> Tensor:
        inter = self.intersect(box_a, box_b)
        area_a = (box_a[:, 2] - box_a[:, 0]) * (box_a[:, 3] - box_a[:, 1])
        area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
        union = area_a + area_b - inter
        return inter / (union + 1e-8)

    def __call__(self, image: Tensor, masks: Optional[Tensor],
                 boxes: Optional[Tensor], labels: Optional[Dict[str, Tensor]]):
        C, H, W = image.shape
        while True:
            mode = random.choice(self.sample_options)
            if mode is None:
                return image, masks, boxes, labels

            min_iou, max_iou = mode
            if min_iou is None:
                min_iou = float('-inf')
            if max_iou is None:
                max_iou = float('inf')

            for _ in range(50):
                w = int(random.uniform(0.3 * W, W))
                h = int(random.uniform(0.3 * H, H))
                if h / w < 0.5 or h / w > 2:
                    continue

                left = int(random.uniform(0, W - w))
                top = int(random.uniform(0, H - h))
                rect = torch.tensor([left, top, left + w, top + h], dtype=boxes.dtype, device=boxes.device)

                overlap = self.jaccard(boxes, rect)
                if overlap.min() < min_iou and overlap.max() > max_iou:
                    continue

                current_image = image[:, top:top + h, left:left + w]
                current_masks = masks[:, top:top + h, left:left + w] if masks is not None else None
                current_boxes = boxes.clone()
                current_boxes[:, [0, 2]] -= left
                current_boxes[:, [1, 3]] -= top
                current_boxes[:, [0, 2]] = torch.clamp(current_boxes[:, [0, 2]], 0, w)
                current_boxes[:, [1, 3]] = torch.clamp(current_boxes[:, [1, 3]], 0, h)

                centers = (current_boxes[:, :2] + current_boxes[:, 2:]) / 2.0
                m1 = (rect[0] < centers[:, 0]) * (rect[1] < centers[:, 1])
                m2 = (rect[2] > centers[:, 0]) * (rect[3] > centers[:, 1])
                mask = m1 * m2

                if not mask.any():
                    continue

                current_boxes = current_boxes[mask]
                current_masks = current_masks[mask] if current_masks is not None else None
                if labels is not None:
                    labels['labels'] = labels['labels'][mask]

                return current_image, current_masks, current_boxes, labels


# ---------------------------------------------
#  RandomMirror
# ---------------------------------------------
class RandomMirror(object):
    def __call__(self, image: Tensor, masks: Optional[Tensor],
                 boxes: Optional[Tensor], labels: Optional[Dict[str, Tensor]]):
        _, W = image.shape[1], image.shape[2]
        if random.randint(0, 1):
            image = torch.flip(image, dims=[2])   # 水平翻转
            if masks is not None:
                masks = torch.flip(masks, dims=[2])
            if boxes is not None:
                boxes = boxes.clone()
                boxes[:, [0, 2]] = W - boxes[:, [2, 0]]
        return image, masks, boxes, labels


# ---------------------------------------------
#  Resize
# ---------------------------------------------
class Resize(object):
    def __init__(self, input_shape, resize_gt=True):
        self.resize_gt = resize_gt
        self.input_shape = input_shape  # (H, W)

    def __call__(self, image: Tensor, masks: Optional[Tensor],
                 boxes: Optional[Tensor], labels: Optional[Dict[str, Tensor]]):
        _, H, W = image.shape
        new_H, new_W = self.input_shape
        image = F.interpolate(image.unsqueeze(0), size=(new_H, new_W),
                              mode='bilinear', align_corners=False).squeeze(0)

        if self.resize_gt and masks is not None:
            masks = F.interpolate(masks.unsqueeze(0), size=(new_H, new_W),
                                  mode='nearest').squeeze(0)

        if boxes is not None:
            boxes = boxes.clone()
            boxes[:, [0, 2]] *= (new_W / W)
            boxes[:, [1, 3]] *= (new_H / H)

        return image, masks, boxes, labels


# ---------------------------------------------
#  Pad
# ---------------------------------------------
class Pad(object):
    def __init__(self, input_shape, pad_gt=True):
        self.height = input_shape[0]
        self.width = input_shape[1]
        self.pad_gt = pad_gt

    def __call__(self, image: Tensor, masks: Optional[Tensor],
                 boxes: Optional[Tensor], labels: Optional[Dict[str, Tensor]]):
        C, H, W = image.shape
        expand_image = torch.full((C, self.height, self.width), 128.0,
                                  dtype=image.dtype, device=image.device)
        expand_image[:, :H, :W] = image
        image = expand_image

        if self.pad_gt and masks is not None:
            expand_masks = torch.zeros((masks.size(0), self.height, self.width),
                                       dtype=masks.dtype, device=masks.device)
            expand_masks[:, :H, :W] = masks
            masks = expand_masks

        return image, masks, boxes, labels


# ---------------------------------------------
#  ToPercentCoords
# ---------------------------------------------
class ToPercentCoords(object):
    def __call__(self, image: Tensor, masks=None, boxes=None, labels=None):
        _, H, W = image.shape
        if boxes is not None:
            boxes = boxes.clone()
            boxes[:, [0, 2]] /= W
            boxes[:, [1, 3]] /= H
        return image, masks, boxes, labels


# ---------------------------------------------
#  BackboneTransform
# ---------------------------------------------
class BackboneTransform(object):
    def __init__(self, in_channel_order: str = "RGB"):
        self.mean = torch.tensor([103.94, 116.78, 123.68], dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor([57.38, 57.12, 58.40], dtype=torch.float32).view(3, 1, 1)
        self.channel_permutation = [in_channel_order.index(c) for c in "RGB"]

    def __call__(self, img: Tensor, masks=None, boxes=None, labels=None):
        img = img.float()
        img = (img - self.mean.to(img.device)) / self.std.to(img.device)
        img = img[self.channel_permutation, :, :]
        return img, masks, boxes, labels


# ---------------------------------------------
#  BaseTransform
# ---------------------------------------------
class BaseTransform(object):
    def __init__(self, input_shape):
        self.augment = Compose([
            ConvertFromInts(),
            Resize(input_shape),
        ])

    def __call__(self, img, masks=None, boxes=None, labels=None):
        return self.augment(img, masks, boxes, labels)


# ---------------------------------------------
#  Augmentation
# ---------------------------------------------
class Augmentation(object):
    def __init__(self, input_shape):
        self.augment = Compose([
            ConvertFromInts(),
            ToAbsoluteCoords(),
            PhotometricDistort(),
            Expand(),
            RandomSampleCrop(),
            RandomMirror(),
            Resize(input_shape),
            ToPercentCoords(),
        ])

    def __call__(self, img, masks, boxes, labels):
        return self.augment(img, masks, boxes, labels)
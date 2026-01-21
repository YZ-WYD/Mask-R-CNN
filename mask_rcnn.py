import torch
import torch.nn as nn
import numpy as np
import cv2
import os
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor


# ---------------------------------------------------#
#   推理类：用于加载模型并进行预测
# ---------------------------------------------------#
class MaskRCNN(object):
    _defaults = {
        # 指向您训练好的 .pth 权重文件
        "model_path": 'logs_pytorch/model_epoch_100_loss_xxxx.pth',
        "classes_path": 'model_data/shengwulei_classes.txt',
        "confidence": 0.5,
        "cuda": True
    }

    # 必须与 train.py 完全一致
    MEANS = [0.089016, 0.146244, 0.112765, 0.588012]
    STDS = [0.065457, 0.096030, 0.119629, 0.292853]

    @classmethod
    def get_defaults(cls, n):
        if n in cls._defaults:
            return cls._defaults[n]
        else:
            return "Unrecognized attribute name '" + n + "'"

    def __init__(self, **kwargs):
        self.__dict__.update(self._defaults)
        self.class_names = self._get_class()
        self.num_classes = len(self.class_names) + 1  # +1 for background
        self.generate()

    def _get_class(self):
        classes_path = os.path.expanduser(self.classes_path)
        with open(classes_path, encoding='utf-8') as f:
            class_names = [c.strip() for c in f.readlines() if c.strip()]
        return class_names

    def generate(self):
        # 1. 初始化模型架构
        self.net = maskrcnn_resnet50_fpn(pretrained=False, num_classes=self.num_classes)

        # 2. 修改第一层卷积为 4 通道 (必须做，否则权重加载会报错)
        old_conv = self.net.backbone.body.conv1
        new_conv = torch.nn.Conv2d(4, old_conv.out_channels,
                                   kernel_size=old_conv.kernel_size,
                                   stride=old_conv.stride,
                                   padding=old_conv.padding,
                                   bias=False)
        self.net.backbone.body.conv1 = new_conv

        # 3. 替换预测头 (与 train.py 保持一致)
        in_features = self.net.roi_heads.box_predictor.cls_score.in_features
        self.net.roi_heads.box_predictor = FastRCNNPredictor(in_features, self.num_classes)
        in_features_mask = self.net.roi_heads.mask_predictor.conv5_mask.in_channels
        self.net.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, self.num_classes)

        # 4. 加载权重
        device = torch.device('cuda' if torch.cuda.is_available() and self.cuda else 'cpu')
        self.net = self.net.to(device)

        print(f"Loading weights from {self.model_path}...")
        state_dict = torch.load(self.model_path, map_location=device)
        self.net.load_state_dict(state_dict)
        self.net.eval()
        print("Model loaded successfully.")

    # ---------------------------------------------------#
    #   核心：推理时的预处理 (No /255, NaN->0)
    # ---------------------------------------------------#
    def detect_image(self, image_path):
        # 读取 4 波段
        image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        if image is None:
            print(f"Open Error! Try again: {image_path}")
            return None

        # 1. 转换类型
        image = image.astype(np.float32)

        # 2. 清洗 NaN
        image[~np.isfinite(image)] = 0.0

        # 3. 归一化 (使用硬编码的 Mean/Std)
        for i in range(4):
            image[:, :, i] = (image[:, :, i] - self.MEANS[i]) / self.STDS[i]

        # 4. 转 Tensor
        photo = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)

        if self.cuda:
            photo = photo.cuda()

        with torch.no_grad():
            outputs = self.net(photo)[0]

        # 后处理逻辑 (根据置信度过滤)
        scores = outputs['scores'].cpu().numpy()
        mask = scores > self.confidence

        if len(scores[mask]) == 0:
            return None, None, None

        boxes = outputs['boxes'][mask].cpu().numpy()
        labels = outputs['labels'][mask].cpu().numpy()
        masks = outputs['masks'][mask].cpu().numpy()  # [N, 1, H, W]

        return boxes, labels, masks
# mrcnn.py（当前已用部分）
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import List, Tuple

# 占位：后续再迁
from nets.resnet import get_resnet
from nets.layers import PyramidROIAlign, ProposalLayer, DetectionLayer


class RPNHead(nn.Module):
    def __init__(self, anchors_per_location: int, in_channels: int = 512):
        super().__init__()
        self.shared = nn.Conv2d(in_channels, 512, 3, padding=1)
        self.conv_cls = nn.Conv2d(512, anchors_per_location * 2, 1)
        self.conv_reg = nn.Conv2d(512, anchors_per_location * 4, 1)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        shared = F.relu(self.shared(x))
        logits = self.conv_cls(shared).permute(0, 2, 3, 1).flatten(1, 2)
        probs = F.softmax(logits, dim=-1)
        bbox = self.conv_reg(shared).permute(0, 2, 3, 1).flatten(1, 2)
        return logits, probs, bbox


class FPNClassifier(nn.Module):
    def __init__(self, num_classes: int, pool_size: int = 7,
                 in_channels: int = 256, fc_size: int = 1024):
        super().__init__()
        self.pool_size = pool_size
        self.conv1 = nn.Conv2d(in_channels, fc_size, pool_size)
        self.bn1 = nn.BatchNorm2d(fc_size)
        self.conv2 = nn.Conv2d(fc_size, fc_size, 1)
        self.bn2 = nn.BatchNorm2d(fc_size)
        self.fc_cls = nn.Linear(fc_size, num_classes)
        self.fc_bbox = nn.Linear(fc_size, num_classes * 4)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor, Tensor]:
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = x.view(x.size(0), -1)
        logits = self.fc_cls(x)
        probs = F.softmax(logits, dim=-1)
        bbox = self.fc_bbox(x).view(-1, logits.size(-1), 4)
        return logits, probs, bbox


class FPNMask(nn.Module):
    def __init__(self, num_classes: int, pool_size: int = 14,
                 in_channels: int = 256):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 256, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(256)
        self.conv2 = nn.Conv2d(256, 256, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(256)
        self.conv3 = nn.Conv2d(256, 256, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.conv4 = nn.Conv2d(256, 256, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(256)
        self.deconv = nn.ConvTranspose2d(256, 256, 2, stride=2)
        self.mask_conv = nn.Conv2d(256, num_classes, 1)

    def forward(self, x: Tensor) -> Tensor:
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = F.relu(self.deconv(x))
        return torch.sigmoid(self.mask_conv(x))


class MaskRCNN(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.backbone = get_resnet(config.IMAGE_SHAPE[2], train_bn=config.TRAIN_BN)
        self.rpn_head = RPNHead(len(config.RPN_ANCHOR_RATIOS),
                                in_channels=config.TOP_DOWN_PYRAMID_SIZE)
        self.roi_align_cls = PyramidROIAlign(config.POOL_SIZE)
        self.roi_align_mask = PyramidROIAlign(config.MASK_POOL_SIZE)
        self.cls_head = FPNClassifier(config.NUM_CLASSES,
                                      config.POOL_SIZE,
                                      config.TOP_DOWN_PYRAMID_SIZE,
                                      config.FPN_CLASSIF_FC_LAYERS_SIZE)
        self.mask_head = FPNMask(config.NUM_CLASSES,
                                 config.MASK_POOL_SIZE,
                                 config.TOP_DOWN_PYRAMID_SIZE)
        self.proposal_layer = ProposalLayer(
            proposal_count=config.POST_NMS_ROIS_INFERENCE,
            nms_threshold=config.RPN_NMS_THRESHOLD,
            config=config
        )

    def forward(self, images: Tensor, image_meta: Tensor, anchors: Tensor):
        # 骨干 + FPN（占位，后续迁）
        _, C2, C3, C4, C5 = self.backbone(images)
        # 构建 P2-P6（简写，后续再补完整 FPN 类）
        P5 = C5
        P4 = C4
        P3 = C3
        P2 = C2
        fpn_outs = [P2, P3, P4, P5, F.max_pool2d(P5, 1, stride=2)]

        # RPN
        rpn_logits, rpn_probs, rpn_bbox = [], [], []
        for f in fpn_outs:
            logits, probs, bbox = self.rpn_head(f)
            rpn_logits.append(logits)
            rpn_probs.append(probs)
            rpn_bbox.append(bbox)
        rpn_class_logits = torch.cat(rpn_logits, dim=1)
        rpn_class_probs = torch.cat(rpn_probs, dim=1)
        rpn_bbox_pred = torch.cat(rpn_bbox, dim=1)

        # 生成 RoI
        rpn_rois = self.proposal_layer([rpn_class_probs, rpn_bbox_pred, anchors],
                                       proposal_count=self.config.POST_NMS_ROIS_INFERENCE)

        # Head
        mrcnn_feature_maps = [P2, P3, P4, P5]
        pooled_cls = self.roi_align_cls(rpn_rois, mrcnn_feature_maps, image_meta)
        pooled_mask = self.roi_align_mask(rpn_rois, mrcnn_feature_maps, image_meta)
        B, num_rois = pooled_cls.shape[:2]
        pooled_cls = pooled_cls.view(B * num_rois, *pooled_cls.shape[2:])
        pooled_mask = pooled_mask.view(B * num_rois, *pooled_mask.shape[2:])

        mrcnn_class_logits, mrcnn_class_probs, mrcnn_bbox_pred = self.cls_head(pooled_cls)
        mrcnn_mask_pred = self.mask_head(pooled_mask)

        # 恢复 batch
        mrcnn_class_logits = mrcnn_class_logits.view(B, num_rois, -1)
        mrcnn_class_probs = mrcnn_class_probs.view(B, num_rois, -1)
        mrcnn_bbox_pred = mrcnn_bbox_pred.view(B, num_rois, -1, 4)
        mrcnn_mask_pred = mrcnn_mask_pred.view(B, num_rois, -1,
                                               mrcnn_mask_pred.size(-2),
                                               mrcnn_mask_pred.size(-1))

        return {
            'mrcnn_class_logits': mrcnn_class_logits,
            'mrcnn_class': mrcnn_class_probs,
            'mrcnn_bbox': mrcnn_bbox_pred,
            'mrcnn_mask': mrcnn_mask_pred,
            'rpn_rois': rpn_rois,
            'rpn_class_logits': rpn_class_logits,
            'rpn_class': rpn_class_probs,
            'rpn_bbox': rpn_bbox_pred,
        }


# 对外接口
def get_predict_model(config):
    return MaskRCNN(config).eval()


def get_train_model(config):
    return MaskRCNN(config).train()
# mrcnn_training.py（当前已用部分）
import torch
import torch.nn.functional as F
import numpy as np


# --------- 工具：smooth L1 ---------
def smooth_l1_loss(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    diff = (y_true - y_pred).abs()
    loss = torch.where(diff < 1.0,
                       0.5 * diff ** 2,
                       diff - 0.5)
    return loss


# --------- RPN 分类损失 ---------
def rpn_class_loss_graph(rpn_match: torch.Tensor,
                         rpn_class_logits: torch.Tensor) -> torch.Tensor:
    """
    rpn_match: [B, num_anchors, 1]  1=正, 0=负, -1=忽略
    rpn_class_logits: [B, num_anchors, 2]
    """
    rpn_match = rpn_match.squeeze(-1).long()          # [B, num_anchors]
    anchor_class = (rpn_match == 1).long()            # 正样本=1，其余=0
    valid_mask = rpn_match != -1                      # 忽略=-1
    logits = rpn_class_logits[valid_mask]             # 只保留有效
    targets = anchor_class[valid_mask]
    if logits.numel() == 0:
        return torch.tensor(0.0, device=logits.device)
    loss = F.cross_entropy(logits, targets, reduction='mean')
    return loss


# --------- RPN 回归损失 ---------
def rpn_bbox_loss_graph(config,
                        target_bbox: torch.Tensor,
                        rpn_match: torch.Tensor,
                        rpn_bbox: torch.Tensor) -> torch.Tensor:
    """
    target_bbox: [B, max_pos, 4]
    rpn_match:   [B, num_anchors, 1]
    rpn_bbox:    [B, num_anchors, 4]
    """
    rpn_match = rpn_match.squeeze(-1)                 # [B, num_anchors]
    pos_mask = rpn_match == 1                         # 仅正样本
    B = rpn_bbox.size(0)
    loss = 0.0
    for b in range(B):
        n_pos = pos_mask[b].sum().item()
        if n_pos == 0:
            continue
        pred = rpn_bbox[b][pos_mask[b]]               # [n_pos, 4]
        tgt = target_bbox[b][:n_pos]                  # [n_pos, 4]
        loss += smooth_l1_loss(tgt, pred).mean()
    return loss / B if B > 0 else torch.tensor(0.0, device=rpn_bbox.device)


# --------- MRCNN 分类损失 ---------
def mrcnn_class_loss_graph(target_class_ids: torch.Tensor,
                           pred_class_logits: torch.Tensor,
                           active_class_ids: torch.Tensor) -> torch.Tensor:
    """
    target_class_ids: [B, num_rois]  int64
    pred_class_logits:[B, num_rois, num_classes]
    active_class_ids: [B, num_classes]  1/0  mask
    """
    B, N, C = pred_class_logits.shape
    logits = pred_class_logits.view(-1, C)            # [B*N, C]
    targets = target_class_ids.view(-1)               # [B*N]
    active = active_class_ids[0]                      # 暂取第 0 张图
    # 只计算 active=1 的类
    mask = active[targets] > 0
    if mask.sum() == 0:
        return torch.tensor(0.0, device=logits.device)
    loss = F.cross_entropy(logits[mask], targets[mask], reduction='sum')
    return loss / mask.sum().clamp(min=1)


# --------- MRCNN 回归损失 ---------
def mrcnn_bbox_loss_graph(target_bbox: torch.Tensor,
                          target_class_ids: torch.Tensor,
                          pred_bbox: torch.Tensor) -> torch.Tensor:
    """
    target_bbox:     [B, num_rois, 4]
    target_class_ids:[B, num_rois]  int64
    pred_bbox:       [B, num_rois, num_classes, 4]
    """
    B, N, C, _4 = pred_bbox.shape
    # 只保留正样本
    pos_mask = target_class_ids > 0
    if pos_mask.sum() == 0:
        return torch.tensor(0.0, device=pred_bbox.device)
    # 取对应类分支
    pos_ix = pos_mask.nonzero(as_tuple=False)          # [M, 2]
    pos_class = target_class_ids[pos_mask]             # [M]
    pos_pred = pred_bbox[pos_ix[:, 0], pos_ix[:, 1], pos_class]  # [M, 4]
    pos_tgt = target_bbox[pos_mask]                    # [M, 4]
    loss = smooth_l1_loss(pos_tgt, pos_pred).mean()
    return loss


# --------- MRCNN mask 损失 ---------
def mrcnn_mask_loss_graph(target_masks: torch.Tensor,
                          target_class_ids: torch.Tensor,
                          pred_masks: torch.Tensor) -> torch.Tensor:
    """
    target_masks: [B, num_rois, H, W]  0/1
    target_class_ids:[B, num_rois]     int64
    pred_masks:   [B, num_rois, num_classes, H, W]
    """
    B, N, C, H, W = pred_masks.shape
    # 只保留正样本
    pos_mask = target_class_ids > 0
    if pos_mask.sum() == 0:
        return torch.tensor(0.0, device=pred_masks.device)
    pos_ix = pos_mask.nonzero(as_tuple=False)          # [M, 2]
    pos_class = target_class_ids[pos_mask]             # [M]
    # gather 对应类
    pos_pred = pred_masks[pos_ix[:, 0], pos_ix[:, 1], pos_class]  # [M, H, W]
    pos_tgt = target_masks[pos_mask]                   # [M, H, W]
    loss = F.binary_cross_entropy(pos_pred, pos_tgt, reduction='mean')
    return loss
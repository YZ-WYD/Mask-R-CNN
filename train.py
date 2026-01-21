import os
import datetime
import warnings
import torch
import torch.utils.data as tdata
import numpy as np
import cv2
import random
from tqdm import tqdm
from tensorboardX import SummaryWriter

# Torchvision 组件
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.ops import box_convert
from pycocotools.coco import COCO
from pycocotools import mask as mask_util

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------#
#  1. 配置区域
# ---------------------------------------------------------------------#
MEANS = [0.089016, 0.146244, 0.112765, 0.588012]
STDS = [0.065457, 0.096030, 0.119629, 0.292853]

CLASSES_PATH = 'model_data/tree_classes.txt'
TRAIN_IMG_DIR = 'datasets/forest_nanning/JPEGImages'
TRAIN_ANNO = 'datasets/forest_nanning/Jsons/train_annotations.json'
VAL_IMG_DIR = 'datasets/forest_nanning/JPEGImages'
VAL_ANNO = 'datasets/forest_nanning/Jsons/val_annotations.json'

SAVE_DIR = 'logs_forest_nanning_1'
MAX_EPOCH = 200
BATCH_SIZE = 4
INIT_LR = 1e-4  # 初始学习率

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


# ---------------------------------------------------------------------#
#  2. 辅助函数
# ---------------------------------------------------------------------#
def get_classes(classes_path):
    with open(classes_path, encoding='utf-8') as f:
        class_names = [c.strip() for c in f.readlines() if c.strip()]
    return class_names, len(class_names)


class_names, num_classes_txt = get_classes(CLASSES_PATH)
NUM_CLASSES = num_classes_txt + 1
print(f"Total Classes (with background): {NUM_CLASSES}")


# ---------------------------------------------------------------------#
#  3. 数据集类 (已修复 Float64 报错问题 + 数据增强)
# ---------------------------------------------------------------------#
class MultiBandCocoDetection(tdata.Dataset):
    def __init__(self, root, annFile, class_names, train=True):
        self.coco = COCO(annFile)
        self.root = root
        self.ids = list(self.coco.imgs.keys())
        self.class_names = class_names
        self.cat2label = {cat['id']: idx + 1 for idx, cat in enumerate(self.coco.cats.values())}
        self.train = train

    def __getitem__(self, idx):
        img_id = self.ids[idx]
        file_name = self.coco.loadImgs(img_id)[0]['file_name']
        img_path = os.path.join(self.root, file_name)

        # 读取 4 波段
        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        if img is None: raise FileNotFoundError(f"Missing: {img_path}")

        img = img.astype(np.float32)
        img[~np.isfinite(img)] = 0.0

        h, w = img.shape[:2]

        # 解析标注
        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        target_raw = self.coco.loadAnns(ann_ids)

        boxes, labels, masks = [], [], []

        for obj in target_raw:
            seg = obj['segmentation']
            if isinstance(seg, list):
                rle = mask_util.merge(mask_util.frPyObjects(seg, h, w))
            elif isinstance(seg['counts'], list):
                rle = mask_util.frPyObjects(seg, h, w)
            else:
                rle = seg

            m = mask_util.decode(rle)
            if len(m.shape) == 3: m = m[:, :, 0]

            masks.append(m)
            boxes.append(obj['bbox'])
            labels.append(self.cat2label[obj['category_id']])

        if len(boxes) > 0:
            boxes = np.array(boxes, dtype=np.float32)
            boxes[:, 2] = boxes[:, 0] + boxes[:, 2]
            boxes[:, 3] = boxes[:, 1] + boxes[:, 3]
            masks = np.array(masks)
            labels = np.array(labels, dtype=np.int64)
        else:
            boxes = np.zeros((0, 4), dtype=np.float32)
            masks = np.zeros((0, h, w), dtype=np.uint8)
            labels = np.zeros((0,), dtype=np.int64)

        # 在线数据增强
        if self.train:
            # 1. 高斯噪声
            if random.random() > 0.5:
                noise_sigma = random.uniform(0, 0.05)
                max_val = np.max(img) if np.max(img) > 0 else 1.0
                noise = np.random.normal(0, noise_sigma * max_val, img.shape).astype(np.float32)
                img = img + noise
                img = np.clip(img, 0, None)

            # 2. 随机亮度
            if random.random() > 0.5:
                factor = random.uniform(0.8, 1.2)
                img = (img * factor).astype(np.float32)

            # 3. 水平翻转
            if random.random() > 0.5:
                img = img[:, ::-1, :]
                if len(masks) > 0:
                    masks = masks[:, :, ::-1]
                    boxes_new = boxes.copy()
                    boxes_new[:, 0] = w - boxes[:, 2]
                    boxes_new[:, 2] = w - boxes[:, 0]
                    boxes = boxes_new

            # 4. 垂直翻转
            if random.random() > 0.5:
                img = img[::-1, :, :]
                if len(masks) > 0:
                    masks = masks[:, ::-1, :]
                    boxes_new = boxes.copy()
                    boxes_new[:, 1] = h - boxes[:, 3]
                    boxes_new[:, 3] = h - boxes[:, 1]
                    boxes = boxes_new

            # 5. 90度旋转
            k = random.randint(0, 3)
            if k > 0:
                img = np.rot90(img, k).copy()
                if len(masks) > 0:
                    masks = np.rot90(masks, k, axes=(1, 2)).copy()
                    new_boxes = []
                    for m in masks:
                        pos = np.where(m)
                        if len(pos[0]) > 0:
                            xmin, xmax = np.min(pos[1]), np.max(pos[1])
                            ymin, ymax = np.min(pos[0]), np.max(pos[0])
                            new_boxes.append([xmin, ymin, xmax, ymax])
                        else:
                            new_boxes.append([0, 0, 0, 0])
                    boxes = np.array(new_boxes, dtype=np.float32)

        # 确保输出 float32
        img = img.astype(np.float32)
        img_tensor = torch.as_tensor(img.copy()).permute(2, 0, 1)

        if len(boxes) > 0:
            valid_mask = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
            boxes = boxes[valid_mask]
            labels = labels[valid_mask]
            masks = masks[valid_mask]

            boxes_t = torch.as_tensor(boxes, dtype=torch.float32)
            labels_t = torch.as_tensor(labels, dtype=torch.int64)
            masks_t = torch.as_tensor(masks.copy(), dtype=torch.uint8)
        else:
            boxes_t = torch.empty((0, 4), dtype=torch.float32)
            labels_t = torch.empty(0, dtype=torch.int64)
            masks_t = torch.empty((0, img.shape[0], img.shape[1]), dtype=torch.uint8)

        target = dict(boxes=boxes_t, labels=labels_t, masks=masks_t)
        return img_tensor, target

    def __len__(self):
        return len(self.ids)


def collate_fn(batch):
    return tuple(zip(*batch))


# ---------------------------------------------------------------------#
#  4. 模型构建
# ---------------------------------------------------------------------#
def get_model(num_classes):
    model = maskrcnn_resnet50_fpn(
        pretrained=True,
        image_mean=MEANS,
        image_std=STDS
    )

    old_conv = model.backbone.body.conv1
    new_conv = torch.nn.Conv2d(4, old_conv.out_channels,
                               kernel_size=old_conv.kernel_size,
                               stride=old_conv.stride,
                               padding=old_conv.padding,
                               bias=False)

    with torch.no_grad():
        new_conv.weight[:, :3, :, :] = old_conv.weight
        new_conv.weight[:, 3, :, :] = old_conv.weight.mean(dim=1)

    model.backbone.body.conv1 = new_conv

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)

    return model


# ---------------------------------------------------------------------#
#  5. 训练主循环 (集成 LR Scheduler)
# ---------------------------------------------------------------------#
if __name__ == '__main__':
    os.makedirs(SAVE_DIR, exist_ok=True)

    train_ds = MultiBandCocoDetection(TRAIN_IMG_DIR, TRAIN_ANNO, class_names, train=True)
    val_ds = MultiBandCocoDetection(VAL_IMG_DIR, VAL_ANNO, class_names, train=False)

    train_loader = tdata.DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn, num_workers=0)
    val_loader = tdata.DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn, num_workers=0)

    print("Initializing Model...")
    model = get_model(NUM_CLASSES)
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=INIT_LR)

    # 【新增】定义学习率调度器
    # 监控 'min' 模式 (Val Loss 越小越好)
    # patience=10: 如果 10 个 Epoch 验证集 Loss 都不降，就触发减速
    # factor=0.1: 每次触发，学习率变成原来的 0.1 倍
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=10, verbose=True)

    writer = SummaryWriter(os.path.join(SAVE_DIR, 'logs'))

    best_val_loss = float('inf')

    print(f"Start Training. Total Epochs: {MAX_EPOCH}")
    print(f"Strategy: Adam + ReduceLROnPlateau (Patience=10)")

    for epoch in range(MAX_EPOCH):
        # ------------------- Training -------------------
        model.train()
        train_loss = 0
        pbar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{MAX_EPOCH} [Train]')

        for images, targets in pbar:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            train_loss += losses.item()
            pbar.set_postfix(loss=losses.item())

        avg_train_loss = train_loss / len(train_loader)

        # ------------------- Validation -------------------
        val_loss = 0
        pbar_val = tqdm(val_loader, desc=f'Epoch {epoch + 1}/{MAX_EPOCH} [Val]  ')

        with torch.no_grad():
            for i, (images, targets) in enumerate(pbar_val):
                images = [img.to(device) for img in images]
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

                loss_dict = model(images, targets)
                losses = sum(loss for loss in loss_dict.values())

                val_loss += losses.item()
                pbar_val.set_postfix(loss=losses.item())

        avg_val_loss = val_loss / len(val_loader)

        # ------------------- Scheduler Update -------------------
        # 【新增】告诉调度器这一轮的 Val Loss 是多少
        # 调度器会自己判断要不要减速
        scheduler.step(avg_val_loss)

        # 获取当前学习率打印出来看看
        current_lr = optimizer.param_groups[0]['lr']

        # ------------------- Logging & Saving -------------------
        print(f"\nEpoch {epoch + 1} Result:")
        print(f"  - LR:         {current_lr:.2e}")  # 打印当前学习率
        print(f"  - Train Loss: {avg_train_loss:.4f}")
        print(f"  - Val Loss:   {avg_val_loss:.4f}")

        writer.add_scalars('Loss', {'train': avg_train_loss, 'val': avg_val_loss}, epoch)
        writer.add_scalar('Learning_Rate', current_lr, epoch)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_path = os.path.join(SAVE_DIR, 'best_model.pth')
            torch.save(model.state_dict(), save_path)
            print(f"  ★ New Best Model Saved! (Loss: {best_val_loss:.4f})")

        if (epoch + 1) % 20 == 0 or (epoch + 1) == MAX_EPOCH:
            save_path = os.path.join(SAVE_DIR, f'model_epoch_{epoch + 1}_valloss_{avg_val_loss:.3f}.pth')
            torch.save(model.state_dict(), save_path)
            print(f"  - Periodic Model Saved: {save_path}")

        print("-" * 50)

    writer.close()
    print(f"训练结束！最小 Val Loss: {best_val_loss:.4f}")
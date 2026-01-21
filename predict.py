# ---------------------------------------------
#  predict.py (4树种固定配色 + 实例描边版)
# ---------------------------------------------
import cv2
import numpy as np
import os
import torch
import random
import warnings
from tqdm import tqdm
from osgeo import gdal

from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

warnings.filterwarnings("ignore")

# ================= 1. 配置区域 =================
MEANS = [0.089016, 0.146244, 0.112765, 0.588012]
STDS = [0.065457, 0.096030, 0.119629, 0.292853]

CLASSES_PATH = 'model_data/tree_classes.txt'
MODEL_PATH = 'logs_forest_nanning_1/best_model.pth'

DIR_ORIGIN_PATH = r"H:\gaofeng2020_yzq\dataset\train\train_classification\pred_all\tif"
DIR_SAVE_PATH = r"H:\gaofeng2020_yzq\dataset\all_maskrcnn"  # 修改保存路径

CONFIDENCE_THRESHOLD = 0.5
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ==============================================================================
# 🎨 【核心修改】这里定义 4 种树的固定颜色 (BGR 格式)
# ==============================================================================
# 假设你的 classes.txt 里有 4 行，分别对应 ID 1, 2, 3, 4
CLASS_ID_TO_COLOR = {
    1: (0, 255, 0),  # 树种1：纯绿 (比如 桉树)
    2: (0, 0, 255),  # 树种2：纯红 (比如 松树)
    3: (255, 255, 0),  # 树种3：青色 (比如 杉木)
    4: (0, 165, 255),  # 树种4：橙色 (比如 其他)
    # 如果有更多类，继续往下加...
}

# 实例的边界颜色 (白色描边，用于区分粘连的同类树)
BOUNDARY_COLOR = (255, 255, 255)


# ==============================================================================

# ================= 2. 工具函数 =================
def read_tif_via_gdal(tif_path):
    ds = gdal.Open(tif_path)
    if ds is None:
        try:
            ds = gdal.Open(tif_path.encode('utf-8'))
        except:
            pass
    if ds is None: return None
    img_data = ds.ReadAsArray()
    if len(img_data.shape) == 3:
        img_data = img_data.transpose(1, 2, 0)
    else:
        img_data = np.expand_dims(img_data, axis=2)
    return img_data


def normalize_to_uint8(img):
    if img.dtype == np.uint8: return img
    img_f = img.astype(np.float32)
    img_f[~np.isfinite(img_f)] = 0
    p2 = np.percentile(img_f, 2)
    p98 = np.percentile(img_f, 98)
    if p98 - p2 < 1e-6: return np.zeros(img.shape, dtype=np.uint8)
    norm_img = (img_f - p2) / (p98 - p2) * 255.0
    return np.clip(norm_img, 0, 255).astype(np.uint8)


def save_result_tif(original_path, save_path, vis_img_bgr):
    ds_src = gdal.Open(original_path)
    if ds_src is None:
        try:
            ds_src = gdal.Open(original_path.encode('utf-8'))
        except:
            pass

    geotrans = None
    proj = None
    if ds_src:
        geotrans = ds_src.GetGeoTransform()
        proj = ds_src.GetProjection()

    h, w = vis_img_bgr.shape[:2]
    driver = gdal.GetDriverByName('GTiff')
    ds_dst = driver.Create(save_path, w, h, 3, gdal.GDT_Byte)

    if ds_dst is None:
        try:
            ds_dst = driver.Create(save_path.encode('utf-8'), w, h, 3, gdal.GDT_Byte)
        except:
            return

    if geotrans and proj:
        ds_dst.SetGeoTransform(geotrans)
        ds_dst.SetProjection(proj)

    ds_dst.GetRasterBand(1).WriteArray(vis_img_bgr[:, :, 2])  # R
    ds_dst.GetRasterBand(2).WriteArray(vis_img_bgr[:, :, 1])  # G
    ds_dst.GetRasterBand(3).WriteArray(vis_img_bgr[:, :, 0])  # B
    ds_dst = None


# ================= 3. 模型部分 =================
def get_classes(classes_path):
    with open(classes_path, encoding='utf-8') as f:
        return [c.strip() for c in f.readlines() if c.strip()]


def get_model(num_classes):
    model = maskrcnn_resnet50_fpn(pretrained=False, image_mean=MEANS, image_std=STDS)
    old_conv = model.backbone.body.conv1
    new_conv = torch.nn.Conv2d(4, old_conv.out_channels, kernel_size=old_conv.kernel_size, stride=old_conv.stride,
                               padding=old_conv.padding, bias=False)
    model.backbone.body.conv1 = new_conv
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)
    return model


class ForestPredictor:
    def __init__(self):
        self.class_names = get_classes(CLASSES_PATH)
        print(f"Loading model from {MODEL_PATH} ...")
        # +1 是因为 maskrcnn 内部把 0 号留给了背景
        self.model = get_model(len(self.class_names) + 1)
        if os.path.exists(MODEL_PATH):
            self.model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        else:
            print("Error: Weight file not found!")
            exit()
        self.model.to(device)
        self.model.eval()

    def detect_image(self, img_path, save_path=None):
        image = read_tif_via_gdal(img_path)
        if image is None: return

        vis_img_raw = image[:, :, :3].copy()
        vis_img = normalize_to_uint8(vis_img_raw)
        vis_img = cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR)

        img_float = image.astype(np.float32)
        img_float[~np.isfinite(img_float)] = 0.0
        img_tensor = torch.as_tensor(img_float).permute(2, 0, 1).unsqueeze(0).to(device)

        with torch.no_grad():
            prediction = self.model(img_tensor)[0]

        boxes = prediction['boxes'].cpu().numpy()
        scores = prediction['scores'].cpu().numpy()
        masks = prediction['masks'].cpu().numpy()
        labels = prediction['labels'].cpu().numpy()

        overlay = vis_img.copy()

        for i in range(len(boxes)):
            if scores[i] < CONFIDENCE_THRESHOLD: continue

            mask = masks[i, 0]
            label_idx = int(labels[i])  # 获取预测的类别ID (1, 2, 3, 4...)
            mask_bool = mask > 0.5

            # --- 核心逻辑 ---
            # 1. 查表获取颜色 (如果 ID 不在表里，默认灰色)
            color = CLASS_ID_TO_COLOR.get(label_idx, (128, 128, 128))

            # 2. 填充颜色 (表示这是什么树)
            overlay[mask_bool] = color

            # 3. 描白边 (表示这是这棵树的边界)
            mask_uint8 = (mask_bool * 255).astype(np.uint8)
            contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis_img, contours, -1, BOUNDARY_COLOR, thickness=1)

        # 融合
        cv2.addWeighted(overlay, 0.5, vis_img, 0.5, 0, vis_img)

        if save_path:
            save_result_tif(img_path, save_path, vis_img)


if __name__ == "__main__":
    if not os.path.exists(DIR_SAVE_PATH): os.makedirs(DIR_SAVE_PATH)
    predictor = ForestPredictor()
    img_names = os.listdir(DIR_ORIGIN_PATH)

    print(f"Processing {len(img_names)} images...")
    for img_name in tqdm(img_names):
        if img_name.lower().endswith(('.tif', '.tiff')):
            in_path = os.path.join(DIR_ORIGIN_PATH, img_name)
            out_path = os.path.join(DIR_SAVE_PATH, os.path.splitext(img_name)[0] + "_species_result.tif")
            try:
                predictor.detect_image(in_path, save_path=out_path)
            except Exception as e:
                print(f"Failed: {img_name}, Error: {e}")
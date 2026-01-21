"""
SZUTreeData HSI -> Mask R-CNN Dataset (Final Version)
包含人工修正的 RGBN 波段索引 + 类别合并 + 重叠裁剪
"""

import os
import json
import cv2
import numpy as np
import scipy.io
import h5py
import tifffile as tiff
from tqdm import tqdm

# ================= 1. 核心配置 (请修改为你的真实路径) =================
# 1. HSI 原始数据 (v7.3 mat)
PATH_HSI_MAT  = r"D:\yz\1_yz\dataset\SZUTreeData2.0\SZUTreeData2.0\SZUTreeData_R2_2.0\SZUTreeHSI_R2\data_band98.mat"
HSI_KEY       = "hyperspectral_data_98bands" # 我们找到的变量名

# 2. 标注数据 (v7.2 mat)
PATH_INST_MAT = r"D:\yz\1_yz\dataset\SZUTreeData2.0\SZUTreeData2.0\SZUTreeData_R2_2.0\Annotations_SZUTreeData_R2\SZUTreeData_R2_treeid_with_labels.mat"
PATH_TYPE_MAT = r"D:\yz\1_yz\dataset\SZUTreeData2.0\SZUTreeData2.0\SZUTreeData_R2_2.0\Annotations_SZUTreeData_R2\SZUTreeData_R2_typeid_with_labels.mat"

# 3. 输出目录
OUTPUT_DIR = r"datasets/szu_RGBN"

# 4. 裁剪参数
PATCH_SIZE = 512
STRIDE     = 256  # 50% 重叠 (推荐)

# 5. 波段选择 (人工修正版 - 基于 Red Edge @ Band 60)
BAND_INDICES = {
    "R": 54,  # Red   ~670nm (红边前)
    "G": 30,  # Green ~550nm
    "B": 16,  # Blue  ~480nm
    "N": 80   # NIR   ~800nm (红边后平台)
}

# 6. 类别合并 (11类)
ID_MAPPING = {
    4: 1, 13: 1, 14: 1, 18: 1,   # Ficus
    7: 2,                        # Litchi
    17: 3,                       # Melaleuca
    16: 4,                       # Bauhinia
    3: 5, 6: 5, 10: 5,           # Palm
    1: 6,                        # Terminalia
    5: 7,                        # Delonix
    21: 8,                       # Mahogany
    8: 9, 11: 9,                 # Anacardiaceae
    20: 10,                      # Casuarina
    2: 11, 9: 11, 12: 11, 15: 11, 19: 11 # Other
}

NEW_CATEGORIES = [
    {"id": 1, "name": "Ficus", "supercategory": "tree"},
    {"id": 2, "name": "Litchi", "supercategory": "tree"},
    {"id": 3, "name": "Melaleuca", "supercategory": "tree"},
    {"id": 4, "name": "Bauhinia", "supercategory": "tree"},
    {"id": 5, "name": "Palm", "supercategory": "tree"},
    {"id": 6, "name": "Terminalia", "supercategory": "tree"},
    {"id": 7, "name": "Delonix", "supercategory": "tree"},
    {"id": 8, "name": "Mahogany", "supercategory": "tree"},
    {"id": 9, "name": "Anacardiaceae", "supercategory": "tree"},
    {"id": 10, "name": "Casuarina", "supercategory": "tree"},
    {"id": 11, "name": "Other_Trees", "supercategory": "tree"}
]

# ================= 2. 工具函数 =================

def load_v73_hsi(path, key):
    """读取 v7.3 格式的 HSI 数据并转置"""
    print(f"📥 Loading HSI (h5py): {path}")
    with h5py.File(path, 'r') as f:
        data = f[key][:] # (98, H, W) based on your previous check

    # 转置为 (H, W, Bands)
    # 之前检测是 (98, 4040, 2444)，需要转为 (2444, 4040, 98) ?
    # 注意: MATLAB 转 Python 通常行列会互换 (Transpose)。
    # 假设原始 MATLAB 是 (H, W, B)，h5py 读出来是 (B, W, H)。
    # 我们先转为 (H, W, B) -> data.transpose(2, 1, 0)
    print("   -> Transposing dimensions...")
    data = data.transpose(2, 1, 0)
    return data

def load_v72_mat(path):
    """读取 v7.2 格式的 Label 数据"""
    print(f"📥 Loading Label (scipy): {path}")
    mat = scipy.io.loadmat(path)
    for k in mat.keys():
        if not k.startswith('__') and isinstance(mat[k], np.ndarray):
            data = mat[k]
            if data.ndim == 3: data = data.squeeze()
            return data
    return None

def normalize_band(band_data):
    """归一化 (2%-98% Stretch) -> uint8"""
    min_val = np.percentile(band_data, 2)
    max_val = np.percentile(band_data, 98)
    norm = np.clip(band_data, min_val, max_val)
    norm = (norm - min_val) / (max_val - min_val + 1e-6) * 255.0
    return norm.astype(np.uint8)

# ================= 3. 主程序 =================
def main():
    print("🚀 开始构建 RGBN 数据集 (Final)...")
    os.makedirs(os.path.join(OUTPUT_DIR, "train_images"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "train_masks_vis"), exist_ok=True)

    # 1. 加载数据
    hsi_data = load_v73_hsi(PATH_HSI_MAT, HSI_KEY) # (H, W, 98)
    inst_map = load_v72_mat(PATH_INST_MAT)         # (H, W)
    type_map = load_v72_mat(PATH_TYPE_MAT)         # (H, W)

    H, W, C = hsi_data.shape
    print(f"✅ 数据加载完毕: H={H}, W={W}, C={C}")

    # 2. 提取 RGBN
    print("🎨 提取 RGBN 4波段...")
    b_idx, g_idx, r_idx, n_idx = BAND_INDICES["B"], BAND_INDICES["G"], BAND_INDICES["R"], BAND_INDICES["N"]

    band_b = normalize_band(hsi_data[:, :, b_idx])
    band_g = normalize_band(hsi_data[:, :, g_idx])
    band_r = normalize_band(hsi_data[:, :, r_idx])
    band_n = normalize_band(hsi_data[:, :, n_idx])

    # 组合成 (H, W, 4)
    rgbn_img = np.stack([band_r, band_g, band_b, band_n], axis=2)
    del hsi_data # 释放内存

    # 3. 初始化 COCO JSON
    coco = {
        "info": {"description": "SZU RGBN Dataset", "year": 2026},
        "licenses": [], "images": [], "annotations": [], "categories": NEW_CATEGORIES
    }

    patch_id, ann_id = 1, 1

    # 4. 切片循环
    print("✂️ 开始滑动窗口裁剪...")
    for y in tqdm(range(0, H, STRIDE)):
        for x in range(0, W, STRIDE):
            x1, y1 = x, y
            x2, y2 = x1 + PATCH_SIZE, y1 + PATCH_SIZE

            # 边界回退
            if x2 > W: x1, x2 = W - PATCH_SIZE, W
            if y2 > H: y1, y2 = H - PATCH_SIZE, H

            # 提取 Patch
            patch_img = rgbn_img[y1:y2, x1:x2, :]
            patch_inst = inst_map[y1:y2, x1:x2]
            patch_type = type_map[y1:y2, x1:x2]

            # 保存 TIF
            fname = f"patch_{x1}_{y1}.tif"
            save_path = os.path.join(OUTPUT_DIR, "train_images", fname)
            tiff.imwrite(save_path, patch_img)

            coco["images"].append({"id": patch_id, "file_name": fname, "width": PATCH_SIZE, "height": PATCH_SIZE})

            # 处理标注
            vis_mask = np.zeros((PATCH_SIZE, PATCH_SIZE, 3), dtype=np.uint8)
            unique_ids = np.unique(patch_inst)

            for tid in unique_ids:
                if tid == 0: continue
                mask = (patch_inst == tid).astype(np.uint8)

                # 获取类别 (取众数)
                ys, xs = np.where(mask)
                if len(ys) == 0: continue
                raw_cat = patch_type[ys[0], xs[0]] # 简化取值
                final_cat = ID_MAPPING.get(raw_cat, 11)

                contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

                # 随机色
                color = np.random.randint(50, 255, (3,)).tolist()

                for cnt in contours:
                    if cnt.size < 6: continue

                    x_b, y_b, w_b, h_b = cv2.boundingRect(cnt)
                    poly = cnt.flatten().tolist()

                    coco["annotations"].append({
                        "id": ann_id,
                        "image_id": patch_id,
                        "category_id": int(final_cat),
                        "segmentation": [poly],
                        "area": float(w_b * h_b),
                        "bbox": [float(x_b), float(y_b), float(w_b), float(h_b)],
                        "iscrowd": 0
                    })
                    ann_id += 1

                    # 可视化
                    cv2.drawContours(vis_mask, [cnt], -1, color, -1)
                    cv2.putText(vis_mask, str(final_cat), (x_b, y_b), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)

            # 保存可视化
            cv2.imwrite(os.path.join(OUTPUT_DIR, "train_masks_vis", f"vis_{x1}_{y1}.png"), vis_mask)
            patch_id += 1

    # 5. 保存 JSON
    with open(os.path.join(OUTPUT_DIR, "annotations_rgbn.json"), 'w') as f:
        json.dump(coco, f)

    print(f"✅ 完成！数据集已生成: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
import os
import cv2
import numpy as np
from tqdm import tqdm


def calculate_stats_raw(img_dir):
    img_files = [f for f in os.listdir(img_dir) if f.lower().endswith('.tif')]

    channels_sum = np.zeros(4)
    channels_sq_sum = np.zeros(4)
    pixel_count = 0

    print("正在计算统计信息 (使用原始数值，不缩放)...")
    for file_name in tqdm(img_files):
        img_path = os.path.join(img_dir, file_name)
        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        if img is None: continue

        # 1. 确保是浮点数
        img = img.astype(np.float32)

        # 2. 【关键】不要除以 255，也不要除以 10000
        # 你的数据已经是 0.003 - 1.96 了，保持原样即可

        # 3. 清洗无效值 (NaN/Inf -> 0)
        mask = np.isfinite(img)
        img[~mask] = 0.0

        # 4. 累加
        pixels = img.reshape(-1, 4)
        channels_sum += np.sum(pixels, axis=0)
        channels_sq_sum += np.sum(pixels ** 2, axis=0)
        pixel_count += pixels.shape[0]

    mean = channels_sum / pixel_count
    std = np.sqrt(np.maximum(channels_sq_sum / pixel_count - mean ** 2, 1e-6))

    return mean, std


if __name__ == "__main__":
    target_dir = r"H:\gaofeng2020_yzq\dataset\train\train_classification\VOC\tif_img"  # 你的路径
    mean, std = calculate_stats_raw(target_dir)

    print("计算结果：")
    print(f"Mean: {list(mean)}")
    print(f"Std:  {list(std)}")
import os
import numpy as np
from osgeo import gdal

# ================= 配置区 =================
# 你的影像文件夹路径
INPUT_FOLDER = r'D:\yz\1_yz\mask-rcnn-pytorch-master\datasets\forest_nanning\JPEGImages'

# 是否忽略 0 值？(很多遥感影像 0 代表背景/无效值，统计时建议忽略)
IGNORE_BACKGROUND_ZERO = True


# ===========================================

def check_stats(folder_path):
    # 初始化全局统计
    global_min = float('inf')
    global_max = float('-inf')
    file_count = 0

    print(f"{'文件名':<30} | {'数据类型':<10} | {'最小值':<10} | {'最大值':<10} | {'波段数':<5}")
    print("-" * 80)

    files = [f for f in os.listdir(folder_path) if f.lower().endswith(('.tif', '.tiff', '.dat', '.img'))]

    for file_name in files:
        # 跳过 .xml .ovr .hdr 等附属文件
        if file_name.endswith('.hdr'): continue

        file_path = os.path.join(folder_path, file_name)
        ds = gdal.Open(file_path)

        if not ds:
            continue

        # 读取整张影像数据 (Band, Height, Width)
        try:
            image_data = ds.ReadAsArray()
        except Exception as e:
            print(f"读取错误 {file_name}: {e}")
            continue

        if image_data is None: continue

        # 处理数据维度，确保兼容单波段和多波段
        if len(image_data.shape) == 2:
            image_data = image_data[np.newaxis, :, :]

        # 获取数据类型名称
        dtype_name = gdal.GetDataTypeName(ds.GetRasterBand(1).DataType)

        # ---------------- 核心统计逻辑 ----------------
        if IGNORE_BACKGROUND_ZERO:
            # 创建掩膜：只统计不为 0 的像素
            valid_mask = image_data != 0
            if np.any(valid_mask):
                current_min = np.min(image_data[valid_mask])
                current_max = np.max(image_data[valid_mask])
            else:
                current_min, current_max = 0, 0  # 全是0
        else:
            current_min = np.min(image_data)
            current_max = np.max(image_data)
        # --------------------------------------------

        # 更新全局统计
        if current_min < global_min: global_min = current_min
        if current_max > global_max: global_max = current_max

        print(
            f"{file_name[:28]:<30} | {dtype_name:<10} | {current_min:<10.2f} | {current_max:<10.2f} | {ds.RasterCount:<5}")
        file_count += 1
        ds = None  # 释放内存

    print("-" * 80)
    print("【数据集统计汇总】")
    if file_count > 0:
        print(f"  - 处理文件数: {file_count}")
        print(f"  - 全局最小值 (Global Min): {global_min}")
        print(f"  - 全局最大值 (Global Max): {global_max}")

        # 给出归一化建议
        print("\n【预处理建议】")
        if global_max > 255:
            print(f"  ! 注意：你的数据最大值达到了 {global_max} (超过255)。")
            print(f"  ! 在训练代码中，千万不要只除以 255 (image / 255.0)。")
            if global_max <= 65535:
                print(f"  -> 建议：除以 {global_max} 或者 65535.0 进行归一化。")
            else:
                print(f"  -> 建议：使用最小-最大归一化 (image - min) / (max - min)。")
        else:
            print("  - 数据范围在 0-255 之间，可以直接除以 255.0。")
    else:
        print("未找到有效影像文件。")


if __name__ == "__main__":
    check_stats(INPUT_FOLDER)
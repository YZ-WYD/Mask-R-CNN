import os
import numpy as np
from osgeo import gdal

# ================= 配置区域 =================
# 输入文件夹 (你的 .dat 文件位置)
INPUT_FOLDER = r'H:\gaofeng2020_yzq\dataset\train\img_dat'

# 输出文件夹 (保存 PNG 的位置)
OUTPUT_FOLDER = r'H:\gaofeng2020_yzq\dataset\train\img_png'

# 目标波长 (NIR, Red, Green)
TARGET_WAVELENGTHS = [851.140, 659.712, 550.644]
BAND_NAMES = ['NIR', 'Red', 'Green']

# 归一化方式: 'fixed_scale' (推荐)
NORMALIZATION_METHOD = 'fixed_scale'


# ===========================================

def normalize_data(array, method='fixed_scale'):
    """
    将浮点数数据转换为 0-255 的 uint8 整数
    """
    # 处理无效值 (NaN)
    array = np.nan_to_num(array)

    if method == 'fixed_scale':
        # --- 策略 A: 固定缩放 (针对 0-2 反射率数据) ---
        # 逻辑: 原始值 * 255，超过 255 的截断
        # 这种方法保证物理意义一致，同一棵树在不同图片里亮度一致
        scale_factor = 255.0
        array = array * scale_factor

        # 截断到 0-255 (去除大于1的高光/云/噪点)
        array = np.clip(array, 0, 255)

    elif method == 'auto_stretch':
        # --- 策略 B: 2%-98% 动态拉伸 ---
        # 这种方法会让图片对比度最高，但会破坏波段间的相对比例
        min_val = np.percentile(array, 2)
        max_val = np.percentile(array, 98)

        if max_val == min_val:
            return np.zeros_like(array, dtype=np.uint8)

        array = (array - min_val) / (max_val - min_val) * 255.0
        array = np.clip(array, 0, 255)

    return array.astype(np.uint8)


def extract_dat_to_png(dat_path, output_path):
    # 打开 .dat 文件
    ds = gdal.Open(dat_path)
    if not ds:
        print(f"❌ 错误：无法打开 {dat_path}")
        return

    # 1. 获取元数据中的波长列表
    metadata = ds.GetMetadata('ENVI')
    if 'wavelength' not in metadata:
        print(f"⚠️  跳过：{os.path.basename(dat_path)} 没有波长信息")
        return

    # 解析波长字符串
    wav_str = metadata['wavelength'].replace('{', '').replace('}', '').split(',')
    all_wavelengths = np.array([float(w.strip()) for w in wav_str])

    # 2. 寻找最接近的波段索引
    target_indices = []
    for target in TARGET_WAVELENGTHS:
        idx = np.abs(all_wavelengths - target).argmin()
        target_indices.append(int(idx))

    # ---------------------------------------------------------
    # 🔴 关键修复：使用 MEM 驱动 + CreateCopy
    # ---------------------------------------------------------

    # PNG 驱动不支持直接 Create，所以我们先在内存(MEM)里画图
    mem_driver = gdal.GetDriverByName('MEM')

    # 创建一个内存数据集：宽, 高, 3个波段, Byte类型(0-255)
    mem_ds = mem_driver.Create('', ds.RasterXSize, ds.RasterYSize, 3, gdal.GDT_Byte)

    # 3. 读取数据 -> 归一化 -> 写入内存
    for i, band_idx in enumerate(target_indices):
        # 读取原始数据 (注意：GDAL索引从1开始)
        raw_band = ds.GetRasterBand(band_idx + 1).ReadAsArray()

        # 归一化处理
        byte_band = normalize_data(raw_band, method=NORMALIZATION_METHOD)

        # 写入内存数据集
        mem_ds.GetRasterBand(i + 1).WriteArray(byte_band)

    # 4. 将内存数据保存为 PNG
    png_driver = gdal.GetDriverByName('PNG')
    # CreateCopy(目标路径, 源数据, 是否严格模式)
    out_ds = png_driver.CreateCopy(output_path, mem_ds, 0)

    # ---------------------------------------------------------

    # 5. 释放内存和文件句柄
    mem_ds = None
    out_ds = None
    ds = None

    print(f"✅ 保存成功: {os.path.basename(output_path)}")


if __name__ == "__main__":
    # 自动创建输出文件夹
    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)

    print(f"开始处理... 模式: {NORMALIZATION_METHOD}")
    print(f"输入: {INPUT_FOLDER}")
    print(f"输出: {OUTPUT_FOLDER}")

    # 遍历文件夹
    count = 0
    for file_name in os.listdir(INPUT_FOLDER):
        if file_name.lower().endswith('.dat'):
            in_file = os.path.join(INPUT_FOLDER, file_name)
            # 替换后缀名为 .png
            out_file = os.path.join(OUTPUT_FOLDER, file_name.replace('.dat', '.png'))

            extract_dat_to_png(in_file, out_file)
            count += 1

    print(f"\n所有处理完成！共处理了 {count} 张图片。")
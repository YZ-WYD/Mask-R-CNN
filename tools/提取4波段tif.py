import os
import numpy as np
from osgeo import gdal

# ================= 配置区域 =================
# 你的 .dat 文件所在的文件夹路径 (请修改这里)
INPUT_FOLDER = r'H:\广西高峰林场2020年高光谱\dataset\train\img_dat'

# 结果输出路径 (请修改这里)
OUTPUT_FOLDER = r'H:\广西高峰林场2020年高光谱\dataset\train\img_tif'

# 目标波长 (根据你提供的图片精确数值)
# 顺序: Red, Green, Blue, NIR
TARGET_WAVELENGTHS = [659.712, 550.644, 479.415, 851.140]
BAND_NAMES = ['Red', 'Green', 'Blue', 'NIR']


# ===========================================

def extract_dat_bands(dat_path, output_path):
    # GDAL 读取 .dat 文件 (前提是同目录下必须有同名 .hdr 文件)
    ds = gdal.Open(dat_path)
    if not ds:
        print(f"❌ 错误：无法打开 {dat_path} (请检查是否有对应的 .hdr 文件)")
        return

    # 1. 获取元数据中的波长列表
    metadata = ds.GetMetadata('ENVI')

    if 'wavelength' not in metadata:
        print(f"⚠️  跳过：{os.path.basename(dat_path)} 的头文件中没有找到 wavelength 信息。")
        return

    # 将字符串波长转换为 float 数组
    wav_str = metadata['wavelength'].replace('{', '').replace('}', '').split(',')
    all_wavelengths = np.array([float(w.strip()) for w in wav_str])

    # 2. 寻找最接近的波段索引
    target_indices = []
    actual_wavs = []

    print(f"正在处理: {os.path.basename(dat_path)}")
    for target in TARGET_WAVELENGTHS:
        # 核心逻辑：找差值最小的波段
        idx = np.abs(all_wavelengths - target).argmin()
        target_indices.append(int(idx))
        actual_wavs.append(all_wavelengths[idx])

    # 3. 打印匹配详情 (让你放心)
    for name, t_wav, a_wav, idx in zip(BAND_NAMES, TARGET_WAVELENGTHS, actual_wavs, target_indices):
        print(f"  - {name}波段: 目标 {t_wav} -> 匹配到 {a_wav:.3f} (原文件第 {idx + 1} 层)")

    # 4. 创建输出 TIF 文件
    driver = gdal.GetDriverByName('GTiff')
    # 获取原数据类型 (如 Int16, Float32)
    datatype = ds.GetRasterBand(1).DataType

    out_ds = driver.Create(output_path, ds.RasterXSize, ds.RasterYSize, 4, datatype)
    # 继承坐标系和投影
    out_ds.SetProjection(ds.GetProjection())
    out_ds.SetGeoTransform(ds.GetGeoTransform())

    # 5. 写入数据
    for i, band_idx in enumerate(target_indices):
        # GDAL 索引从 1 开始
        band_data = ds.GetRasterBand(band_idx + 1).ReadAsArray()
        out_band = out_ds.GetRasterBand(i + 1)
        out_band.WriteArray(band_data)
        out_band.SetDescription(BAND_NAMES[i])  # 写入波段名

    out_ds.FlushCache()
    out_ds = None  # 关闭文件释放内存
    print(f"✅ 保存成功: {output_path}\n")


if __name__ == "__main__":
    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)

    # 遍历文件夹寻找 .dat 文件
    for file_name in os.listdir(INPUT_FOLDER):
        # 只处理 .dat 结尾的文件
        if file_name.lower().endswith('.dat'):
            in_file = os.path.join(INPUT_FOLDER, file_name)
            out_file = os.path.join(OUTPUT_FOLDER, file_name.replace('.dat', '.tif'))

            extract_dat_bands(in_file, out_file)

    print("所有处理完成！")
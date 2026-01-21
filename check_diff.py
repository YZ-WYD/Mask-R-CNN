# ---------------------------------------------
#  check_diff.py  (影像“体检”对比脚本)
# ---------------------------------------------
from osgeo import gdal
import numpy as np
import os

# ================= 配置区域 =================
# 1. 这里填那张【没缩略图、结果正常】的图
GOOD_PATH = r"H:\gaofeng2020_yzq\dataset\test\img_tif_RGBN\17535_h512_w128.tif"

# 2. 这里填那张【有缩略图、结果全黑】的图
BAD_PATH = r"H:\gaofeng2020_yzq\dataset\test\img_tif_RGBN\3552_h1792_w0.tif"


# ============================================

def get_dtype_name(dtype_code):
    return gdal.GetDataTypeName(dtype_code)


def get_color_interp_name(interp_code):
    return gdal.GetColorInterpretationName(interp_code)


def inspect_tif(path, label):
    print(f"\n{'=' * 20} {label} {'=' * 20}")
    print(f"文件路径: {os.path.basename(path)}")

    ds = gdal.Open(path)
    if not ds:
        try:
            ds = gdal.Open(path.encode('utf-8'))  # 尝试中文路径修复
        except:
            pass

    if not ds:
        print("❌ 无法读取！(请检查路径或文件损坏)")
        return

    # 1. 基础信息
    width = ds.RasterXSize
    height = ds.RasterYSize
    bands = ds.RasterCount
    driver = ds.GetDriver().ShortName
    print(f"基础信息: 宽={width}, 高={height}, 波段数={bands}, 格式={driver}")

    # 2. 深入波段 1 (数据类型与统计)
    band1 = ds.GetRasterBand(1)
    dtype = get_dtype_name(band1.DataType)

    # 读取数据算统计值
    data = band1.ReadAsArray()
    d_min, d_max, d_mean = np.min(data), np.max(data), np.mean(data)

    print(f"数据类型: 【{dtype}】 <--- 重点看这里！")
    print(f"数值统计 (Band 1): Min={d_min:.4f}, Max={d_max:.4f}, Mean={d_mean:.4f}")

    # 3. 光度解释 (Photometric Interpretation)
    # 这决定了 Windows 是否把它当图片看，以及 OpenCV 怎么读它
    interp1 = get_color_interp_name(band1.GetColorInterpretation())
    print(f"颜色解释 (Band 1): {interp1}")

    if bands >= 4:
        band4 = ds.GetRasterBand(4)
        interp4 = get_color_interp_name(band4.GetColorInterpretation())
        print(f"颜色解释 (Band 4): 【{interp4}】 <--- 重点看这里！")

    # 4. 压缩方式
    metadata = ds.GetMetadata('IMAGE_STRUCTURE')
    compression = metadata.get('COMPRESSION', 'Unknown/None')
    print(f"压缩方式: {compression}")


if __name__ == '__main__':
    print("开始对比检查...")
    inspect_tif(GOOD_PATH, "✅ 正常图 (无缩略图)")
    inspect_tif(BAD_PATH, "❌ 问题图 (有缩略图)")
    print("\n" + "=" * 50)
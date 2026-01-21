import collections
import datetime
import glob
import json
import os
import os.path as osp
import shutil
import numpy as np
import cv2
import pycocotools.mask
import re


# ---------------------------------------------------#
#  1. 工具函数
# ---------------------------------------------------#
def shape_to_mask(img_shape, points, shape_type=None):
    mask = np.zeros(img_shape[:2], dtype=np.uint8)
    points = np.array(points, dtype=np.int32)
    if shape_type == 'circle':
        (cx, cy), (px, py) = points
        radius = int(np.sqrt((cx - px) ** 2 + (cy - py) ** 2))
        cv2.circle(mask, (int(cx), int(cy)), radius, 1, -1)
    else:
        cv2.fillPoly(mask, [points], 1)
    return mask.astype(bool)


def get_classes(classes_path):
    with open(classes_path, encoding='utf-8') as f:
        class_names = [c.strip() for c in f.readlines() if c.strip()]
    return class_names, len(class_names)


# ---------------------------------------------------#
#  2. 转换主程序 (实例分割模式)
# ---------------------------------------------------#
def main():
    classes_path = "model_data/tree_classes.txt"
    input_dir = "datasets/nanning_forest"
    Img_output_dir = "datasets/forest_nanning/JPEGImages"
    Json_output_dir = "datasets/forest_nanning/Jsons"

    os.makedirs(Img_output_dir, exist_ok=True)
    os.makedirs(Json_output_dir, exist_ok=True)

    # 1. 准备类别
    class_names, _ = get_classes(classes_path)
    class_name_to_id = {name: i + 1 for i, name in enumerate(class_names)}
    print(f"目标类别映射: {class_name_to_id}")

    # 2. 读取文件
    label_files = glob.glob(osp.join(input_dir, '*.json'))
    if not label_files:
        print("错误：未找到 JSON 文件！")
        return

    # 划分 Train / Val
    if len(label_files) > 5:
        val_label_files = label_files[:5]
        train_label_files = label_files[5:]
    else:
        val_label_files = []
        train_label_files = label_files

    label_files_list = [train_label_files, val_label_files]
    out_names = ['train_annotations.json', 'val_annotations.json']

    now = datetime.datetime.now()
    data_list = [dict(info=dict(year=now.year, date_created=now.strftime('%Y-%m-%d')),
                      images=[], type='instances', annotations=[], categories=[]) for _ in range(2)]

    for data in data_list:
        for name, cid in class_name_to_id.items():
            data['categories'].append(dict(supercategory=None, id=cid, name=name))

    total_anns_count = 0

    # 3. 循环处理
    for idx, files in enumerate(label_files_list):
        if not files: continue
        print(f"\n正在生成 {out_names[idx]}...")

        for image_id, label_file in enumerate(files):
            with open(label_file, encoding='utf-8') as f:
                label_data = json.load(f)

            base = osp.splitext(osp.basename(label_file))[0]
            img_file = osp.join(osp.dirname(label_file), base + '.tif')
            out_img_path = osp.join(Img_output_dir, base + '.tif')

            # --- 图像处理 ---
            if not os.path.exists(img_file): continue

            img_cv = cv2.imread(img_file, cv2.IMREAD_UNCHANGED)
            if img_cv is None: continue

            # 清洗 NaN
            if np.any(~np.isfinite(img_cv)):
                img_cv[~np.isfinite(img_cv)] = 0

            cv2.imwrite(out_img_path, img_cv)
            h, w = img_cv.shape[:2]

            data_list[idx]['images'].append(dict(file_name=base + '.tif', height=h, width=w, id=image_id))

            # --- 标注处理 (Instance Segmentation 核心修改) ---
            # 不再合并 mask！每个 shape 就是一个独立的物体

            for shape in label_data['shapes']:
                points = shape['points']
                original_label = shape['label']

                # 1. 清洗标签 (c42 -> c)
                clean_label = original_label.split('_')[0]
                clean_label = re.sub(r'\d+$', '', clean_label)

                if clean_label not in class_name_to_id:
                    continue  # 不在白名单的跳过

                cls_id = class_name_to_id[clean_label]

                # 2. 生成单个物体的掩码
                mask = shape_to_mask((h, w), points, shape.get('shape_type'))

                # 3. 立即转为 COCO 格式并保存，不要等待合并
                mask_fortran = np.asfortranarray(mask.astype(np.uint8))
                rle = pycocotools.mask.encode(mask_fortran)
                bbox = pycocotools.mask.toBbox(rle).flatten().tolist()
                area = float(pycocotools.mask.area(rle))

                # 过滤掉极小的噪点
                if area < 1: continue

                data_list[idx]['annotations'].append(dict(
                    id=len(data_list[idx]['annotations']),
                    image_id=image_id,
                    category_id=cls_id,
                    segmentation=[np.asarray(points).flatten().tolist()],  # 直接使用多边形坐标
                    area=area, bbox=bbox, iscrowd=0))

                total_anns_count += 1

        with open(osp.join(Json_output_dir, out_names[idx]), 'w', encoding='utf-8') as f:
            json.dump(data_list[idx], f, indent=4, ensure_ascii=False)

    print(f"\n✅ 转换完成！")
    print(f"本次生成的总标注框数量: {total_anns_count}")
    print("这才是正常的数据量，快去跑 train.py 吧！")


if __name__ == '__main__':
    main()
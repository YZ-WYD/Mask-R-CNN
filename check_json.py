import json
import os
import pandas as pd


def check_annotations(json_path):
    if not os.path.exists(json_path):
        print(f"错误：找不到文件 {json_path}")
        return

    print(f"正在检查文件: {json_path}")
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 1. 宏观统计
    num_imgs = len(data['images'])
    num_anns = len(data['annotations'])
    cats = data.get('categories', [])

    print("-" * 30)
    print(f"【宏观统计】")
    print(f"  - 图片总数: {num_imgs}")
    print(f"  - 标注总数: {num_anns} (如果是 0，说明转换脚本有问题)")
    print(f"  - 类别信息: {[c['name'] for c in cats]}")
    print("-" * 30)

    if num_anns == 0:
        print("❌ 结论：JSON 文件里没有任何标注信息！")
        print("建议：请检查 labelme2coco.py 是否正确读取了 json 文件，或原 json 中是否有 shapes。")
        return

    # 2. 详细检查每一张图
    # 建立索引：ImageID -> 标注数量
    img_id_map = {img['id']: img['file_name'] for img in data['images']}
    ann_count = {img['id']: 0 for img in data['images']}

    for ann in data['annotations']:
        img_id = ann['image_id']
        if img_id in ann_count:
            ann_count[img_id] += 1

    print(f"【逐张检查 ({num_imgs} 张)】")
    print(f"{'Image ID':<10} | {'File Name':<30} | {'Count':<5} | {'Status'}")
    print("-" * 65)

    empty_imgs = 0
    for img_id, count in ann_count.items():
        fname = img_id_map[img_id]
        status = "✅ 正常" if count > 0 else "⚠️ 无标注 (背景)"
        if count == 0:
            empty_imgs += 1
        print(f"{img_id:<10} | {fname:<30} | {count:<5} | {status}")

    print("-" * 65)
    if empty_imgs == num_imgs:
        print("❌ 结论：所有验证集图片都没有标注！")
    elif empty_imgs > 0:
        print(f"⚠️ 结论：有 {empty_imgs} 张图片没有标注。")
    else:
        print("✅ 结论：所有图片都有标注，JSON 文件看起来没问题。")


if __name__ == '__main__':
    # 检查验证集
    val_json_path = "datasets/forest_nanning/Jsons/val_annotations.json"
    check_annotations(val_json_path)
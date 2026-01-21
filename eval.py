# ---------------------------------------------
# eval_coco.py  ← 带 GT 诊断版
# ---------------------------------------------
import os
import os.path as osp
import json
import numpy as np
import torch
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from tqdm import tqdm

from mask_rcnn import MASK_RCNN
from utils.utils import get_classes
from utils.utils_map import Make_json, prep_metrics

MAP_MODE      = 0          # 0 跑+算  1 只跑  2 只算
CLASSES_PATH  = 'model_data/shengwulei_classes.txt'
IMAGE_DIR     = 'datasets/coco/JPEGImages'
JSON_PATH     = 'datasets/coco/Jsons/instances_val2017.json'
MAP_OUT_PATH  = 'map_out'
DEBUG_ONLY_K  = 10     # 只跑前 10 张图，调试用。全跑就 None

def main():
    os.makedirs(MAP_OUT_PATH, exist_ok=True)
    test_coco = COCO(JSON_PATH)
    class_names, _ = get_classes(CLASSES_PATH)

    # 1. 建立双向映射
    coco2model = {cat['id']: (idx + 1) for idx, cat in enumerate(test_coco.cats.values())
                  if cat['name'] in class_names}          # COCO原始id → 模型1基
    model2coco = {v - 1: k for k, v in coco2model.items()}  # 模型0基 → COCO原始id
    print('[DEBUG] COCO original id -> model label :', coco2model)
    print('[DEBUG] model 0-based idx -> COCO id    :', model2coco)

    ids = list(test_coco.imgToAnns.keys())
    if DEBUG_ONLY_K:
        ids = ids[:DEBUG_ONLY_K]

    # 2. 推理写 json
    if MAP_MODE in (0, 1):
        mask_rcnn     = MASK_RCNN(confidence=0.05, nms_iou=0.3)  # 阈值降到 0.05
        make_json = Make_json(MAP_OUT_PATH, coco2model, model2coco)
        for img_id in tqdm(ids, ncols=100):
            img_name = test_coco.loadImgs(img_id)[0]['file_name']
            image = Image.open(osp.join(IMAGE_DIR, img_name)).convert('RGB')

            # ★ GT 诊断
            gt_anns = test_coco.imgToAnns.get(img_id, [])
            print('[GT] 当前图 GT 框数:', len(gt_anns))
            if gt_anns:
                gt_cats = [ann['category_id'] for ann in gt_anns]
                print('[GT] 当前图 GT 类别:', sorted(set(gt_cats)))

            boxes, scores, classes, masks_bool, _ = mask_rcnn.get_map_out(image)
            if boxes is None:
                print(f'[DEBUG] {img_id}: 0 box')
                continue
            prep_metrics(boxes, scores, classes, masks_bool, img_id, make_json)

        make_json.dump()
        # ===== 验证 category_id 是否全是 1,16-25 =====
        if len(make_json.bbox_data) > 0:
            print('[DUMP] 样本框:', make_json.bbox_data[0])
            cat_ids = {ann['category_id'] for ann in make_json.bbox_data}
            print('[COCO] 预测框唯一类别id:', sorted(cat_ids))

    # 3. 计算 mAP
    if MAP_MODE in (0, 2):
        bbox_json = osp.join(MAP_OUT_PATH, 'bbox_detections.json')
        mask_json = osp.join(MAP_OUT_PATH, 'mask_detections.json')

        with open(bbox_json) as f:
            bbox_list = json.load(f)
        with open(mask_json) as f:
            mask_list = json.load(f)
        print(f'[DEBUG] bbox_detections.json 共 {len(bbox_list)} 条记录')

        if len(bbox_list) == 0:
            print('>>> 0 条检测框，COCOeval 必全 0，无需再算！')
            return

        print('\nEvaluating BBoxes:')
        bbox_eval = COCOeval(test_coco, test_coco.loadRes(bbox_json), 'bbox')
        bbox_eval.evaluate()
        print('[COCO] 预测框总数:', len(bbox_eval.cocoDt.anns))
        print('[COCO] 唯一类别id:', sorted(set(ann['category_id'] for ann in bbox_eval.cocoDt.anns.values())))
        bbox_eval.accumulate(); bbox_eval.summarize()

        print('\nEvaluating Masks:')
        mask_eval = COCOeval(test_coco, test_coco.loadRes(mask_json), 'segm')
        mask_eval.evaluate(); mask_eval.accumulate(); mask_eval.summarize()

if __name__ == '__main__':
    main()
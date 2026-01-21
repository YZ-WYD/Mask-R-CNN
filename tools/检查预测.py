import numpy as np

# 上一张图的数据
gt_box = np.array([169.8, 67.73, 192.62, 132.55])   # x,y,w,h
dt_boxes = np.array([[145.79, 238.54, 65.66, 187.68],
                     [143.19, 209.57, 58.03, 138.85]])

def iou(b1, b2):
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[0]+b1[2], b2[0]+b2[2])
    y2 = min(b1[1]+b1[3], b2[1]+b2[3])
    if x2 <= x1 or y2 <= y1:
        return 0.0
    inter = (x2-x1)*(y2-y1)
    union = b1[2]*b1[3] + b2[2]*b2[3] - inter
    return inter / union

for i, db in enumerate(dt_boxes):
    print(f'DT#{i} 与 GT 的 IoU = {iou(gt_box, db):.3f}')
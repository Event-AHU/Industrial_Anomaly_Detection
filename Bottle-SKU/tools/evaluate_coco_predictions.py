import argparse
import json
from collections import defaultdict

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval


def iou_xywh(box_a, box_b):
    ax1, ay1, aw, ah = box_a
    bx1, by1, bw, bh = box_b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = inter_w * inter_h
    union = aw * ah + bw * bh - intersection
    return intersection / union if union > 0 else 0.0


def fixed_prf1(coco_gt, predictions, score_thr, iou_thr):
    targets = defaultdict(list)
    for ann in coco_gt.dataset['annotations']:
        if not ann.get('iscrowd', 0):
            targets[(ann['image_id'], ann['category_id'])].append(
                {'bbox': ann['bbox'], 'used': False})

    tp = fp = 0
    for prediction in sorted(predictions, key=lambda item: item['score'], reverse=True):
        if prediction['score'] < score_thr:
            continue
        candidates = targets[(prediction['image_id'], prediction['category_id'])]
        best_iou, best_index = 0.0, -1
        for index, target in enumerate(candidates):
            if not target['used']:
                overlap = iou_xywh(prediction['bbox'], target['bbox'])
                if overlap > best_iou:
                    best_iou, best_index = overlap, index
        if best_iou >= iou_thr and best_index >= 0:
            candidates[best_index]['used'] = True
            tp += 1
        else:
            fp += 1

    fn = sum(1 for items in targets.values() for item in items if not item['used'])
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1, tp, fp, fn


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('annotation')
    parser.add_argument('prediction')
    parser.add_argument('--score', type=float, default=0.25)
    parser.add_argument('--iou', type=float, default=0.5)
    parser.add_argument('--out')
    args = parser.parse_args()

    coco_gt = COCO(args.annotation)
    coco_dt = coco_gt.loadRes(args.prediction)
    coco_eval = COCOeval(coco_gt, coco_dt, 'bbox')
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    with open(args.prediction) as handle:
        predictions = json.load(handle)
    precision, recall, f1, tp, fp, fn = fixed_prf1(
        coco_gt, predictions, args.score, args.iou)
    result = {
        'mAP50_95': float(coco_eval.stats[0]),
        'mAP50': float(coco_eval.stats[1]),
        'mAP75': float(coco_eval.stats[2]),
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'score_threshold': args.score,
        'iou_threshold': args.iou,
        'tp': tp,
        'fp': fp,
        'fn': fn,
    }
    print(json.dumps(result, indent=2, sort_keys=True))
    if args.out:
        with open(args.out, 'w') as handle:
            json.dump(result, handle, indent=2, sort_keys=True)
            handle.write('\n')


if __name__ == '__main__':
    main()

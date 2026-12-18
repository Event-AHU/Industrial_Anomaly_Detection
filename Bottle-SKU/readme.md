## ProDMM

### Paper Information 

* **Prototype-Guided Dynamic Domain Modulation and a Large-Scale Multi-SKU Benchmark for Shampoo Bottle Surface Defect Detection**
  Yuehang Li, Xiao Wang, Qiang Chen, Yangyi Fan, Bo Jiang, Yaowei Wang, Jin Tang
  [[Paper](https://arxiv.org/abs/2610.38194)]

## Environment

Use Python 3.11, MMEngine 0.10.7, MMDetection 3.3.0, and Transformers 4.39.3. The original experiments used PyTorch 2.4.1 and MMCV 2.2.0 with the MMDetection version. Download [[Bottle_SKU](https://huggingface.co/datasets/liyhxx/Bottle_SKU)], set `PYTHONPATH=.`, `BOTTLE_SKU_ROOT`, `BERT_MODEL_PATH`, and `GROUNDING_DINO_CHECKPOINT` to the dataset, [[BERT](https://huggingface.co/bert-base-uncased)] and [[pretrained weight](https://download.openmmlab.com/mmdetection/v3.0/grounding_dino/groundingdino_swinb_cogcoor_mmdet-55949c9c.pth)] paths. The prototype files in `assets/` correspond to the two supplied configs. 

## Train and test

```bash
PYTHONPATH=. python tools/train.py configs/bottle_sku.py --work-dir work_dirs/bottle
PYTHONPATH=. python tools/test.py configs/bottle_sku.py work_dirs/bottle/last_checkpoint.pth \
  --work-dir work_dirs/bottle_test \
  --cfg-options test_evaluator.outfile_prefix=work_dirs/bottle_test/predictions
```

Use `configs/gc10det_sku.py` for the paper's pseudo-domain GC10 split. It requires the prepared GC10-DET-SKU dataset and its five training-SKU prototypes. Dataset files, GroundingDINO weights and the BERT model are not distributed here. Both configs use COCO annotations. Data paths, model paths, output paths and batch sizes can also be changed with `--cfg-options`. Use `tools/evaluate_coco_predictions.py` to calculate fixed-threshold P/R/F1 from COCO prediction JSON files.

## Prototype extraction

`tools/extract_prototypes.py` regenerates the SKU/domain prototypes in `assets/` from a COCO training split using the frozen official GroundingDINO Swin-B Stage-4 features.

```bash
PYTHONPATH=. python tools/extract_prototypes.py \
  --ann-file "$BOTTLE_SKU_ROOT/annotations/train.json" \
  --data-root "$BOTTLE_SKU_ROOT" \
  --checkpoint "$GROUNDING_DINO_CHECKPOINT" \
  --output assets/bottle_sku_prototypes.pt
```

_base_ = ['./ProDMM_base_config.py']

caption_prompt = dict(
    bubble=dict(suffix=' bottle surface defect'),
    depressed=dict(suffix=' bottle surface defect'),
    flare=dict(suffix=' bottle surface defect'),
    fold=dict(suffix=' bottle surface defect'),
    leakage=dict(suffix=' bottle surface defect'),
    scratch=dict(suffix=' bottle surface defect'),
    worn=dict(suffix=' bottle surface defect'))

metainfo = dict(
    classes=(
        'bubble',
        'depressed',
        'flare',
        'fold',
        'leakage',
        'scratch',
        'worn',
    ),
    palette=[
        (220, 20, 60),
        (119, 11, 32),
        (0, 0, 142),
        (0, 0, 230),
        (106, 0, 228),
        (0, 60, 100),
        (0, 80, 100),
    ])

model = dict(
    backbone=dict(prototype_path='./assets/bottle_sku_prototypes.pt'),
    bbox_head=dict(num_classes=7))

work_dir = './work_dirs/bottle_sku'
data_root = '{{$BOTTLE_SKU_ROOT:./data/bottle_sku}}'

train_dataloader = dict(
    dataset=dict(
        caption_prompt=caption_prompt,
        metainfo=metainfo,
        data_root=data_root))
val_dataloader = dict(
    dataset=dict(
        caption_prompt=caption_prompt,
        metainfo=metainfo,
        data_root=data_root))
test_dataloader = dict(
    dataset=dict(
        caption_prompt=caption_prompt,
        metainfo=metainfo,
        data_root=data_root))

val_evaluator = dict(
    ann_file=data_root.rstrip('/') + '/annotations/val.json',
    outfile_prefix='./work_dirs/bottle_sku/predictions/val')
test_evaluator = dict(
    ann_file=data_root.rstrip('/') + '/annotations/val.json',
    outfile_prefix='./work_dirs/bottle_sku/predictions/val')

_base_ = ['./ProDMM_base_config.py']

caption_prompt = dict(
    crease=dict(suffix=' steel surface defect'),
    crescent_gap=dict(suffix=' steel surface defect'),
    inclusion=dict(suffix=' steel surface defect'),
    oil_spot=dict(suffix=' steel surface defect'),
    punching_hole=dict(suffix=' steel surface defect'),
    rolled_pit=dict(suffix=' steel surface defect'),
    silk_spot=dict(suffix=' steel surface defect'),
    waist_folding=dict(suffix=' steel surface defect'),
    water_spot=dict(suffix=' steel surface defect'),
    welding_line=dict(suffix=' steel surface defect'))

metainfo = dict(
    classes=(
        'punching_hole',
        'welding_line',
        'crescent_gap',
        'water_spot',
        'oil_spot',
        'silk_spot',
        'inclusion',
        'rolled_pit',
        'crease',
        'waist_folding',
    ),
    palette=[
        (220, 20, 60),
        (119, 11, 32),
        (0, 0, 142),
        (0, 0, 230),
        (106, 0, 228),
        (0, 60, 100),
        (0, 80, 100),
        (0, 0, 70),
        (0, 0, 192),
        (250, 170, 30),
    ])

model = dict(
    backbone=dict(
        prototype_path='./assets/gc10det_sku_prototypes.pt',
        domain_names=(
            'SKU003',
            'SKU004',
            'SKU005',
            'SKU006',
            'SKU007',
        )),
    bbox_head=dict(num_classes=10),
    pre_feature_da=dict(num_domains=5))

work_dir = './work_dirs/gc10det_sku'
data_root = '{{$GC10_SKU_ROOT:./data/gc10det_sku}}'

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
    outfile_prefix='./work_dirs/gc10det_sku/predictions/val')
test_evaluator = dict(
    ann_file=data_root.rstrip('/') + '/annotations/val.json',
    outfile_prefix='./work_dirs/gc10det_sku/predictions/val')

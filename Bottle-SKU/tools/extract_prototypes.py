import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from mmengine.runner.checkpoint import CheckpointLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from mmdet.models.backbones.swin import SwinTransformer


DEFAULT_SKU_NAMES: Tuple[str, ...] = (
    'SKU11', 'SKU12', 'SKU15', 'SKU16', 'SKU18', 'SKU21', 'SKU23', 'SKU25',
    'SKU26', 'SKU27', 'SKU28', 'SKU29', 'SKU3', 'SKU30', 'SKU31', 'SKU32',
    'SKU33', 'SKU34', 'SKU35', 'SKU36', 'SKU37', 'SKU38', 'SKU39', 'SKU4',
    'SKU41', 'SKU42', 'SKU43', 'SKU44', 'SKU45', 'SKU46', 'SKU47', 'SKU48',
    'SKU49', 'SKU50', 'SKU51', 'SKU52', 'SKU53', 'SKU9')

RGB_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
RGB_STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument('--ann-file', required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument(
        '--sku-names',
        default=None,
        help='comma-separated SKU/domain names; defaults to the 38 Bottle-SKU '
        'names. For GC10-DET-SKU pass SKU003,SKU004,SKU005,SKU006,SKU007.')
    parser.add_argument('--max-samples', type=int, default=100)
    parser.add_argument('--device', default='cuda')
    return parser.parse_args()


def checkpoint_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def collect_images(annotation_path: Path, max_samples: int,
                   sku_names: Sequence[str]) -> Dict[str, List[str]]:
    with annotation_path.open(encoding='utf-8') as file:
        images = json.load(file)['images']
    wanted = set(sku_names)
    grouped: Dict[str, List[str]] = defaultdict(list)
    for image in images:
        file_name = image['file_name']
        sku = Path(file_name).name.split('_', 1)[0]
        if sku in wanted:
            grouped[sku].append(file_name)
    selected = {}
    for sku in sku_names:
        candidates = sorted(grouped[sku])
        if not candidates:
            raise ValueError(f'No train images found for required SKU {sku}.')
        selected[sku] = candidates[:max_samples]
    return selected


def preprocess(path: Path) -> torch.Tensor:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f'Could not read image: {path}')
    height, width = image.shape[:2]
    scale = min(800.0 / width, 1333.0 / height)
    scale = min(scale, 1.0)
    resized = cv2.resize(
        image, (round(width * scale), round(height * scale)),
        interpolation=cv2.INTER_LINEAR)
    height, width = resized.shape[:2]
    padded_height = (height + 31) // 32 * 32
    padded_width = (width + 31) // 32 * 32
    padded = np.zeros((padded_height, padded_width, 3), dtype=np.float32)
    padded[:height, :width] = resized
    rgb = padded[..., ::-1]
    normalized = (rgb - RGB_MEAN) / RGB_STD
    return torch.from_numpy(normalized.transpose(2, 0, 1).copy())


def build_backbone(checkpoint_path: str, device: torch.device) -> SwinTransformer:
    backbone = SwinTransformer(
        pretrain_img_size=384,
        embed_dims=128,
        depths=[2, 2, 18, 2],
        num_heads=[4, 8, 16, 32],
        window_size=12,
        drop_path_rate=0.3,
        patch_norm=True,
        out_indices=(3,),
        with_cp=False)
    checkpoint = CheckpointLoader.load_checkpoint(
        checkpoint_path, map_location='cpu')
    state_dict = checkpoint.get('state_dict', checkpoint.get('model', checkpoint))
    expected_keys = set(backbone.state_dict())
    backbone_state = {
        key[len('backbone.'):]: value
        for key, value in state_dict.items()
        if key.startswith('backbone.') and key[len('backbone.'):] in expected_keys
    }
    missing, unexpected = backbone.load_state_dict(backbone_state, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f'Unexpected Stage-4 backbone load result. missing={missing}, '
            f'unexpected={unexpected}')
    backbone.to(device).eval()
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    return backbone


@torch.inference_mode()
def extract(backbone: SwinTransformer, image_paths: Iterable[Path],
            device: torch.device) -> torch.Tensor:
    features = []
    for index, image_path in enumerate(image_paths, start=1):
        tensor = preprocess(image_path).unsqueeze(0).to(device)
        stage4 = backbone(tensor)[0]
        pooled = F.normalize(stage4.mean(dim=(2, 3)), dim=-1)
        features.append(pooled.cpu())
        if index % 50 == 0:
            print(f'  processed {index}', flush=True)
    return torch.cat(features, dim=0)


def main() -> None:
    args = parse_args()
    annotation_path = Path(args.ann_file).resolve()
    data_root = Path(args.data_root).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    output_path = Path(args.output).resolve()
    metadata_path = output_path.with_suffix('.json')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable.')
    sku_names = (tuple(name.strip() for name in args.sku_names.split(',')
                       if name.strip()) if args.sku_names else DEFAULT_SKU_NAMES)

    selected = collect_images(annotation_path, args.max_samples, sku_names)
    backbone = build_backbone(str(checkpoint_path), device)
    prototypes = []
    counts = {}
    for sku in sku_names:
        image_paths = [data_root / relative_path for relative_path in selected[sku]]
        print(f'Extracting {sku}: {len(image_paths)} images', flush=True)
        image_features = extract(backbone, image_paths, device)
        prototype = F.normalize(image_features.mean(dim=0, keepdim=True), dim=-1)
        prototypes.append(prototype)
        counts[sku] = len(image_paths)
    prototype_tensor = torch.cat(prototypes, dim=0).float().contiguous()
    if prototype_tensor.shape != (len(sku_names), 1024):
        raise AssertionError(f'Unexpected prototype shape {prototype_tensor.shape}.')

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'prototypes': prototype_tensor, 'sku_names': sku_names}, output_path)
    metadata = {
        'feature_source': 'official GroundingDINO Swin-B Stage-4 output',
        'pooling': 'global average pool -> per-image l2 norm -> SKU mean -> l2 norm',
        'shape': list(prototype_tensor.shape),
        'sku_names': list(sku_names),
        'sample_limit_per_sku': args.max_samples,
        'sample_counts': counts,
        'annotation_path': str(annotation_path),
        'data_root': str(data_root),
        'checkpoint_path': str(checkpoint_path),
        'checkpoint_sha256': checkpoint_sha256(checkpoint_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(f'Saved {output_path} with shape {tuple(prototype_tensor.shape)}')
    print(f'Saved {metadata_path}')


if __name__ == '__main__':
    main()

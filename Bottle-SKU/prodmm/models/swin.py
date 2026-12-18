import math
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
from mmcv.cnn import build_norm_layer
from mmcv.cnn.bricks.transformer import FFN
from mmengine.model import BaseModule, ModuleList

from mmdet.registry import MODELS
from mmdet.models.layers import PatchMerging
from .adapter import QLerVLerAdapter
from mmdet.models.backbones.swin import ShiftWindowMSA, SwinTransformer, WindowMSA


DEFAULT_SKU_DOMAINS = (
    'SKU11', 'SKU12', 'SKU15', 'SKU16', 'SKU18', 'SKU21', 'SKU23', 'SKU25',
    'SKU26', 'SKU27', 'SKU28', 'SKU29', 'SKU3', 'SKU30', 'SKU31', 'SKU32',
    'SKU33', 'SKU34', 'SKU35', 'SKU36', 'SKU37', 'SKU38', 'SKU39', 'SKU4',
    'SKU41', 'SKU42', 'SKU43', 'SKU44', 'SKU45', 'SKU46', 'SKU47', 'SKU48',
    'SKU49', 'SKU50', 'SKU51', 'SKU52', 'SKU53', 'SKU9')


class DMM(nn.Module):

    def __init__(
        self,
        embed_dims: int,
        block_dims: Sequence[int],
        domain_names: Sequence[str],
        hidden_dim: int = 256,
        da_embed_dim: int = 256,
        prototype_path: Optional[str] = None,
        prototype_dim: int = 1024,
    ) -> None:
        super().__init__()
        self.embed_dims = embed_dims
        self.block_dims = list(block_dims)
        self.da_embed_dim = da_embed_dim
        self.prototype_dim = prototype_dim
        self.domain_names = tuple(domain_names)
        self.domain_to_idx = {
            name: idx for idx, name in enumerate(self.domain_names)
        }
        if len(self.block_dims) != 24:
            raise ValueError(
                'Pre-feature DA is defined for the 24 blocks of Swin-B, '
                f'but got {len(self.block_dims)} blocks.')

        self.gate_conv = nn.Conv2d(embed_dims, embed_dims, kernel_size=1)
        self.merge_proj = nn.Linear(embed_dims * 2, embed_dims)
        self.domain_feature_proj = nn.Sequential(
            nn.Linear(embed_dims, hidden_dim), nn.GELU())
        self.domain_classifier = nn.Linear(hidden_dim, len(self.domain_names))

        self.param_specs: List[Tuple[int, int]] = []
        self.dmt_total_params = 0
        for dim in self.block_dims:
            per_adapter = 3 * dim + 2
            self.param_specs.append((dim, per_adapter))
            self.dmt_total_params += per_adapter * 2

        self.pre_da_total_params = 2 * da_embed_dim
        self.total_params = self.dmt_total_params + self.pre_da_total_params

        self._load_prototypes(prototype_path)
        dmm_input_dim = prototype_dim
        self.shared_encoder = nn.Sequential(
            nn.Linear(dmm_input_dim, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.GELU())
        self.dmt_heads = nn.ModuleList()
        for _, per_adapter in self.param_specs:
            self.dmt_heads.extend([
                nn.Linear(hidden_dim, per_adapter),
                nn.Linear(hidden_dim, per_adapter),
            ])
        self.da_heads = nn.ModuleDict({
            'defect':
            nn.ModuleDict({
                'q': nn.Linear(hidden_dim, da_embed_dim),
                'v': nn.Linear(hidden_dim, da_embed_dim),
            })
        })
        expected_head_count = 48 + 2
        actual_head_count = len(self.dmt_heads) + sum(
            len(heads) for heads in self.da_heads.values())
        if actual_head_count != expected_head_count:
            raise AssertionError(
                'Unexpected Swin-B DMM head count: '
                f'{actual_head_count} vs {expected_head_count}.')
        self.register_buffer('dmt_base_theta',
                             self._build_dmt_zero_preserving_base())
        self.register_buffer('language_base_theta', torch.zeros(0))

    @staticmethod
    def _load_tensor_payload(path: str):
        try:
            return torch.load(path, map_location='cpu', weights_only=True)
        except TypeError:
            return torch.load(path, map_location='cpu')

    def _load_prototypes(self, prototype_path: Optional[str]) -> None:
        if prototype_path is None:
            raise ValueError('prototype_path is required for prototype DMM.')
        prototype_payload = self._load_tensor_payload(prototype_path)
        if isinstance(prototype_payload, dict):
            prototypes = prototype_payload.get('prototypes')
            prototype_names = tuple(prototype_payload.get('sku_names', ()))
        else:
            prototypes = prototype_payload
            prototype_names = ()
        if not isinstance(prototypes, torch.Tensor):
            raise TypeError('Prototype file must contain a tensor named "prototypes".')
        expected_shape = (len(self.domain_names), self.prototype_dim)
        if tuple(prototypes.shape) != expected_shape:
            raise ValueError(
                f'Prototype tensor must have shape {expected_shape}, got '
                f'{tuple(prototypes.shape)}.')
        if prototype_names and prototype_names != self.domain_names:
            raise ValueError(
                'Prototype SKU order does not match DEFAULT_SKU_DOMAINS: '
                f'{prototype_names} vs {self.domain_names}.')
        self.register_buffer('sku_prototypes', prototypes.float().contiguous())

    def _build_dmt_zero_preserving_base(self) -> torch.Tensor:
        base = torch.zeros(self.dmt_total_params)
        offset = 0
        for dim, per_adapter in self.param_specs:
            for _ in range(2):
                down_size = dim
                base[offset:offset + down_size] = (
                    torch.randn(down_size) / math.sqrt(dim))
                scale_offset = offset + down_size + 1 + dim + dim
                base[scale_offset] = 1.
                offset += per_adapter
        assert offset == self.dmt_total_params
        return base

    def _parse_taler(
        self, vec: torch.Tensor, dim: int
    ) -> Tuple[Dict[str, torch.Tensor], int]:
        bsz = vec.shape[0]
        offset = 0
        size = dim
        down_w = vec[:, offset:offset + size].reshape(bsz, 1, dim)
        offset += size
        down_b = vec[:, offset:offset + 1]
        offset += 1
        size = dim
        up_w = vec[:, offset:offset + size].reshape(bsz, dim, 1)
        offset += size
        up_b = vec[:, offset:offset + dim]
        offset += dim
        scale = vec[:, offset:offset + 1]
        offset += 1
        params = dict(
            down_w=down_w,
            down_b=down_b,
            up_w=up_w,
            up_b=up_b,
            scale=scale,
        )
        return params, offset

    def _parse_dmt_params(self, theta: torch.Tensor):
        params_per_block = []
        offset = 0
        for dim, per_adapter in self.param_specs:
            q_vec = theta[:, offset:offset + per_adapter]
            offset += per_adapter
            v_vec = theta[:, offset:offset + per_adapter]
            offset += per_adapter
            q_params, q_consumed = self._parse_taler(q_vec, dim)
            v_params, v_consumed = self._parse_taler(v_vec, dim)
            if q_consumed != per_adapter or v_consumed != per_adapter:
                raise AssertionError(
                    'TALer parser consumed an unexpected '
                    f'number of values for dim={dim}.')
            params_per_block.append(dict(q=q_params, v=v_params))
        assert offset == theta.shape[1]
        return params_per_block

    def _parse_pre_da_params(self, theta: torch.Tensor) -> Dict:
        if theta.shape[1] != self.pre_da_total_params:
            raise AssertionError(
                f'DMM pre-feature DA slicing expects '
                f'{self.pre_da_total_params} values, but theta contains '
                f'{theta.shape[1]} values.')
        q_residual = theta[:, :self.da_embed_dim]
        v_residual = theta[:, self.da_embed_dim:]
        return {'defect': dict(q_residual=q_residual, v_residual=v_residual)}

    def _run_output_heads(
        self, dmm_feature: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dmt_theta = torch.cat(
            [head(dmm_feature) for head in self.dmt_heads], dim=-1)
        if dmt_theta.shape[1] != self.dmt_total_params:
            raise AssertionError(
                f'DMT head output must be {self.dmt_total_params}, got '
                f'{dmt_theta.shape[1]}.')
        da_theta = torch.cat([
            self.da_heads['defect'][projection](dmm_feature)
            for projection in ('q', 'v')
        ], dim=-1)
        if da_theta.shape[1] != self.pre_da_total_params:
            raise AssertionError(
                f'DA head output must be {self.pre_da_total_params}, got '
                f'{da_theta.shape[1]}.')
        return dmt_theta, da_theta

    def initialize_dynamic_modules(self) -> None:
        for head in self.dmt_heads:
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        for branch_heads in self.da_heads.values():
            for head in branch_heads.values():
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

    def _extract_domain_targets(
        self, batch_data_samples: Optional[Sequence]
    ) -> Optional[torch.Tensor]:
        if not batch_data_samples:
            return None
        targets = []
        for sample in batch_data_samples:
            img_path = self._sample_img_path(sample)
            if img_path is None:
                raise ValueError('Domain target sample has no img_path.')
            sku = img_path.split('/')[-1].split('_')[0]
            if sku not in self.domain_to_idx:
                raise ValueError(
                    f'Unknown training domain {sku!r} parsed from {img_path}; '
                    f'configured domains are {self.domain_names}.')
            targets.append(self.domain_to_idx[sku])
        return torch.tensor(targets, dtype=torch.long)

    @staticmethod
    def _sample_img_path(sample) -> Optional[str]:
        img_path = getattr(sample, 'img_path', None)
        if img_path is None:
            metainfo = getattr(sample, 'metainfo', {})
            if isinstance(metainfo, dict):
                img_path = metainfo.get('img_path')
        return str(img_path) if img_path is not None else None

    def forward(
        self,
        x: torch.Tensor,
        hw_shape: Tuple[int, int],
        batch_data_samples: Optional[Sequence] = None,
    ) -> Tuple[List[Dict[str, Dict[str, torch.Tensor]]], Dict]:
        bsz, _, channels = x.shape
        h, w = hw_shape
        feat = x.view(bsz, h, w, channels).permute(0, 3, 1, 2).contiguous()
        gate_feat = self.gate_conv(feat).permute(0, 2, 3, 1).reshape(bsz, h * w, channels)
        merged = torch.cat([x, gate_feat], dim=-1)
        merged = self.merge_proj(merged)
        pooled = merged.mean(dim=1)

        domain_feat = self.domain_feature_proj(pooled)
        domain_logits = self.domain_classifier(domain_feat)
        domain_probs = F.softmax(domain_logits, dim=-1)
        p_detail = domain_probs @ self.sku_prototypes.to(domain_probs.dtype)
        dmm_feature = self.shared_encoder(p_detail)
        dmt_theta, pre_da_theta = self._run_output_heads(dmm_feature)
        theta = torch.cat([dmt_theta, pre_da_theta], dim=-1)
        if theta.shape[1] != self.total_params:
            raise AssertionError(
                f'DMM output must be {self.total_params}, got {theta.shape[1]}.')
        dmt_effective_theta = dmt_theta + self.dmt_base_theta.to(theta)
        params_per_block = self._parse_dmt_params(dmt_effective_theta)
        pre_da_params = self._parse_pre_da_params(pre_da_theta)

        domain_targets = (
            self._extract_domain_targets(batch_data_samples)
            if self.training else None)
        aux = dict(
            domain_logits=domain_logits,
            domain_probs=domain_probs,
            domain_targets=domain_targets,
            dmt_theta=dmt_theta,
            pre_da_params=pre_da_params,
            domain_context=dict(
                domain_probs=domain_probs,
                pre_da_params=pre_da_params,
            ),
        )
        return params_per_block, aux


class DMTWindowMSA(WindowMSA):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.taler_q = QLerVLerAdapter()
        self.taler_v = QLerVLerAdapter()

    def forward(
        self,
        x: torch.Tensor,
        q_delta: Optional[torch.Tensor] = None,
        v_delta: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads,
                                  C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        if q_delta is not None:
            q_delta = q_delta.reshape(B, N, self.num_heads,
                                      C // self.num_heads).permute(0, 2, 1, 3)
            q = q + q_delta
        if v_delta is not None:
            v_delta = v_delta.reshape(B, N, self.num_heads,
                                      C // self.num_heads).permute(0, 2, 1, 3)
            v = v + v_delta

        q = q * self.scale
        attn = (q @ k.transpose(-2, -1))

        relative_position_bias = self.relative_position_bias_table[
            self.relative_position_index.view(-1)].view(
                self.window_size[0] * self.window_size[1],
                self.window_size[0] * self.window_size[1], -1)
        relative_position_bias = relative_position_bias.permute(
            2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B // nW, nW, self.num_heads, N,
                             N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, N, N)
        attn = self.softmax(attn)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj_drop(self.proj(x))
        return x


class DMTShiftWindowMSA(ShiftWindowMSA):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.w_msa = DMTWindowMSA(
            embed_dims=kwargs['embed_dims'],
            num_heads=kwargs['num_heads'],
            window_size=(kwargs['window_size'], kwargs['window_size']),
            qkv_bias=kwargs.get('qkv_bias', True),
            qk_scale=kwargs.get('qk_scale'),
            attn_drop_rate=kwargs.get('attn_drop_rate', 0.),
            proj_drop_rate=kwargs.get('proj_drop_rate', 0.),
            init_cfg=None)

    def forward(
        self,
        query: torch.Tensor,
        hw_shape: Tuple[int, int],
        q_params: Optional[Dict[str, torch.Tensor]] = None,
        v_params: Optional[Dict[str, torch.Tensor]] = None,
    ):
        B, L, C = query.shape
        H, W = hw_shape
        assert L == H * W, 'input feature has wrong size'
        full_q_delta = None
        full_v_delta = None
        if q_params is not None:
            full_q_delta = self.w_msa.taler_q(query, q_params)
        if v_params is not None:
            full_v_delta = self.w_msa.taler_v(query, v_params)
        query = query.view(B, H, W, C)
        if full_q_delta is not None:
            full_q_delta = full_q_delta.view(B, H, W, C)
        if full_v_delta is not None:
            full_v_delta = full_v_delta.view(B, H, W, C)

        pad_r = (self.window_size - W % self.window_size) % self.window_size
        pad_b = (self.window_size - H % self.window_size) % self.window_size
        query = F.pad(query, (0, 0, 0, pad_r, 0, pad_b))
        if full_q_delta is not None:
            full_q_delta = F.pad(full_q_delta, (0, 0, 0, pad_r, 0, pad_b))
        if full_v_delta is not None:
            full_v_delta = F.pad(full_v_delta, (0, 0, 0, pad_r, 0, pad_b))
        H_pad, W_pad = query.shape[1], query.shape[2]

        if self.shift_size > 0:
            shifted_query = torch.roll(
                query,
                shifts=(-self.shift_size, -self.shift_size),
                dims=(1, 2))
            shifted_q_delta = torch.roll(
                full_q_delta,
                shifts=(-self.shift_size, -self.shift_size),
                dims=(1, 2)) if full_q_delta is not None else None
            shifted_v_delta = torch.roll(
                full_v_delta,
                shifts=(-self.shift_size, -self.shift_size),
                dims=(1, 2)) if full_v_delta is not None else None
            img_mask = torch.zeros((1, H_pad, W_pad, 1), device=query.device)
            h_slices = (slice(0, -self.window_size),
                        slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))
            w_slices = (slice(0, -self.window_size),
                        slice(-self.window_size, -self.shift_size),
                        slice(-self.shift_size, None))
            cnt = 0
            for h in h_slices:
                for w in w_slices:
                    img_mask[:, h, w, :] = cnt
                    cnt += 1
            mask_windows = self.window_partition(img_mask)
            mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0))
            attn_mask = attn_mask.masked_fill(attn_mask == 0, float(0.0)).to(query.dtype)
        else:
            shifted_query = query
            shifted_q_delta = full_q_delta
            shifted_v_delta = full_v_delta
            attn_mask = None

        query_windows = self.window_partition(shifted_query)
        query_windows = query_windows.view(-1, self.window_size**2, C)
        q_delta_windows = None
        v_delta_windows = None
        if shifted_q_delta is not None:
            q_delta_windows = self.window_partition(shifted_q_delta)
            q_delta_windows = q_delta_windows.view(-1, self.window_size**2, C)
        if shifted_v_delta is not None:
            v_delta_windows = self.window_partition(shifted_v_delta)
            v_delta_windows = v_delta_windows.view(-1, self.window_size**2, C)

        attn_windows = self.w_msa(
            query_windows,
            q_delta=q_delta_windows,
            v_delta=v_delta_windows,
            mask=attn_mask)

        attn_windows = attn_windows.view(-1, self.window_size,
                                         self.window_size, C)
        shifted_x = self.window_reverse(attn_windows, H_pad, W_pad)
        if self.shift_size > 0:
            x = torch.roll(
                shifted_x,
                shifts=(self.shift_size, self.shift_size),
                dims=(1, 2))
        else:
            x = shifted_x
        if pad_r > 0 or pad_b:
            x = x[:, :H, :W, :].contiguous()
        x = x.view(B, H * W, C)
        x = self.drop(x)
        return x


class DMTBlock(BaseModule):
    def __init__(
        self,
        embed_dims: int,
        num_heads: int,
        feedforward_channels: int,
        window_size: int = 7,
        shift: bool = False,
        qkv_bias: bool = True,
        qk_scale=None,
        drop_rate: float = 0.,
        attn_drop_rate: float = 0.,
        drop_path_rate: float = 0.,
        act_cfg=dict(type='GELU'),
        norm_cfg=dict(type='LN'),
        with_cp: bool = False,
        init_cfg=None,
    ) -> None:
        super().__init__(init_cfg=init_cfg)
        self.with_cp = with_cp
        self.norm1 = build_norm_layer(norm_cfg, embed_dims)[1]
        self.attn = DMTShiftWindowMSA(
            embed_dims=embed_dims,
            num_heads=num_heads,
            window_size=window_size,
            shift_size=window_size // 2 if shift else 0,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            attn_drop_rate=attn_drop_rate,
            proj_drop_rate=drop_rate,
            dropout_layer=dict(type='DropPath', drop_prob=drop_path_rate),
            init_cfg=None)
        self.norm2 = build_norm_layer(norm_cfg, embed_dims)[1]
        self.ffn = FFN(
            embed_dims=embed_dims,
            feedforward_channels=feedforward_channels,
            num_fcs=2,
            ffn_drop=drop_rate,
            dropout_layer=dict(type='DropPath', drop_prob=drop_path_rate),
            act_cfg=act_cfg,
            add_identity=True,
            init_cfg=None)

    def forward(self, x, hw_shape, block_params):
        def _inner_forward(x):
            identity = x
            x = self.norm1(x)
            q_params = (block_params['q']
                        if block_params is not None else None)
            v_params = (block_params['v']
                        if block_params is not None else None)
            x = self.attn(
                x,
                hw_shape,
                q_params=q_params,
                v_params=v_params)
            x = x + identity
            identity = x
            x = self.norm2(x)
            x = self.ffn(x, identity=identity)
            return x

        if self.with_cp and x.requires_grad:
            x = cp.checkpoint(_inner_forward, x, use_reentrant=False)
        else:
            x = _inner_forward(x)
        return x


class DMTBlockSequence(BaseModule):
    def __init__(
        self,
        embed_dims,
        num_heads,
        feedforward_channels,
        depth,
        window_size=7,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.,
        attn_drop_rate=0.,
        drop_path_rate=0.,
        downsample=None,
        act_cfg=dict(type='GELU'),
        norm_cfg=dict(type='LN'),
        with_cp=False,
        init_cfg=None,
    ) -> None:
        super().__init__(init_cfg=init_cfg)
        if isinstance(drop_path_rate, list):
            drop_path_rates = drop_path_rate
        else:
            drop_path_rates = [drop_path_rate for _ in range(depth)]
        self.blocks = ModuleList()
        for i in range(depth):
            self.blocks.append(
                DMTBlock(
                    embed_dims=embed_dims,
                    num_heads=num_heads,
                    feedforward_channels=feedforward_channels,
                    window_size=window_size,
                    shift=False if i % 2 == 0 else True,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop_rate=drop_rate,
                    attn_drop_rate=attn_drop_rate,
                    drop_path_rate=drop_path_rates[i],
                    act_cfg=act_cfg,
                    norm_cfg=norm_cfg,
                    with_cp=with_cp,
                    init_cfg=None))
        self.downsample = downsample

    def forward(self, x, hw_shape, block_params_slice):
        for local_idx, block in enumerate(self.blocks):
            block_params = (block_params_slice[local_idx]
                            if block_params_slice is not None else None)
            x = block(x, hw_shape, block_params)
        if self.downsample:
            x_down, down_hw_shape = self.downsample(x, hw_shape)
            return x_down, down_hw_shape, x, hw_shape
        return x, hw_shape, x, hw_shape


@MODELS.register_module()
class ProDMMSwinTransformer(SwinTransformer):
    def __init__(
        self,
        *args,
        beta: float = 0.1,
        lambda_reg: float = 1e-4,
        domain_names: Sequence[str] = DEFAULT_SKU_DOMAINS,
        freeze_pretrained_backbone: bool = True,
        da_embed_dim: int = 256,
        router_hidden_dim: int = 256,
        router_init_seed: int = 3407,
        prototype_path: Optional[str] = None,
        prototype_dim: int = 1024,
        **kwargs,
    ) -> None:
        self.beta = beta
        self.lambda_reg = lambda_reg
        self.freeze_pretrained_backbone = freeze_pretrained_backbone
        self.da_embed_dim = da_embed_dim
        self.router_hidden_dim = router_hidden_dim
        self.router_init_seed = router_init_seed
        self.prototype_path = prototype_path
        self.prototype_dim = prototype_dim
        super().__init__(*args, **kwargs)

        embed_dims = kwargs.get('embed_dims', 96)
        depths = kwargs.get('depths', (2, 2, 6, 2))
        num_heads = kwargs.get('num_heads', (3, 6, 12, 24))
        window_size = kwargs.get('window_size', 7)
        mlp_ratio = kwargs.get('mlp_ratio', 4)
        qkv_bias = kwargs.get('qkv_bias', True)
        qk_scale = kwargs.get('qk_scale', None)
        drop_rate = kwargs.get('drop_rate', 0.)
        attn_drop_rate = kwargs.get('attn_drop_rate', 0.)
        drop_path_rate = kwargs.get('drop_path_rate', 0.1)
        patch_norm = kwargs.get('patch_norm', True)
        act_cfg = kwargs.get('act_cfg', dict(type='GELU'))
        norm_cfg = kwargs.get('norm_cfg', dict(type='LN'))
        with_cp = kwargs.get('with_cp', False)
        strides = kwargs.get('strides', (4, 2, 2, 2))

        total_depth = sum(depths)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, total_depth)]
        block_dims = []
        in_channels = embed_dims
        stages = ModuleList()
        for i in range(len(depths)):
            if i < len(depths) - 1:
                downsample = PatchMerging(
                    in_channels=in_channels,
                    out_channels=2 * in_channels,
                    stride=strides[i + 1],
                    norm_cfg=norm_cfg if patch_norm else None,
                    init_cfg=None)
            else:
                downsample = None
            stages.append(
                DMTBlockSequence(
                    embed_dims=in_channels,
                    num_heads=num_heads[i],
                    feedforward_channels=mlp_ratio * in_channels,
                    depth=depths[i],
                    window_size=window_size,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    drop_rate=drop_rate,
                    attn_drop_rate=attn_drop_rate,
                    drop_path_rate=dpr[sum(depths[:i]):sum(depths[:i + 1])],
                    downsample=downsample,
                    act_cfg=act_cfg,
                    norm_cfg=norm_cfg,
                    with_cp=with_cp,
                    init_cfg=None))
            block_dims.extend([in_channels] * depths[i])
            if downsample:
                in_channels = downsample.out_channels
        self.stages = stages
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.router_init_seed)
            self.domain_modulation = DMM(
                embed_dims=embed_dims,
                block_dims=block_dims,
                domain_names=domain_names,
                hidden_dim=router_hidden_dim,
                da_embed_dim=da_embed_dim,
                prototype_path=prototype_path,
                prototype_dim=prototype_dim)
        self.domain_names = tuple(domain_names)
        self._domain_batch_data_samples = None
        self._latest_domain_losses: Dict[str, torch.Tensor] = {}
        self._latest_domain_context = None
        if self.freeze_pretrained_backbone:
            self._freeze_backbone_keep_router_trainable()

    def init_weights(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.router_init_seed)
            super().init_weights()
            torch.manual_seed(self.router_init_seed)
            nn.init.kaiming_uniform_(
                self.domain_modulation.gate_conv.weight, a=math.sqrt(5))
            if self.domain_modulation.gate_conv.bias is not None:
                fan_in, _ = nn.init._calculate_fan_in_and_fan_out(
                    self.domain_modulation.gate_conv.weight)
                bound = 1 / math.sqrt(fan_in)
                nn.init.uniform_(self.domain_modulation.gate_conv.bias,
                                 -bound, bound)
            for layer in (
                    self.domain_modulation.merge_proj,
                    self.domain_modulation.domain_feature_proj[0],
                    self.domain_modulation.domain_classifier,
                    self.domain_modulation.shared_encoder[0],
                    self.domain_modulation.shared_encoder[2]):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)
            self.domain_modulation.initialize_dynamic_modules()
            self.domain_modulation.dmt_base_theta.copy_(
                self.domain_modulation._build_dmt_zero_preserving_base())

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.freeze_pretrained_backbone:
            self.patch_embed.eval()
            self.drop_after_pos.eval()
            self.stages.eval()
            for index in self.out_indices:
                getattr(self, f'norm{index}').eval()
        self.domain_modulation.train(mode)
        return self

    def _freeze_backbone_keep_router_trainable(self):
        for name, param in self.named_parameters():
            param.requires_grad = False
        for param in self.domain_modulation.parameters():
            param.requires_grad = True
        self.patch_embed.eval()
        self.drop_after_pos.eval()
        self.stages.eval()
        for index in self.out_indices:
            getattr(self, f'norm{index}').eval()

    def set_domain_batch_data_samples(self, batch_data_samples):
        self._domain_batch_data_samples = batch_data_samples

    def get_domain_losses(self) -> Dict[str, torch.Tensor]:
        return self._latest_domain_losses

    def get_domain_context(self):
        return self._latest_domain_context

    def clear_domain_context(self):
        self._latest_domain_context = None

    def clear_domain_losses(self):
        self._latest_domain_losses = {}
        self._domain_batch_data_samples = None
        self._latest_domain_context = None

    def forward(self, x):
        x, hw_shape = self.patch_embed(x)
        if self.use_abs_pos_embed:
            x = x + self.absolute_pos_embed
        x = self.drop_after_pos(x)

        block_params, aux = self.domain_modulation(
            x, hw_shape, batch_data_samples=self._domain_batch_data_samples)
        self._latest_domain_context = aux['domain_context']
        outs = []
        offset = 0
        for i, stage in enumerate(self.stages):
            depth = len(stage.blocks)
            stage_params = block_params[offset:offset + depth]
            offset += depth
            x, hw_shape, out, out_hw_shape = stage(x, hw_shape, stage_params)
            if i in self.out_indices:
                norm_layer = getattr(self, f'norm{i}')
                out = norm_layer(out)
                out = out.view(-1, *out_hw_shape, self.num_features[i]).permute(
                    0, 3, 1, 2).contiguous()
                outs.append(out)

        if self.training and aux['domain_targets'] is not None:
            targets = aux['domain_targets'].to(x.device)
            loss_domain = F.cross_entropy(aux['domain_logits'], targets) * self.beta
            dmt_psn_reg = aux['dmt_theta'].pow(2).mean()
            da_residual_terms = [
                residual
                for branch in aux['pre_da_params'].values()
                for residual in (
                    branch['q_residual'], branch['v_residual'])
            ]
            da_residual_reg = (
                torch.stack([term.pow(2).mean()
                             for term in da_residual_terms]).mean()
                if da_residual_terms else dmt_psn_reg.new_zeros(()))
            loss_reg = (dmt_psn_reg + da_residual_reg) * self.lambda_reg
            with torch.no_grad():
                domain_ce = F.cross_entropy(aux['domain_logits'], targets)
                domain_acc = (aux['domain_logits'].argmax(dim=-1) ==
                              targets).float().mean()
                domain_entropy = -(aux['domain_probs'] *
                                   aux['domain_probs'].clamp_min(1e-8).log()
                                  ).sum(dim=-1).mean()
            self._latest_domain_losses = dict(
                loss_domain=loss_domain,
                loss_reg=loss_reg,
                domain_ce=domain_ce,
                domain_acc=domain_acc,
                domain_entropy=domain_entropy,
                dmt_delta_norm=aux['dmt_theta'].norm(dim=-1).mean().detach(),
                reg_dmt_dmm=dmt_psn_reg.detach(),
                reg_da_qv=da_residual_reg.detach(),
            )
        else:
            self._latest_domain_losses = {}
        return outs

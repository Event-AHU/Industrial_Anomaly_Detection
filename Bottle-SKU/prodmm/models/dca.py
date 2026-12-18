from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


class DomainCrossAttention(nn.Module):

    def __init__(self,
                 embed_dim: int = 256,
                 num_heads: int = 8,
                 num_domains: int = 38,
                 num_feature_levels: int = 4,
                 bias_grid_size: int = 16) -> None:
        super().__init__()
        if embed_dim % num_heads:
            raise ValueError('embed_dim must be divisible by num_heads.')
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_feature_levels = num_feature_levels
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.domain_bias = nn.Parameter(
            torch.zeros(num_domains, num_feature_levels, num_heads,
                        bias_grid_size, bias_grid_size))
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for projection in (self.q_proj, self.k_proj, self.v_proj,
                           self.out_proj):
            nn.init.xavier_uniform_(projection.weight)
            nn.init.zeros_(projection.bias)

    def _shape(self, value: Tensor) -> Tensor:
        batch_size, length, _ = value.shape
        return value.view(batch_size, length, self.num_heads,
                          self.head_dim).transpose(1, 2)

    def _interpolated_domain_bias(self, domain_probs: Tensor,
                                  spatial_shapes: Tensor) -> Tensor:
        if spatial_shapes.ndim != 2 or spatial_shapes.shape[1] != 2:
            raise ValueError('spatial_shapes must have shape [num_levels, 2].')
        if spatial_shapes.shape[0] != self.num_feature_levels:
            raise ValueError(
                f'Expected {self.num_feature_levels} neck levels, got '
                f'{spatial_shapes.shape[0]}.')
        weighted_bias = torch.einsum('bd,dlhxy->blhxy', domain_probs,
                                     self.domain_bias)
        level_biases = []
        for level, shape in enumerate(spatial_shapes):
            height, width = int(shape[0]), int(shape[1])
            bias = F.interpolate(
                weighted_bias[:, level], size=(height, width),
                mode='bilinear', align_corners=False)
            level_biases.append(bias.flatten(2))
        return torch.cat(level_biases, dim=-1).unsqueeze(2)

    def forward(self,
                text: Tensor,
                visual_tokens: Tensor,
                visual_pos: Tensor,
                visual_mask: Optional[Tensor],
                spatial_shapes: Tensor,
                domain_probs: Tensor,
                q_residual: Tensor,
                v_residual: Tensor,
                text_mask: Tensor) -> Tensor:
        if visual_tokens.shape != visual_pos.shape:
            raise ValueError('Visual tokens and positional tokens must align.')
        if visual_tokens.shape[0] != text.shape[0]:
            raise ValueError('Text and visual batch dimensions must align.')

        q = self.q_proj(text) + q_residual[:, None, :]
        k = self.k_proj(visual_tokens + visual_pos)
        v = self.v_proj(visual_tokens) + v_residual[:, None, :]
        q = self._shape(q)
        k = self._shape(k)
        v = self._shape(v)

        logits = torch.matmul(q * self.scale, k.transpose(-2, -1))
        logits = logits + self._interpolated_domain_bias(
            domain_probs, spatial_shapes).to(logits.dtype)
        if visual_mask is not None:
            if visual_mask.shape != visual_tokens.shape[:2]:
                raise ValueError('Visual mask and visual tokens must align.')
            logits = logits.masked_fill(
                visual_mask[:, None, None, :], torch.finfo(logits.dtype).min)
        attention = logits.softmax(dim=-1)
        output = torch.matmul(attention, v)
        output = output.transpose(1, 2).reshape(text.shape[0], text.shape[1],
                                                self.embed_dim)
        return self.out_proj(output) * text_mask.unsqueeze(-1).to(output.dtype)

    def bias_l2(self) -> Tensor:
        return self.domain_bias.pow(2).mean()


class DCA(nn.Module):

    def __init__(self,
                 embed_dim: int = 256,
                 num_heads: int = 8,
                 num_domains: int = 38,
                 num_feature_levels: int = 4,
                 bias_grid_size: int = 16,
                 init_seed: int = 3407) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.num_feature_levels = num_feature_levels
        self.init_seed = init_seed
        self.branch_attn = nn.ModuleDict({
            'defect': DomainCrossAttention(
                embed_dim=embed_dim,
                num_heads=num_heads,
                num_domains=num_domains,
                num_feature_levels=num_feature_levels,
                bias_grid_size=bias_grid_size)
        })
        self.residual_gate = nn.Parameter(torch.ones(()))

    def reset_parameters(self) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.init_seed)
            attention = self.branch_attn['defect']
            attention._reset_parameters()
            nn.init.zeros_(attention.out_proj.weight)
            nn.init.zeros_(attention.out_proj.bias)
            nn.init.zeros_(attention.domain_bias)
            nn.init.ones_(self.residual_gate)

    @staticmethod
    def _norm(residual: Tensor) -> Tensor:
        return residual.norm(dim=-1).mean().detach()

    def forward(self,
                text: Tensor,
                text_mask: Tensor,
                visual_tokens: Tensor,
                visual_pos: Tensor,
                visual_mask: Optional[Tensor],
                spatial_shapes: Tensor,
                domain_probs: Tensor,
                branch_params: Dict) -> Tuple[Tensor, Dict[str, Tensor]]:
        q_residual = branch_params['q_residual']
        v_residual = branch_params['v_residual']
        output = self.branch_attn['defect'](
            text=text,
            visual_tokens=visual_tokens,
            visual_pos=visual_pos,
            visual_mask=visual_mask,
            spatial_shapes=spatial_shapes,
            domain_probs=domain_probs,
            q_residual=q_residual,
            v_residual=v_residual,
            text_mask=text_mask)
        stats = {
            'da_defect_q_residual_norm': self._norm(q_residual),
            'da_defect_v_residual_norm': self._norm(v_residual),
            'da_neck_token_count': visual_tokens.new_tensor(
                visual_tokens.shape[1], dtype=torch.float32).detach(),
        }
        return output, stats

    def dab_l2(self) -> Tensor:
        values = [module.bias_l2() for module in self.branch_attn.values()]
        return torch.stack(values).mean()

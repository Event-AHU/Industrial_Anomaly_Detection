from typing import Dict

import torch
import torch.nn as nn


class QLerVLerAdapter(nn.Module):

    def __init__(self) -> None:
        super().__init__()
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor,
                params: Dict[str, torch.Tensor]) -> torch.Tensor:
        down = torch.einsum('bnc,brc->bnr', x, params['down_w'])
        down = down + params['down_b'][:, None, :]
        hidden = self.act(down)
        gate = torch.einsum('bnr,bcr->bnc', hidden, params['up_w'])
        up = gate + params['up_b'][:, None, :]
        scale = params['scale'].view(-1, 1, 1)
        return scale * hidden * up

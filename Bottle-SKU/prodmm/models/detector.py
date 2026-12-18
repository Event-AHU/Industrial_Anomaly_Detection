from typing import Dict, Union

from mmengine.logging import MMLogger
import torch
import torch.nn as nn
from torch import Tensor

from mmdet.registry import MODELS
from mmdet.structures import SampleList

from mmdet.models.detectors.grounding_dino import GroundingDINO

from .dca import DCA


@MODELS.register_module()
class ProDMM(GroundingDINO):

    def __init__(self,
                 freeze_lm: bool = False,
                 pre_feature_da: Dict = None,
                 *args,
                 **kwargs) -> None:
        self.freeze_lm = freeze_lm
        self.pre_feature_da_cfg = dict(pre_feature_da or {})
        self._latest_pre_da_stats: Dict[str, Tensor] = {}
        super().__init__(*args, **kwargs)
        cfg = dict(self.pre_feature_da_cfg)
        cfg.pop('type', None)
        init_seed = cfg.get('init_seed', 3407)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(init_seed)
            self.pre_feature_da = DCA(embed_dim=self.embed_dims, **cfg)
        if self.freeze_lm:
            self.language_model.requires_grad_(False)
            self.language_model.eval()
        self._log_trainable_parameter_summary()

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.freeze_lm:
            self.language_model.eval()
        return self

    def init_weights(self) -> None:
        super().init_weights()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(3407)
            nn.init.xavier_uniform_(self.text_feat_map.weight)
            nn.init.zeros_(self.text_feat_map.bias)
        self.pre_feature_da.reset_parameters()

    def _count_params(self, module):
        total = sum(p.numel() for p in module.parameters())
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        return total, trainable

    def _log_trainable_parameter_summary(self) -> None:
        logger = MMLogger.get_current_instance()
        total, trainable = self._count_params(self)
        logger.info(
            '[Prototype-DMM] parameter summary: '
            f'total={total:,} ({total / 1e6:.2f}M), '
            f'trainable={trainable:,} ({trainable / 1e6:.2f}M), '
            f'trainable_ratio={trainable / max(total, 1):.4%}')

        for name in ('backbone', 'language_model', 'pre_feature_da', 'neck',
                     'encoder', 'decoder', 'bbox_head'):
            if hasattr(self, name) and getattr(self, name) is not None:
                module = getattr(self, name)
                sub_total, sub_trainable = self._count_params(module)
                logger.info(
                    '[Prototype-DMM] '
                    f'{name}: total={sub_total:,} ({sub_total / 1e6:.2f}M), '
                    f'trainable={sub_trainable:,} '
                    f'({sub_trainable / 1e6:.2f}M)')

    def _clear_domain_runtime_state(self) -> None:
        self.backbone.clear_domain_context()
        self.backbone.clear_domain_losses()

    def forward_encoder(self, feat: Tensor, feat_mask: Tensor,
                        feat_pos: Tensor, spatial_shapes: Tensor,
                        level_start_index: Tensor, valid_ratios: Tensor,
                        text_dict: Dict) -> Dict:
        text_token_mask = text_dict['text_token_mask']
        domain_context = self.backbone.get_domain_context()
        if domain_context is None:
            raise RuntimeError(
                'The backbone did not provide the current batch '
                'domain-routing context.')
        da_text, da_stats = self.pre_feature_da(
            text_dict['embedded'], text_token_mask, feat, feat_pos, feat_mask,
            spatial_shapes, domain_context['domain_probs'],
            domain_context['pre_da_params']['defect'])
        memory_text_input = text_dict['embedded'] + (
            self.pre_feature_da.residual_gate * da_text)
        self._latest_pre_da_stats = da_stats
        encoder_kwargs = dict(
            query=feat,
            query_pos=feat_pos,
            key_padding_mask=feat_mask,
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            valid_ratios=valid_ratios,
            memory_text=memory_text_input,
            text_attention_mask=~text_token_mask,
            position_ids=text_dict['position_ids'],
            text_self_attention_masks=text_dict['masks'])
        try:
            memory, memory_text = self.encoder(**encoder_kwargs)
        finally:
            self.backbone.clear_domain_context()
            encoder_kwargs.clear()
        return dict(
            memory=memory,
            memory_mask=feat_mask,
            spatial_shapes=spatial_shapes,
            memory_text=memory_text,
            text_token_mask=text_token_mask)

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:
        self.backbone.set_domain_batch_data_samples(batch_data_samples)
        try:
            losses = super().loss(batch_inputs, batch_data_samples)
            domain_losses = dict(self.backbone.get_domain_losses())
            if domain_losses:
                domain_losses['loss_reg'] = (
                    domain_losses['loss_reg'] +
                    self.backbone.lambda_reg * self.pre_feature_da.dab_l2())
                domain_losses.update(self._latest_pre_da_stats)
                losses.update(domain_losses)
            return losses
        finally:
            self._clear_domain_runtime_state()
            self._latest_pre_da_stats = {}

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        self.backbone.set_domain_batch_data_samples(batch_data_samples)
        try:
            return super().predict(
                batch_inputs, batch_data_samples, rescale=rescale)
        finally:
            self._clear_domain_runtime_state()

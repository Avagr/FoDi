import logging
import math
from dataclasses import dataclass
from functools import partial
from typing import Callable, List, Optional, Tuple

import torch
import torch.backends.cuda
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.distributed.fsdp import fully_shard
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.activations import get_activation

from fodi.config import ANY_VALUE, BaseConfig, StrEnum, D, drop_removed_settings
from fodi.nn.llm import ActivationType

log = logging.getLogger(__name__)


class SdpaBackendType(StrEnum):
    """SDPA backend to use"""
    math = "math"
    efficient = "efficient"
    cudnn = "cudnn"
    flash = "flash"
    all = "all"


REMOVED_VIT_SETTINGS = {
    "image_model_type": "siglip",
    "attention_type": "sdpa",
    "resize_mode": "siglip",
    "normalize": "siglip",
    # Without a reader, read by the resizing of other ViTs, or to initialize a model from
    # the weights of a pretrained ViT
    "image_pos_patch_size": ANY_VALUE,
    "image_dropout_rate": ANY_VALUE,
    "pad_value": ANY_VALUE,
    "init_path": ANY_VALUE,
}
"""`VitConfig` settings of the research code that saved configs still hold
(`drop_removed_settings`): the ViT is a SigLIP one, with its resizing and normalization"""


@dataclass
class VitConfig(BaseConfig):
    """Config for a SigLIP vision transformer"""
    image_default_input_size: Tuple[int, int] = (336, 336)
    image_patch_size: int = 14
    image_emb_dim: int = 1024
    image_num_heads: int = 16
    image_num_key_value_heads: int = 16
    image_num_layers: int = 24
    image_head_dim: int = 64
    image_mlp_dim: int = 4096
    image_mlp_activations: ActivationType = ActivationType.gelu
    image_num_pos: int = 577
    image_norm_eps: float = 1e-5
    attention_dropout: float = 0.0
    residual_dropout: float = 0.0
    initializer_range: float = 0.02

    float32_attention: bool = True

    sdpa_backend: SdpaBackendType = SdpaBackendType.all

    activation_checkpointing: bool = True
    """Allow activation checkpointing for each layer"""

    def __post_init__(self):
        self.image_default_input_size = tuple(self.image_default_input_size)  # type: ignore[assignment]

    @classmethod
    def update_legacy_settings(cls, config: D) -> D:
        if "truncate_pos_ids" in config:
            del config["truncate_pos_ids"]
        return drop_removed_settings(config, REMOVED_VIT_SETTINGS, "vision_backbone.vit")

    @property
    def image_num_patch(self):
        h, w = self.image_default_input_size
        return h // self.image_patch_size, w // self.image_patch_size

    def build(self, device):
        return SiglipVisionTransformer(self)


def vit_activation_checkpoint_function(cfg: VitConfig):
    preserve_rng_state = (
        (cfg.attention_dropout != 0.0) or (cfg.residual_dropout != 0.0)
    )
    from torch.utils.checkpoint import checkpoint

    return partial(
        checkpoint,
        preserve_rng_state=preserve_rng_state,
        use_reentrant=False,
    )


class ViTMultiHeadDotProductAttention(nn.Module):
    """MDPA for the image ViT"""

    def __init__(self, config: VitConfig, use_bias: bool = True, input_dim=None, out_dim=None, device=None):
        super().__init__()
        self.config = config
        self.use_bias = use_bias

        self.embed_dim = config.image_emb_dim
        self.num_heads = config.image_num_heads
        self.head_dim = config.image_head_dim
        self.num_key_value_heads = config.image_num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.initializer_range = config.initializer_range

        if input_dim is None:
            input_dim = self.embed_dim

        self.wq = nn.Linear(
            input_dim,
            self.num_heads * self.head_dim,
            bias=use_bias,
            device=device,
            )
        self.wk = nn.Linear(
            input_dim,
            self.num_key_value_heads * self.head_dim,
            bias=use_bias,
            device=device,
            )
        self.wv = nn.Linear(
            input_dim,
            self.num_key_value_heads * self.head_dim,
            bias=use_bias,
            device=device,
        )
        if out_dim == -1:
            self.wo = None
        else:
            self.wo = nn.Linear(
                self.num_heads * self.head_dim,
                out_dim or self.embed_dim,
                bias=use_bias,
                device=device,
            )
        self.attention_dropout: Optional[nn.Dropout] = None
        if config.attention_dropout > 0:
            self.attention_dropout = nn.Dropout(config.attention_dropout)
        self.residual_dropout = nn.Dropout(config.residual_dropout)
        sdpa_backend_list = []
        if config.sdpa_backend in [SdpaBackendType.all, SdpaBackendType.flash]:
            sdpa_backend_list.append(SDPBackend.FLASH_ATTENTION)
        if config.sdpa_backend in [SdpaBackendType.all, SdpaBackendType.cudnn]:
            sdpa_backend_list.append(SDPBackend.CUDNN_ATTENTION)
        if config.sdpa_backend in [SdpaBackendType.all, SdpaBackendType.efficient]:
            sdpa_backend_list.append(SDPBackend.EFFICIENT_ATTENTION)
        if config.sdpa_backend in [SdpaBackendType.all, SdpaBackendType.math]:
            sdpa_backend_list.append(SDPBackend.MATH)
        self.sdpa_backend_list = sdpa_backend_list

    def reset_parameters(self):
        nn.init.normal_(self.wq.weight, std=self.initializer_range)
        nn.init.normal_(self.wk.weight, std=self.initializer_range)
        nn.init.normal_(self.wv.weight, std=self.initializer_range)
        if self.wo is not None:
            nn.init.normal_(self.wo.weight, std=self.initializer_range)
        if self.use_bias:
            nn.init.constant_(self.wq.bias, 0)
            nn.init.constant_(self.wk.bias, 0)
            nn.init.constant_(self.wv.bias, 0)
            if self.wo is not None:
                nn.init.constant_(self.wo.bias, 0)

    def _split_heads(self, hidden_states, num_heads) -> torch.Tensor:
        return hidden_states.reshape(hidden_states.shape[:2] + (num_heads, self.head_dim))

    def _merge_heads(self, hidden_states) -> torch.Tensor:
        return hidden_states.reshape(hidden_states.shape[:2] + (self.embed_dim,))

    def forward(self, inputs_q: torch.Tensor, inputs_kv: Optional[torch.Tensor] = None, attn_mask=None) -> torch.Tensor:

        if inputs_kv is not None:
            inputs_k = inputs_kv
            inputs_v = inputs_kv
        else:
            inputs_k = inputs_q
            inputs_v = inputs_q

        xq, xk, xv = self.wq(inputs_q), self.wk(inputs_k), self.wv(inputs_v)

        xq = self._split_heads(xq, self.num_heads)
        xk = self._split_heads(xk, self.num_key_value_heads)
        xv = self._split_heads(xv, self.num_key_value_heads)

        if self.num_heads != self.num_key_value_heads:
            xk = xk.repeat_interleave(self.num_key_value_groups, dim=2, output_size=self.num_heads)
            xv = xv.repeat_interleave(self.num_key_value_groups, dim=2, output_size=self.num_heads)

        og_dtype = xq.dtype

        if self.config.float32_attention:
            xq = xq.to(torch.float)
            xk = xk.to(torch.float)

        if self.config.float32_attention:
            xv = xv.to(torch.float32)
        if inputs_kv is not None:
            with sdpa_kernel(self.sdpa_backend_list):
                attn_output = F.scaled_dot_product_attention(
                    xq.transpose(1, 2).contiguous(),
                    xk.transpose(1, 2).contiguous(),
                    xv.transpose(1, 2).contiguous(),
                    attn_mask=attn_mask,
                    is_causal=False,
                    dropout_p=self.config.attention_dropout
                ).transpose(1, 2)
        else:
            attn_output = F.scaled_dot_product_attention(
                xq.transpose(1, 2).contiguous(),
                xk.transpose(1, 2).contiguous(),
                xv.transpose(1, 2).contiguous(),
                attn_mask=attn_mask,
                is_causal=False,
                dropout_p=self.config.attention_dropout
            ).transpose(1, 2)
        attn_output = attn_output.to(og_dtype)
        attn_output = self._merge_heads(attn_output)
        if self.wo is not None:
            attn_output = self.wo(attn_output)
        attn_output = self.residual_dropout(attn_output)

        return attn_output


class ViTMLP(nn.Module):

    def __init__(self, config: VitConfig, device=None):
        super().__init__()
        self.config = config

        self.w1 = nn.Linear(
            config.image_emb_dim,
            config.image_mlp_dim,
            bias=True,
            device=device,
        )
        # Activation function.
        self.act = get_activation(config.image_mlp_activations)
        self.w2 = nn.Linear(
            config.image_mlp_dim,
            config.image_emb_dim,
            bias=True,
            device=device,
        )

    def reset_parameters(self):
        v_cfg = self.config
        nn.init.trunc_normal_(self.w1.weight, std=math.sqrt(1 / v_cfg.image_emb_dim), a=-2.0, b=2.0)
        nn.init.trunc_normal_(self.w2.weight, std=math.sqrt(1 / v_cfg.image_mlp_dim), a=-2.0, b=2.0)
        nn.init.zeros_(self.w1.bias)
        nn.init.zeros_(self.w2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.w1(x)
        x = self.act(x)
        x = self.w2(x)
        return x


class BlockCollection(nn.Module):

    def __init__(self, config: VitConfig, device=None):
        super().__init__()
        self.config = config
        self._activation_checkpoint_fn: Optional[Callable] = None
        self.resblocks = nn.ModuleList([
            ResidualAttentionBlock(config, device) for _ in range(config.image_num_layers)
        ])

    def reset_parameters(self):
        for r in self.resblocks:
            r.reset_parameters()

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        hidden_states = []
        for r in self.resblocks:
            if self._activation_checkpoint_fn:
                x = self._activation_checkpoint_fn(r, x)
            else:
                x = r(x)
            hidden_states.append(x)
        return hidden_states


class ResidualAttentionBlock(nn.Module):

    def __init__(self, config: VitConfig, device=None):
        super().__init__()
        self.config = config
        self.attention = ViTMultiHeadDotProductAttention(config)
        self.feed_forward = ViTMLP(config)
        self.attention_norm = nn.LayerNorm(
            config.image_emb_dim,
            eps=config.image_norm_eps,
            device=device,
        )
        self.ffn_norm = nn.LayerNorm(
            config.image_emb_dim,
            eps=config.image_norm_eps,
            device=device,
        )

    def reset_parameters(self):
        self.attention.reset_parameters()
        self.feed_forward.reset_parameters()
        self.attention_norm.reset_parameters()
        self.ffn_norm.reset_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x))
        x = x + self.feed_forward(self.ffn_norm(x))
        return x


class SiglipVisionTransformer(nn.Module):

    def __init__(self, config: VitConfig, device=None):
        super().__init__()
        self.config = config
        # positional embeddings
        self.scale = config.image_emb_dim ** -0.5
        self.num_prefix_tokens: int = 0 # no class embeddings
        self.positional_embedding = nn.Parameter(
            torch.zeros(config.image_num_pos, config.image_emb_dim, device=device),
        )

        image_patch_size = config.image_patch_size
        self.patch_embedding = nn.Linear(
            image_patch_size * image_patch_size * 3,
            config.image_emb_dim,
            bias=True,
            device=device,
        )

        self.transformer = BlockCollection(config, device)

    def apply_activation_checkpointing(self):
        fn = vit_activation_checkpoint_function(self.config)
        if self.config.activation_checkpointing:
            self.transformer.resblocks = nn.ModuleList([
                checkpoint_wrapper(x, checkpoint_fn=fn) for x in self.transformer.resblocks])


    def reset_parameters(self):
        nn.init.normal_(self.positional_embedding, std=self.scale)
        nn.init.normal_(self.patch_embedding.weight, std=0.02)
        nn.init.zeros_(self.patch_embedding.bias)
        self.transformer.reset_parameters()

    def apply_fsdp2(self, *args, **kwargs):
        for block in self.transformer.resblocks:
            fully_shard(block, *args, **kwargs)
        fully_shard(self, *args, **kwargs)

    def add_pos_emb(self, x: torch.Tensor, patch_num: int) -> torch.Tensor:
        pos_emb = self.positional_embedding

        pos_emb = pos_emb.reshape(
            (int(math.sqrt(pos_emb.shape[0])), int(math.sqrt(pos_emb.shape[0])), pos_emb.shape[1])
        )

        (patch_num_0, patch_num_1) = patch_num

        if pos_emb.shape[0] != patch_num_0 or pos_emb.shape[1] != patch_num_1:
            # Dervied from https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py
            # antialias: default True in jax.image.resize
            pos_emb = pos_emb.unsqueeze(0).permute(0, 3, 1, 2)
            pos_emb = F.interpolate(
                pos_emb, size=(patch_num_0, patch_num_1), mode="bicubic", align_corners=False, antialias=True,
            )
            pos_emb = pos_emb.permute(0, 2, 3, 1).squeeze(0)

        pos_emb = pos_emb.reshape(-1, pos_emb.shape[-1])
        x = x + pos_emb[None, :, :].to(x.dtype)
        return x

    def forward(self, x: torch.Tensor, patch_num: int = None) -> List[torch.Tensor]:
        """
        : param x: (batch_size, num_patch, n_pixels)
        """
        if patch_num is None:
            patch_num = self.config.image_num_patch
        B, N, D = x.shape

        x = self.patch_embedding(x)

        # class embeddings and positional embeddings
        x = self.add_pos_emb(x, patch_num)

        hidden_states = self.transformer(x)
        return hidden_states



"""
Adapted from
[MosaiclML](https://github.com/mosaicml/examples.git) and
[minGPT](https://github.com/karpathy/minGPT.git)
"""

from __future__ import annotations

import dataclasses
import logging
import math
from abc import abstractmethod
from dataclasses import field
from functools import partial
from typing import Callable, List, Optional, Tuple, Union

import torch
import torch.backends.cuda
import torch.nn as nn
import torch.nn.functional as F
from torch import einsum
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import checkpoint_wrapper
from torch.distributed.fsdp import fully_shard
from torch.nn.attention.flex_attention import BlockMask, flex_attention

from fodi.config import ANY_VALUE, BaseConfig, StrEnum, drop_removed_settings
from fodi.tokenizer import TokenizerConfig
from fodi.torch_util import ensure_finite_, BufferCache
from fodi.nn.varlen_attention import VarlenPlan, varlen_attention

log = logging.getLogger(__name__)

# sdpa handles GQA natively (without materializing repeated KV heads) on CUDA and CPU from 2.6 onwards
_SDPA_SUPPORTS_GQA = tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 6)


class AttentionLayerNormType(StrEnum):
    olmo = "olmo"
    """
    Use the Attention LayerNorm (QK-norm) from OLMo.
    """

    qwen3 = "qwen3"
    """
    Use the Attention LayerNorm (QK-norm) from Qwen3.
    """


class ActivationType(StrEnum):
    quick_gelu = "quick_gelu"
    gelu = "gelu"
    gelu_pytorch_tanh = "gelu_pytorch_tanh"
    relu = "relu"
    silu = "silu"
    swiglu = "swiglu"


class LlmActivationCheckpointMode(StrEnum):
    whole_layer = "whole_layer"
    """
    Checkpoint every transformer layer.
    """

    one_in_two = "one_in_two"
    """
    Checkpoint one in two transformer layers.
    """

    one_in_three = "one_in_three"
    """
    Checkpoint one in three transformer layers.
    """

    one_in_four = "one_in_four"
    """
    Checkpoint one in four transformer layers.
    """

    two_in_three = "two_in_three"
    """
    Checkpoint two out of every three transformer layers.
    """

    three_in_four = "three_in_four"
    """
    Checkpoint three out of four of every transformer layers.
    """

    fine_grained = "fine_grained"
    """
    Focus checkpointing on where it is cheap to recompute and saves most memory.
    """


def llm_activation_checkpoint_function(cfg: 'LlmConfig') -> Callable:
    preserve_rng_state = (
        (cfg.attention_dropout != 0.0) or
        (cfg.response_residual_dropout != 0.0) or
        (cfg.residual_dropout != 0.0)
    )
    from torch.utils.checkpoint import checkpoint

    return partial(
        checkpoint,
        preserve_rng_state=preserve_rng_state,
        use_reentrant=False,
    )


class ModuleType(StrEnum):
    in_module = "in"
    out_module = "out"
    emb = "emb"
    final_out = "final_out"


def init_weights(
    config: LlmConfig,
    module: Union[nn.Linear, nn.Embedding],
    d: Optional[int] = None,
    layer_id: Optional[int] = None,
    std_factor: float = 1.0,
    type_of_module: Optional[ModuleType] = None,
) -> None:
    """
    Initialize weights of a linear or embedding module.

    :param config: The model config.
    :param module: The linear or embedding submodule to initialize.
    :param d: The effective input dimensionality of the weights. This could be smaller than the actual dimensions
        for fused layers.
    :param layer_id: When set, the standard deviation for the "mitchell" method will be adjusted by
        ``1 / sqrt(2 * (layer_id + 1))``.
    """
    d = d if d is not None else config.d_model
    std = config.init_std * std_factor
    if config.init_cutoff_factor is not None:
        cutoff_value = config.init_cutoff_factor * std
        if hasattr(module, "weight"):
            nn.init.trunc_normal_(module.weight, mean=0.0, std=std, a=-cutoff_value, b=cutoff_value)
        else:
            nn.init.trunc_normal_(module, mean=0.0, std=std, a=-cutoff_value, b=cutoff_value)
    else:
        if hasattr(module, "weight"):
            nn.init.normal_(module.weight, mean=0.0, std=std)
        else:
            nn.init.normal_(module, mean=0.0, std=std)

    if isinstance(module, nn.Linear):
        if module.bias is not None:
            nn.init.zeros_(module.bias)

        if getattr(module, "_is_residual", False):
            with torch.no_grad():
                module.weight.div_(math.sqrt(2 * config.n_layers))


REMOVED_LLM_SETTINGS = {
    "block_type": "sequential",
    "layer_norm_type": "rms",
    "activation_type": "swiglu",
    "rope": True,
    "rope_type": "default",
    "attention_type": "sdpa",
    "full_attention_layers": None,
    "norm_after": False,
    "can_predict_extra_tokens": False,
    "init_fn": "normal",
    # Only read by the block, RoPE and attention variants refused above, or to initialize
    # a model from the weights of a pretrained LLM
    "rope_factor": ANY_VALUE,
    "rope_high_freq_factor": ANY_VALUE,
    "rope_low_freq_factor": ANY_VALUE,
    "rope_original_max_position_embeddings": ANY_VALUE,
    "rope_attention_factor": ANY_VALUE,
    "rope_beta_fast": ANY_VALUE,
    "rope_beta_slow": ANY_VALUE,
    "rope_mscale": ANY_VALUE,
    "rope_mscale_all_dim": ANY_VALUE,
    "rope_truncate": ANY_VALUE,
    "sliding_attention_rope_scaling": ANY_VALUE,
    "float32_attention": ANY_VALUE,
    "moe_num_experts": ANY_VALUE,
    "moe_top_k": ANY_VALUE,
    "moe_mlp_impl": ANY_VALUE,
    "moe_log_expert_assignment": ANY_VALUE,
    "moe_shared_expert": ANY_VALUE,
    "moe_lbl_in_fp32": ANY_VALUE,
    "moe_interleave": ANY_VALUE,
    "moe_loss_weight": ANY_VALUE,
    "moe_zloss_weight": ANY_VALUE,
    "moe_dropless": ANY_VALUE,
    "moe_capacity_factor": ANY_VALUE,
    "init_path": ANY_VALUE,
    "init_incremental": ANY_VALUE,
}
"""`LlmConfig` settings of the research code that saved configs still hold
(`drop_removed_settings`): the blocks are sequential, with RMS norms, SwiGLU and RoPE"""


@dataclasses.dataclass
class LlmConfig(BaseConfig):
    """Configuration for a multi-layer transformer"""

    d_model: int = 768
    """
    The hidden size of the model.
    """

    n_heads: int = 12
    """
    The number of self-attention heads.
    """

    n_kv_heads: Optional[int] = None
    """
    The number of heads to use for keys and values. Defaults to `n_heads`.
    Set this to ``None`` or ``n_heads`` for normal multi-head attention.
    Set this to 1 for multi-query attention.
    Set it to some in-between value for Llama2-style grouped query attention.
    """

    head_dim: Optional[int] = None
    """
    The head dimensionality for the attention mechanism.
    """

    qkv_bias: bool = False  # qwen models use bias in kvq layers
    """
    Do QKV projection a bias
    """

    clip_qkv: Optional[float] = None
    """
    Clip QKV to this value when set.
    """

    n_layers: int = 12
    """
    The number of layers/blocks.
    """

    mlp_ratio: int = 4
    """
    The ratio of the inner MLP dimensionality to ``d_model``.
    This is only used when ``mlp_hidden_size`` is not set.
    """

    mlp_hidden_size: Optional[int] = None
    """
    Set the exact hidden size for the MLP. Otherwise the inner MLP hidden size will be set to `mlp_ratio * d_model`.
    """

    rope_full_precision: bool = True
    """
    If ``True``, apply RoPE embeddings at full precision regardless of the input type. Otherwise,
    apply RoPE at the precision of the input.
    """

    rope_theta: float = 10000.
    """
    RoPE theta parameter.
    """

    attention_dropout: float = 0.0
    """
    The dropout probability within the attention modules.
    """

    attention_layer_norm: bool = False
    """
    Apply layer norm to the keys and queries within the attention mechanism.
    This can help stabilize training.
    """

    attention_layer_norm_type: AttentionLayerNormType = AttentionLayerNormType.olmo
    """
    The type of attention layer norm to use.
    """

    residual_dropout: float = 0.1
    """
    The dropout probability for the MLP and attention output within each block.
    """

    response_residual_dropout: float = 0.0
    """
    Dropout applied only to loss/response tokens
    """

    layer_norm_with_affine: bool = True
    """
    Whether to include bias and weight parameters for the layer norms.
    This only affects layer norms that are immediately followed by a linear layer in the forward pass,
    so everything except QK-norms. To turn off affines for QK norms as well, set :attr:`attention_layer_norm_with_affine`
    to ``False``.
    """

    layer_norm_eps: Optional[float] = None
    """
    epsilon for layer norms
    """

    attention_layer_norm_with_affine: bool = True
    """
    Toggle affine transform for the QK norms.
    """

    max_sequence_length: int = 1024
    """
    Size of the RoPE cache, must be > the max position id the model will see. 
    """

    max_position_embeddings: Optional[int] = None
    """
    Max positional embeddings to use in RoPE cache
    """

    include_bias: bool = True
    """
    Whether or not to include bias parameters in linear layers.
    """

    bias_for_layer_norm: Optional[bool] = None
    """
    Whether or not to include bias parameters in layer norm.
    When this is None (the default), it inherits the setting from include_bias.
    """

    embedding_dropout: float = 0.1
    """The dropout probability for embeddings."""

    scale_logits: bool = False
    """If ``True``, scale the output logits by ``1 / sqrt(d_model)``."""

    vocab_size: int = 50257
    """Vocabulary size of the model."""

    additional_vocab_size: Optional[int] = 128
    """Number of additional tokens to have the input embeddings for"""

    weight_tying: bool = True
    """Whether to tie output linear weights to the input embedding"""

    embedding_size: Optional[int] = 50304
    """
    The number of embeddings, i.e. the number of tokens. If set to ``None`` it will default
    to ``vocab_size``. If ``vocab_size`` is not a multiple of 128, setting this to the
    next multiple of 128 that's greater than ``vocab_size`` can improve throughput
    substantially.
    """

    use_position_ids: bool = True
    """
    Whether to use position IDs in the model.
    The model operation regarding positional embeddings changes depending on this variable.
    """

    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    """
    Tokenizer configuration.
    """

    new_embedding_init_range: float = 0.02
    """How to initialize embedding for new tokens"""

    initializer_range: float = 0.02
    """
    standard deviation to for initializing the weight models
    """

    normalize_input_embeds: bool = False
    """
    Normalize input embeddings (both for text and images) before 
    """

    activation_checkpoint: Optional[LlmActivationCheckpointMode] = LlmActivationCheckpointMode.whole_layer
    """
    Where to use activation checkpoint if activation_checkpoint is enabled
    """

    compile: Optional[str] = "blocks"
    """
    How to compile the transformer if compilation is requested
    """

    fix_pad_tokenizer: bool = False
    """
    Use embedding_size instead of vocab_size for padding the tokenizer
    """

    init_std: Optional[float] = 0.02
    init_cutoff_factor: Optional[float] = None

    def build(self, cache, device=None) -> 'Llm':
        return Llm(self, cache, device)

    def build_tokenizer(self):
        if self.fix_pad_tokenizer:
            pad_tokenizer_to = self.embedding_size or self.vocab_size
        else:
            pad_tokenizer_to = self.vocab_size
        return self.tokenizer.build(pad_tokenizer_to=pad_tokenizer_to)

    @property
    def effective_n_kv_heads(self) -> int:
        if self.n_kv_heads is None:
            return self.n_heads
        else:
            return self.n_kv_heads

 
    @classmethod
    def update_legacy_settings(cls, config):
        """Remove deprecated keys from old checkpoints."""
        # Remove deprecated keys that are no longer used
        deprecated_keys = ["mm_rope", "debug"]
        for key in deprecated_keys:
            if key in config:
                log.warning(f"Removing deprecated '{key}' key from {cls.__name__}.")
                del config[key]
        return drop_removed_settings(config, REMOVED_LLM_SETTINGS, "llm")

class StaticKVCache:
    """Preallocated key/value buffers of every layer for block-diffusion decoding, written in
    place instead of concatenated on every pass. `prepare` names the slots the next pass
    writes, `[length, length + num_tokens)`, through an index tensor, and the window of
    slots the pass attends over, at least that far: a CUDA graph of the pass reads the same
    window on every replay, so the window may be rounded up, with the bias hiding the slots
    beyond the written ones (the buffers are zero-filled, so those hold no NaN). `commit`
    moves `length` past the tokens that stay (the prompt, a finished block); the slots after
    it are rewritten by the next pass. The buffers of a layer are allocated on its first
    write, in the dtype of the keys"""

    def __init__(self, n_layers: int, capacity: int, device: torch.device):
        self.capacity = capacity
        self.length = 0
        self.window = 0
        self.slots = torch.empty(capacity, dtype=torch.long, device=device)
        self.keys: List[Optional[torch.Tensor]] = [None] * n_layers
        self.values: List[Optional[torch.Tensor]] = [None] * n_layers

    def prepare(self, num_tokens: int, window: Optional[int] = None):
        """The next pass writes `num_tokens` tokens after the committed prefix and attends
        over the first `window` slots, those tokens included (the default: exactly them)"""
        end = self.length + num_tokens
        window = end if window is None else window
        assert end <= window <= self.capacity, \
            f"{end} tokens and a window of {window} do not fit a cache of {self.capacity}"
        torch.arange(self.length, end, out=self.slots[:num_tokens])
        self.window = window

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Write `(B, n_kv_heads, num_tokens, head_dim)` keys and values into the prepared
        slots of this layer and return the window of its buffers"""
        num_tokens = k.shape[2]
        assert self.length + num_tokens <= self.window, "the pass was not prepared"
        if self.keys[layer] is None:
            shape = (k.shape[0], k.shape[1], self.capacity, k.shape[3])
            self.keys[layer] = k.new_zeros(shape)
            self.values[layer] = v.new_zeros(shape)
        slots = self.slots[:num_tokens]
        self.keys[layer].index_copy_(2, slots, k)
        self.values[layer].index_copy_(2, slots, v)
        return self.keys[layer][:, :, :self.window], self.values[layer][:, :, :self.window]

    def commit(self, num_tokens: int):
        """Keep the first `num_tokens` tokens written after the committed prefix"""
        self.length += num_tokens
        assert self.length <= self.capacity


class Llm(nn.Module):
    def __init__(self, config: LlmConfig, cache, device):
        super().__init__()
        self.config = config
        self.blocks = nn.ModuleList(
            [OLMoSequentialBlock(i, config, cache, device) for i in range(config.n_layers)])
        self.ln_f = LayerNormBase.build(config)
        self.emb_drop = nn.Dropout(config.embedding_dropout)
        if config.additional_vocab_size is not None:
            self.wte = Embedding(
                config.embedding_size or config.vocab_size,
                config.additional_vocab_size,
                config.d_model,
                device=device,
                initializer_range=config.initializer_range,
                new_embed_initializer_range=config.new_embedding_init_range
            )
        else:
            self.wte = nn.Embedding(
                config.embedding_size or config.vocab_size, config.d_model, device=device)
        self.activation_checkpointing_fn = None
        if not config.weight_tying:
            self.ff_out = nn.Linear(
                config.d_model,
                config.embedding_size or config.vocab_size,
                bias=config.include_bias,
                device=device,
            )

    def reset_parameters(self) -> None:
        if self.config.additional_vocab_size:
            init_weights(
                self.config,
                self.wte.embedding,  # type: ignore
                std_factor=(0.5 * math.sqrt(self.config.d_model)) if self.config.scale_logits else 1.0,
                type_of_module=ModuleType.emb,
            )
            if self.config.additional_vocab_size is not None:
                nn.init.normal_(self.wte.new_embedding, std=self.config.new_embedding_init_range)
        else:
            init_weights(
                self.config,
                self.wte.weight,  # type: ignore
                std_factor=(0.5 * math.sqrt(self.config.d_model)) if self.config.scale_logits else 1.0,
                type_of_module=ModuleType.emb,
            )

        self.ln_f.reset_parameters()
        if hasattr(self, "ff_out"):
            init_weights(self.config, self.ff_out, type_of_module=ModuleType.final_out)
        for block in self.blocks:
            block.reset_parameters()


    def apply_fsdp2(self, **kwargs):
        for block in self.blocks:
            fully_shard(block, **kwargs)
        fully_shard(self.wte, **kwargs)
        if self.config.weight_tying:
            fully_shard([self.ln_f], **kwargs)
        else:
            fully_shard([self.ff_out, self.ln_f], **kwargs)

    def apply_activation_checkpointing(self):
        fn = llm_activation_checkpoint_function(self.config)
        if self.config.activation_checkpoint == LlmActivationCheckpointMode.one_in_two:
            self.blocks = nn.ModuleList([block if ix % 2 == 0 else checkpoint_wrapper(block, checkpoint_fn=fn)
                                         for ix, block in enumerate(self.blocks)])
        else:
            self.blocks = nn.ModuleList([checkpoint_wrapper(block, checkpoint_fn=fn) for block in self.blocks])

    def apply_compile(self, **kwargs):
        if self.config.compile == "blocks":
            for block in self.blocks:
                block.compile(**kwargs)
        elif self.config.compile is not None:
            raise NotImplementedError(self.config.compile)

    # No forward method since this is only used as part of a `Molmo` model


class Embedding(nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        num_new_embeddings: int,
        features: int,
        device: Union[str, torch.device],
        initializer_range: float = 0.02,
        new_embed_initializer_range: float = 0.02,
    ):
        super().__init__()
        self.initializer_range = initializer_range
        self.new_embed_initializer_range = new_embed_initializer_range
        self.embedding = nn.Parameter(
            torch.zeros(num_embeddings, features, device=device),
        )
        self.new_embedding = nn.Parameter(
            torch.zeros(num_new_embeddings, features, device=device),
        )

    def reset_parameters(self):
        nn.init.normal_(self.embedding, std=self.initializer_range)
        nn.init.normal_(self.new_embedding, std=self.new_embed_initializer_range)

    def forward(self, x: torch.Tensor, logits=False) -> torch.Tensor:
        if logits:
            # Used for computing the logits with weight tying being used
            # We re-use the forward method since using the raw weight can cause errors with FSDP
            return F.linear(x, self.embedding, None)
        # One lookup per table: concatenating the tables would copy both on every call
        num_embeddings = self.embedding.shape[0]
        if self.new_embedding.shape[0] == 0:
            return F.embedding(x, self.embedding)
        is_new = x >= num_embeddings
        base = F.embedding(x.clamp(max=num_embeddings - 1), self.embedding)
        new = F.embedding((x - num_embeddings).clamp(min=0), self.new_embedding)
        return torch.where(is_new.unsqueeze(-1), new, base)


class Dropout(nn.Dropout):
    def __init__(
        self,
        p: float = 0.5,
        inplace: bool = False,
        mask_p: float = 0,
    ):
        super().__init__(p, inplace)
        self.mask_p = mask_p

    def forward(self, input: torch.Tensor, drop_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        :param input: A tensor of shape `(batch_size, seq_len, embed_dim)`
        :param drop_mask: A tensor of shape `(batch_size, seq_len)` with values of zero or one.
        """
        if self.p == 0.0 and (self.mask_p is None or self.mask_p == 0.0):
            return input
        else:
            if self.mask_p > 0. and self.training:
                assert drop_mask is not None
                drop_mask = drop_mask.to(input.dtype)
                keep_prob = 1.0 - self.p
                keep_prob2 = 1.0 - self.mask_p
                keep_prob = drop_mask * keep_prob2 + (1 - drop_mask) * keep_prob
                keep_prob = keep_prob.unsqueeze(-1)
                dropout_shape = list(input.shape)
                keep_prob = keep_prob.broadcast_to(dropout_shape)
                multiplier = input.new_empty(dropout_shape).bernoulli_(keep_prob)
                multiplier.div_(keep_prob)
                return input * multiplier
            else:
                return F.dropout(input, self.p, self.training, self.inplace)


class LayerNormBase(nn.Module):
    def __init__(
        self,
        config: LlmConfig,
        *,
        size: Optional[int] = None,
        elementwise_affine: Optional[bool] = True,
        eps: float = 1e-05,
        weight_initializer: Optional[Callable] = torch.ones,
        bias_initializer: Optional[Callable] = torch.zeros,
        device=None
    ):
        super().__init__()
        self.config = config
        self.eps = self.config.layer_norm_eps or eps
        self.normalized_shape = (size or config.d_model,)
        if elementwise_affine or (elementwise_affine is None and self.config.layer_norm_with_affine):
            self.weight = nn.Parameter(weight_initializer(self.normalized_shape, device=device))
            use_bias = self.config.bias_for_layer_norm
            if use_bias is None:
                use_bias = self.config.include_bias
            if use_bias:
                self.bias = nn.Parameter(bias_initializer(self.normalized_shape, device=device))
            else:
                self.register_parameter("bias", None)
        else:
            self.register_parameter("bias", None)
            self.register_parameter("weight", None)

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @classmethod
    def build(cls, config: LlmConfig, size: Optional[int] = None, **kwargs) -> LayerNormBase:
        return RMSLayerNorm(config, size=size, **kwargs)


    def reset_parameters(self):
        if self.weight is not None:
            torch.nn.init.ones_(self.weight)  # type: ignore
        if self.bias is not None:
            torch.nn.init.zeros_(self.bias)  # type: ignore


class RMSLayerNorm(LayerNormBase):
    """
    RMS layer norm, a simplified :class:`LayerNorm` implementation
    """

    def __init__(
        self,
        config: LlmConfig,
        size: Optional[int] = None,
        elementwise_affine: Optional[bool] = None,
        eps: float = 1e-5,
    ):
        super().__init__(config, size=size, elementwise_affine=elementwise_affine, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(enabled=False, device_type=x.device.type):
            og_dtype = x.dtype
            x = x.to(torch.float32)
            variance = x.pow(2).mean(-1, keepdim=True)
            x = x * torch.rsqrt(variance + self.eps)
            x = x.to(og_dtype)

        if self.weight is not None:
            if self.bias is not None:
                return self.weight * x + self.bias
            else:
                return self.weight * x
        else:
            return x


class RotaryEmbedding(nn.Module):
    """
    [Rotary positional embeddings (RoPE)](https://arxiv.org/abs/2104.09864).
    """

    def __init__(self, config: LlmConfig, cache: BufferCache, device=None):
        super().__init__()
        self.config = config
        self.__cache = cache

    def warmup_cache(self, device):
        if self.config.max_sequence_length is not None:
            self.get_rotary_embedding(self.config.max_sequence_length, device)

    def get_rotary_embedding(
        self,
        seq_len: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        sin_key = "rope_pos_sin"
        cos_key = "rope_pos_cos"
        if (
            (pos_sin := self.__cache.get(sin_key)) is not None
            and (pos_cos := self.__cache.get(cos_key)) is not None
            and pos_sin.shape[-2] >= seq_len
            and pos_cos.shape[-2] >= seq_len
        ):
            if pos_sin.device != device:
                pos_sin = pos_sin.to(device)
                # This guard seems to prevent certain kinds of compiling errors and graphs breaks,
                # presumably due to the buffer cache modification confusing the compiler,
                # but it is hard to pin down why its sometimes needed and sometimes isn't
                if not torch.compiler.is_compiling():
                    self.__cache[sin_key] = pos_sin
            if pos_cos.device != device:
                pos_cos = pos_cos.to(device)
                if not torch.compiler.is_compiling():
                    self.__cache[cos_key] = pos_cos
            return pos_sin[:, :, :seq_len, :], pos_cos[:, :, :seq_len, :]

        with torch.autocast(device.type, enabled=False):
            dim = self.config.head_dim if self.config.head_dim is not None else self.config.d_model // self.config.n_heads
            inv_freq = 1.0 / (
                self.config.rope_theta ** (torch.arange(0, dim, 2, device=device, dtype=torch.float) / dim)
            )
            seq = torch.arange(seq_len, device=device, dtype=torch.float)
            freqs = einsum("i , j -> i j", seq, inv_freq)
            positions = torch.cat((freqs, freqs), dim=-1)
            pos_sin, pos_cos = positions.sin()[None, None, :, :], positions.cos()[None, None, :, :]
        self.__cache[sin_key] = pos_sin
        self.__cache[cos_key] = pos_cos
        return pos_sin, pos_cos

    def rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        B, nh, T, hs = x.size()
        x = x.view(B, nh, T, 2, hs // 2)
        x1, x2 = x.unbind(dim=-2)
        return torch.cat((-x2, x1), dim=-1)

    def apply_rotary_pos_emb(self, pos_sin: torch.Tensor, pos_cos: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return ((t * pos_cos) + (self.rotate_half(t) * pos_sin)).to(t.dtype)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply RoPE to query (``q``) and key (``k``) matrices.

        :param q: The query matrix of shape ``(batch_size, num_heads, seq_len, head_size)``.
        :param k: The key matrix of shape ``(batch_size, num_kv_heads, seq_len, head_size)``.

        :returns: The query and key matrices after RoPE has been applied.
        """
        if self.config.rope_full_precision:
            q_, k_ = q.float(), k.float()
        else:
            q_, k_ = q, k

        with torch.autocast(q.device.type, enabled=False):
            batch_size = q_.shape[0]
            query_len, key_len = q_.shape[-2], k_.shape[-2]  # could be different if layer_past not None
            if position_ids is not None:
                freqs_cis_len = (self.config.max_position_embeddings or self.config.max_sequence_length)
            else:
                freqs_cis_len = key_len
            pos_sin, pos_cos = self.get_rotary_embedding(freqs_cis_len, q_.device)
            pos_sin = pos_sin.type_as(q_)
            pos_cos = pos_cos.type_as(q_)
            if position_ids is not None:
                assert query_len == key_len, "Query and key lengths must be equal when using position IDs."
                pos_sin = pos_sin[0, 0][position_ids].view(
                    (batch_size, 1, key_len, pos_sin.shape[-1])
                )
                pos_cos = pos_cos[0, 0][position_ids].view(
                    (batch_size, 1, key_len, pos_cos.shape[-1])
                )
            q_ = self.apply_rotary_pos_emb(
                pos_sin[:, :, key_len - query_len : key_len, :],
                pos_cos[:, :, key_len - query_len : key_len, :],
                q_,
            )
            k_ = self.apply_rotary_pos_emb(pos_sin, pos_cos, k_)
        return q_.type_as(q), k_.type_as(k)


class Activation(nn.Module):
    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    @property
    @abstractmethod
    def output_multiplier(self) -> float:
        raise NotImplementedError


class SwiGLU(Activation):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x, gate = x.chunk(2, dim=-1)
        return F.silu(gate) * x

    @property
    def output_multiplier(self) -> float:
        return 0.5


class LlamaSwiGLU(Activation):
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        return F.silu(x1) * x2

    @property
    def output_multiplier(self) -> float:
        return 0.5


class OLMoBlock(nn.Module):
    """
    A base class for transformer block implementations.
    """

    def __init__(self, layer_id: int, config: LlmConfig, cache: BufferCache, device=None):
        super().__init__()
        self.layer_id = layer_id
        self.config = config
        self.hidden_size = (
            config.mlp_hidden_size if config.mlp_hidden_size is not None else config.mlp_ratio * config.d_model
        )
        self.__cache = cache
        if config.head_dim is None:
            assert config.d_model % config.n_heads == 0
        self.head_dim = config.head_dim if config.head_dim is not None else config.d_model // config.n_heads

        # Dropout.
        self.dropout = Dropout(config.residual_dropout, mask_p=config.response_residual_dropout)

        # Layer norms.
        self.k_norm: Optional[LayerNormBase] = None
        self.q_norm: Optional[LayerNormBase] = None
        if config.attention_layer_norm:
            assert config.effective_n_kv_heads is not None
            k_norm_size = (
                self.head_dim
                if config.attention_layer_norm_type == AttentionLayerNormType.qwen3 else
                self.head_dim * config.effective_n_kv_heads
            )
            self.k_norm = LayerNormBase.build(
                config,
                size=k_norm_size,
                elementwise_affine=config.attention_layer_norm_with_affine,
            )
            q_norm_size = self.head_dim if config.attention_layer_norm_type == AttentionLayerNormType.qwen3 else None
            self.q_norm = LayerNormBase.build(config, size=q_norm_size, elementwise_affine=config.attention_layer_norm_with_affine)

        # Make sure QKV clip coefficient is positive, otherwise it's not well-defined.
        if config.clip_qkv is not None:
            assert config.clip_qkv > 0

        # Activation function.
        self.act = SwiGLU()
        assert (self.act.output_multiplier * self.hidden_size) % 1 == 0

        # Attention output projection.
        input_dim = config.head_dim * config.n_heads if config.head_dim is not None else config.d_model
        self.attn_out = nn.Linear(
            input_dim, config.d_model,
            bias=config.include_bias,
            device=device
        )

        # Feed-forward output projection.
        self.ff_out = nn.Linear(
            int(self.act.output_multiplier * self.hidden_size),
            config.d_model,
            bias=config.include_bias,
            device=device,
        )
        self.ff_out._is_residual = True  # type: ignore

        # Rotary embeddings.
        self.rotary_emb = RotaryEmbedding(config, self.__cache, device)

    def reset_parameters(self):
        if self.k_norm is not None:
            self.k_norm.reset_parameters()
        if self.q_norm is not None:
            self.q_norm.reset_parameters()
        init_weights(
            self.config,
            self.attn_out,
            d=self.config.d_model,
            layer_id=self.layer_id,
            type_of_module=ModuleType.out_module,
        )
        init_weights(
            self.config,
            self.ff_out,
            d=self.ff_out.in_features,
            layer_id=self.layer_id,
            type_of_module=ModuleType.out_module,
        )

    @classmethod
    def _cast_attn_bias(cls, bias: torch.Tensor, input_dtype: torch.dtype) -> torch.Tensor:
        target_dtype = input_dtype
        # NOTE: `is_autocast_enabled()` only checks for CUDA autocast, so we use the separate function
        # `is_autocast_cpu_enabled()` for CPU autocast.
        # See https://github.com/pytorch/pytorch/issues/110966.
        if bias.device.type == "cuda" and torch.is_autocast_enabled():
            target_dtype = torch.get_autocast_gpu_dtype()
        elif bias.device.type == "cpu" and torch.is_autocast_cpu_enabled():
            target_dtype = torch.get_autocast_cpu_dtype()
        if bias.dtype != target_dtype:
            bias = bias.to(target_dtype)
            ensure_finite_(bias, check_neg_inf=True, check_pos_inf=False)
        return bias

    def _scaled_dot_product_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        drop_mask: Optional[torch.Tensor] = None,
        dropout_p: float = 0.0,
        is_causal: bool = False,
    ) -> torch.Tensor:
        """
        Computes scaled dot product attention on query, key and value tensors, using an optional
        attention mask if passed, and applying dropout if a probability greater than 0.0 is specified.
        """
        if attn_mask is not None:
            attn_mask = attn_mask.to(q.device)

        assert k.size(1) == v.size(1)
        num_kv_heads = k.size(1)
        num_q_heads = q.size(1)
        gqa_kwargs = {}
        if num_q_heads != num_kv_heads:
            assert num_q_heads % num_kv_heads == 0
            if _SDPA_SUPPORTS_GQA:
                gqa_kwargs = {"enable_gqa": True}
            else:
                # older torch's sdpa doesn't support GQA, so we're doing this
                k = k.repeat_interleave(num_q_heads // num_kv_heads, dim=1, output_size=num_q_heads)
                v = v.repeat_interleave(num_q_heads // num_kv_heads, dim=1, output_size=num_q_heads)

        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=dropout_p,
            is_causal=is_causal,
            **gqa_kwargs,
        )

    def attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        attention_bias: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        drop_mask: Optional[torch.Tensor] = None,
        layer_past: Optional[Union[Tuple[torch.Tensor, torch.Tensor], StaticKVCache]] = None,
        use_cache: bool = False,
        attn_plan: Optional[VarlenPlan] = None,
        block_mask: Optional[BlockMask] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        B, T, C = q.size()  # batch size, sequence length, d_model
        dtype = k.dtype

        # Optionally apply layer norm to keys and queries.
        if self.q_norm is not None and self.k_norm is not None and self.config.attention_layer_norm_type != AttentionLayerNormType.qwen3:
            q = self.q_norm(q).to(dtype=dtype)
            k = self.k_norm(k).to(dtype=dtype)

        # Move head forward to be next to the batch dim.
        # shape: (B, nh, T, hs)
        q = q.view(B, T, self.config.n_heads, self.head_dim)
        # shape: (B, n_kv_h, T, hs)
        k = k.view(B, T, self.config.effective_n_kv_heads, self.head_dim)
        if self.q_norm is not None and self.k_norm is not None and self.config.attention_layer_norm_type == AttentionLayerNormType.qwen3:
            q = self.q_norm(q).to(dtype=dtype)
            k = self.k_norm(k).to(dtype=dtype)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        # shape: (B, n_kv_h, T, hs)
        v = v.view(B, T, self.config.effective_n_kv_heads, self.head_dim).transpose(1, 2)

        # Apply rotary embeddings
        q, k = self.rotary_emb(q, k, position_ids=position_ids)

        if isinstance(layer_past, StaticKVCache):
            k, v = layer_past.update(self.layer_id, k, v)
        elif layer_past is not None:
            past_key, past_value = layer_past
            k = torch.cat((past_key.to(k.device), k), dim=-2)
            v = torch.cat((past_value.to(v.device), v), dim=-2)

        present = (k, v) if use_cache else None
        query_len, key_len = q.shape[-2], k.shape[-2]  # could be different if layer_past not None

        if attn_plan is not None:
            # The mask as flash-attn varlen documents instead of a dense bias (exact, see
            # `fodi/nn/varlen_attention.py`); the plan already includes the causal structure
            assert layer_past is None and attention_bias is None, "attn_plan replaces the bias"
            return self.attn_out(varlen_attention(q, k, v, attn_plan)), present

        if block_mask is not None:
            # The mask as a flex-attention BlockMask instead of a dense bias (exact, see
            # docs/flex_attention.md); fused into one kernel only inside torch.compile
            assert layer_past is None and attention_bias is None, "block_mask replaces the bias"
            assert not (self.training and self.config.attention_dropout > 0), \
                "flex attention has no attention dropout"
            att = flex_attention(q, k, v, block_mask=block_mask, enable_gqa=q.shape[1] != k.shape[1])
            att = att.transpose(1, 2).contiguous().view(B, T, C)
            return self.attn_out(att), present

        if attention_bias is not None:
            # Resize and cast attention bias.
            # The current dtype of the attention bias might not match the dtype that the SDP attn function will
            # run in if AMP is enabled, and this can be a problem if some tokens are masked out due to padding
            # as down-casting the attention bias to the autocast precision will result in -infs, which will
            # cause the SDP attn function to produce NaNs.
            if attention_bias.shape[2] == query_len:
                # The bias may hold rows for the query positions only (e.g. during block-diffusion
                # generation, where keeping all rows would grow O(seq_len^2))
                attention_bias = attention_bias[:, :, :, :key_len]
            else:
                attention_bias = attention_bias[:, :, key_len - query_len : key_len, :key_len]
            attention_bias = self._cast_attn_bias(attention_bias, dtype)

        # Get the attention scores.
        # shape: (B, nh, T, hs)
        att = self._scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attention_bias,
            drop_mask=drop_mask,
            dropout_p=0.0 if not self.training else self.config.attention_dropout,
            is_causal=attention_bias is None,
        )

        # Re-assemble all head outputs side-by-side.
        att = att.transpose(1, 2).contiguous().view(B, T, C)

        # Apply output projection.
        return self.attn_out(att), present

    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,
        attention_bias: Optional[torch.FloatTensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        drop_mask: Optional[torch.Tensor] = None,
        layer_past: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        raise NotImplementedError


class OLMoSequentialBlock(OLMoBlock):
    """
    This is a typical transformer block where the output is computed as ``MLP(LN(x + Attention(LN(x))))``
    (plus another skip connection).
    """

    def __init__(self, layer_id: int, config: LlmConfig, cache: BufferCache, device=None):
        super().__init__(layer_id, config, cache, device)
        # Layer norms.
        self.attn_norm = LayerNormBase.build(config)
        self.ff_norm = LayerNormBase.build(config)
        # Attention input projection. Projects x -> (q, k, v)

        self.fused_dims = (
            config.n_heads * self.head_dim,
            config.effective_n_kv_heads * self.head_dim,
            config.effective_n_kv_heads * self.head_dim,
        )
        self.att_proj = nn.Linear(
            config.d_model, sum(self.fused_dims),
            bias=config.include_bias or config.qkv_bias,
            device=device
        )
        # Feed-forward input projection.
        self.ff_proj = nn.Linear(
            config.d_model, self.hidden_size, bias=config.include_bias, device=device)

    def reset_parameters(self):
        super().reset_parameters()
        self.attn_norm.reset_parameters()
        self.ff_norm.reset_parameters()
        # NOTE: the standard deviation for these weights does not depend on the layer.
        init_weights(
            self.config, self.att_proj, d=self.config.d_model, layer_id=None, type_of_module=ModuleType.in_module
        )
        init_weights(
            self.config, self.ff_proj, d=self.config.d_model, layer_id=None, type_of_module=ModuleType.in_module
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_bias: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        drop_mask: Optional[torch.Tensor] = None,
        layer_past: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        attn_plan: Optional[VarlenPlan] = None,
        block_mask: Optional[BlockMask] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        # Get query, key, value projections.
        # shape:
        #  - for regular attn q, k, v: (batch_size, seq_len, d_model)
        #  - for multi-query attn q: (batch_size, seq_len, d_model)
        #                      k, v: (batch_size, seq_len, d_model // n_heads)
        #  - for group query attn q: (batch_size, seq_len, d_model)
        #                      k, v: (batch_size, seq_len, d_model // n_kv_heads)
        atten_in = self.attn_norm(x)
        qkv = self.att_proj(atten_in)

        if self.config.clip_qkv is not None:
            qkv.clamp_(min=-self.config.clip_qkv, max=self.config.clip_qkv)

        q, k, v = qkv.split(self.fused_dims, dim=-1)

        # Get attention scores.
        att, cache = self.attention(
            q, k, v, attention_bias, position_ids=position_ids, drop_mask=drop_mask,
            layer_past=layer_past, use_cache=use_cache,
            attn_plan=attn_plan, block_mask=block_mask)

        # Add attention scores.
        # shape: (B, T, C)
        x = x + self.dropout(att, drop_mask=drop_mask)

        # Add feed-forward projection.
        # shape: (batch_size, seq_len, d_model)
        og_x = x

        x = self.ff_norm(x)

        x = self.ff_proj(x)
        x = self.act(x)
        x = self.ff_out(x)

        x = self.dropout(x, drop_mask=drop_mask)
        x = og_x + x

        return x, cache



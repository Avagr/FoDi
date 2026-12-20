"""FoDi: a vision-language model that decodes its answer by block diffusion

The answer is written one block of `block_size` tokens at a time. A block starts as MASK
tokens; every forward pass predicts all of them and the most confident predictions are kept,
until the block has no MASK left. Then the next block starts.

Attention rule (the one the model is trained with). A prompt is laid out as

    BOS, image tokens (with their "Image N" labels), text

and the text is cut into blocks, counted over the text alone:

- BOS sees itself;
- an image token sees BOS and every image token;
- a text token sees BOS, every image token and the text of the blocks up to its own
  (both directions inside its block).

The layers reproduce the operations of the training code in the same order and dtypes, so a
converted checkpoint decodes the same tokens here as there.
"""
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import PreTrainedModel
from transformers.modeling_outputs import MaskedLMOutput

from .configuration_fodi import FoDiConfig


class FoDiRMSNorm(nn.Module):
    def __init__(self, size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(enabled=False, device_type=x.device.type):
            og_dtype = x.dtype
            x = x.to(torch.float32)
            variance = x.pow(2).mean(-1, keepdim=True)
            x = x * torch.rsqrt(variance + self.eps)
            x = x.to(og_dtype)
        return self.weight * x


class FoDiEmbedding(nn.Module):
    """The vocabulary of the language model and, in a second table, the tokens added to it"""

    def __init__(self, num_embeddings: int, num_new_embeddings: int, features: int):
        super().__init__()
        self.embedding = nn.Parameter(torch.zeros(num_embeddings, features))
        self.new_embedding = nn.Parameter(torch.zeros(num_new_embeddings, features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        num_embeddings = self.embedding.shape[0]
        is_new = x >= num_embeddings
        base = F.embedding(x.clamp(max=num_embeddings - 1), self.embedding)
        new = F.embedding((x - num_embeddings).clamp(min=0), self.new_embedding)
        return torch.where(is_new.unsqueeze(-1), new, base)


class FoDiKVCache:
    """Preallocated keys and values of every layer for block-diffusion decoding

    A pass writes the keys and values of its tokens after the committed prefix and attends
    over both. `commit` keeps tokens (the prompt, a finished block); what a pass wrote after
    the committed prefix is overwritten by the next pass, which is how a block is decoded:
    every pass recomputes its masked positions.
    """

    def __init__(self, num_layers: int, capacity: int):
        self.capacity = capacity
        self.length = 0
        self.keys: list[Optional[torch.Tensor]] = [None] * num_layers
        self.values: list[Optional[torch.Tensor]] = [None] * num_layers

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Write `(B, kv_heads, T, head_dim)` keys and values after the committed prefix and
        return the keys and values up to their end"""
        end = self.length + k.shape[2]
        if end > self.capacity:
            raise ValueError(f"{end} tokens do not fit a cache of {self.capacity}")
        if self.keys[layer] is None:
            shape = (k.shape[0], k.shape[1], self.capacity, k.shape[3])
            self.keys[layer] = k.new_zeros(shape)
            self.values[layer] = v.new_zeros(shape)
        self.keys[layer][:, :, self.length:end] = k
        self.values[layer][:, :, self.length:end] = v
        return self.keys[layer][:, :, :end], self.values[layer][:, :, :end]

    def commit(self, num_tokens: int):
        """Keep the first `num_tokens` tokens written after the committed prefix"""
        self.length += num_tokens


def rotary_tables(position_ids: torch.Tensor, head_dim: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Sine and cosine of the rotary angles, `(B, 1, T, head_dim)` in float32"""
    device = position_ids.device
    with torch.autocast(device.type, enabled=False):
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float) / head_dim))
        freqs = position_ids[:, :, None].float() * inv_freq
        angles = torch.cat((freqs, freqs), dim=-1)
        return angles.sin()[:, None], angles.cos()[:, None]


def apply_rotary(t: torch.Tensor, pos_sin: torch.Tensor, pos_cos: torch.Tensor) -> torch.Tensor:
    """Rotate `(B, heads, T, head_dim)` queries or keys, in float32"""
    t_ = t.float()
    with torch.autocast(t.device.type, enabled=False):
        batch_size, num_heads, seq_len, head_dim = t_.shape
        x1, x2 = t_.view(batch_size, num_heads, seq_len, 2, head_dim // 2).unbind(dim=-2)
        rotated = (t_ * pos_cos) + (torch.cat((-x2, x1), dim=-1) * pos_sin)
    return rotated.type_as(t)


class FoDiBlock(nn.Module):
    """Pre-norm decoder layer: grouped-query attention with per-head QK norm, SwiGLU MLP"""

    def __init__(self, config: FoDiConfig, layer_id: int):
        super().__init__()
        self.layer_id = layer_id
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.fused_dims = (
            self.num_heads * self.head_dim,
            self.num_kv_heads * self.head_dim,
            self.num_kv_heads * self.head_dim,
        )
        self.attn_norm = FoDiRMSNorm(config.hidden_size, config.layer_norm_eps)
        self.ff_norm = FoDiRMSNorm(config.hidden_size, config.layer_norm_eps)
        self.q_norm = FoDiRMSNorm(self.head_dim, config.layer_norm_eps)
        self.k_norm = FoDiRMSNorm(self.head_dim, config.layer_norm_eps)
        self.att_proj = nn.Linear(config.hidden_size, sum(self.fused_dims), bias=False)
        self.attn_out = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)
        self.ff_proj = nn.Linear(config.hidden_size, 2 * config.intermediate_size, bias=False)
        self.ff_out = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        attention_bias: torch.Tensor,
        pos_sin: torch.Tensor,
        pos_cos: torch.Tensor,
        kv_cache: Optional[FoDiKVCache] = None,
    ) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        q, k, v = self.att_proj(self.attn_norm(x)).split(self.fused_dims, dim=-1)
        dtype = k.dtype
        q = self.q_norm(q.view(batch_size, seq_len, self.num_heads, self.head_dim)).to(dtype=dtype)
        k = self.k_norm(k.view(batch_size, seq_len, self.num_kv_heads, self.head_dim)).to(dtype=dtype)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rotary(q, pos_sin, pos_cos)
        k = apply_rotary(k, pos_sin, pos_cos)
        if kv_cache is not None:
            k, v = kv_cache.update(self.layer_id, k, v)
        att = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attention_bias, enable_gqa=self.num_heads != self.num_kv_heads)
        att = att.transpose(1, 2).contiguous().view(batch_size, seq_len, -1)
        x = x + self.attn_out(att)

        h, gate = self.ff_proj(self.ff_norm(x)).chunk(2, dim=-1)
        return x + self.ff_out(F.silu(gate) * h)


class FoDiTextModel(nn.Module):
    def __init__(self, config: FoDiConfig):
        super().__init__()
        self.wte = FoDiEmbedding(config.vocab_size, config.additional_vocab_size, config.hidden_size)
        self.blocks = nn.ModuleList([FoDiBlock(config, i) for i in range(config.num_hidden_layers)])
        self.ln_f = FoDiRMSNorm(config.hidden_size, config.layer_norm_eps)


class FoDiVisionAttention(nn.Module):
    """Attention of the ViT layers and, with other inputs for keys and values, of the pooling"""

    def __init__(self, config: FoDiConfig, input_dim: Optional[int] = None):
        super().__init__()
        self.num_heads = config.vit_num_attention_heads
        self.head_dim = config.vit_head_dim
        input_dim = input_dim or config.vit_hidden_size
        inner_dim = self.num_heads * self.head_dim
        self.wq = nn.Linear(input_dim, inner_dim)
        self.wk = nn.Linear(input_dim, inner_dim)
        self.wv = nn.Linear(input_dim, inner_dim)
        self.wo = nn.Linear(inner_dim, config.vit_hidden_size)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.reshape(x.shape[:2] + (self.num_heads, self.head_dim))

    def forward(
        self,
        inputs_q: torch.Tensor,
        inputs_kv: Optional[torch.Tensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        pooling = inputs_kv is not None
        if not pooling:
            inputs_kv = inputs_q
        xq = self._split_heads(self.wq(inputs_q))
        xk = self._split_heads(self.wk(inputs_kv))
        xv = self._split_heads(self.wv(inputs_kv))
        og_dtype = xq.dtype
        # The vision attention runs in float32
        xq, xk, xv = (t.to(torch.float32).transpose(1, 2).contiguous() for t in (xq, xk, xv))
        if pooling:
            # The training code enables every kernel around this call, also where the caller
            # has turned one off for the rest of the model
            with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION,
                              SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                out = F.scaled_dot_product_attention(xq, xk, xv, attn_mask=attn_mask)
        else:
            out = F.scaled_dot_product_attention(xq, xk, xv, attn_mask=attn_mask)
        out = out.transpose(1, 2).to(og_dtype)
        return self.wo(out.reshape(out.shape[:2] + (self.num_heads * self.head_dim,)))


class FoDiVisionMLP(nn.Module):
    def __init__(self, config: FoDiConfig):
        super().__init__()
        self.w1 = nn.Linear(config.vit_hidden_size, config.vit_intermediate_size)
        self.w2 = nn.Linear(config.vit_intermediate_size, config.vit_hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.gelu(self.w1(x), approximate="tanh"))


class FoDiVisionBlock(nn.Module):
    def __init__(self, config: FoDiConfig):
        super().__init__()
        self.attention = FoDiVisionAttention(config)
        self.feed_forward = FoDiVisionMLP(config)
        self.attention_norm = nn.LayerNorm(config.vit_hidden_size, eps=config.vit_layer_norm_eps)
        self.ffn_norm = nn.LayerNorm(config.vit_hidden_size, eps=config.vit_layer_norm_eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attention(self.attention_norm(x))
        return x + self.feed_forward(self.ffn_norm(x))


class FoDiVisionBlocks(nn.Module):
    def __init__(self, config: FoDiConfig):
        super().__init__()
        self.resblocks = nn.ModuleList([FoDiVisionBlock(config) for _ in range(config.vit_num_hidden_layers)])

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """The output of every layer"""
        hidden_states = []
        for block in self.resblocks:
            x = block(x)
            hidden_states.append(x)
        return hidden_states


class FoDiVisionTransformer(nn.Module):
    def __init__(self, config: FoDiConfig):
        super().__init__()
        num_patches = (config.image_size // config.image_patch_size) ** 2
        self.positional_embedding = nn.Parameter(torch.zeros(num_patches, config.vit_hidden_size))
        self.patch_embedding = nn.Linear(config.image_patch_size * config.image_patch_size * 3, config.vit_hidden_size)
        self.transformer = FoDiVisionBlocks(config)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """`(num_crops, num_patches, pixels_per_patch)` -> the patch features of every layer"""
        x = self.patch_embedding(x)
        x = x + self.positional_embedding[None, :, :].to(x.dtype)
        return self.transformer(x)


class FoDiImageProjector(nn.Module):
    def __init__(self, config: FoDiConfig):
        super().__init__()
        self.w1 = nn.Linear(config.vit_hidden_size, config.intermediate_size, bias=False)
        self.w2 = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.w3 = nn.Linear(config.vit_hidden_size, config.intermediate_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class FoDiVisionBackbone(nn.Module):
    """ViT over the crops, attention pooling of the patches of every image token, projection"""

    def __init__(self, config: FoDiConfig):
        super().__init__()
        self.vit_layers = config.vit_layers
        self.image_vit = FoDiVisionTransformer(config)
        self.image_pooling_2d = FoDiVisionAttention(
            config, input_dim=config.vit_hidden_size * len(config.vit_layers))
        self.image_projector = FoDiImageProjector(config)

    def forward(self, images: torch.Tensor, token_pooling: torch.Tensor) -> torch.Tensor:
        """
        :param images: `(B, num_crops, num_patches, pixels_per_patch)` uint8 crops of every
            prompt, padded with crops no token refers to
        :param token_pooling: `(B, num_image_tokens, pool_size)` for every image token the
            patches (indices into the crops of its prompt) that are pooled into it, -1 where
            there is none; rows of -1 pad the prompts with fewer image tokens
        :return: `(total image tokens, hidden_size)` features, prompt by prompt
        """
        batch_size, num_crops, num_patches, pixels = images.shape
        images = images.view(batch_size * num_crops, num_patches, pixels)
        if images.dtype == torch.uint8:
            images = images.float() / 255.0
        images = images * 2 - 1
        hidden_states = self.image_vit(images)
        features = torch.cat([hidden_states[layer] for layer in self.vit_layers], dim=-1)
        dim = features.shape[-1]
        features = features.view(batch_size, num_crops * num_patches, dim)

        valid = token_pooling >= 0
        batch_idx = torch.arange(batch_size, dtype=torch.long, device=token_pooling.device)
        batch_idx = torch.tile(batch_idx.view(batch_size, 1, 1), [1, token_pooling.shape[1], token_pooling.shape[2]])
        to_pool = features[batch_idx, torch.clip(token_pooling, 0)]
        to_pool = to_pool * valid.float()[:, :, :, None]
        to_pool = to_pool.reshape([-1, token_pooling.shape[-1], dim])
        # The query of the pooling is the mean of the patches of the token
        denom = valid.view(-1, to_pool.shape[-2]).float().sum(-1)
        denom = torch.where(denom == 0, 1, denom)
        query = to_pool.sum(-2, keepdim=True) / denom[:, None, None]
        pooled = self.image_pooling_2d(query, to_pool, attn_mask=valid.reshape([-1, 1, 1, valid.shape[-1]]))
        pooled = self.image_projector(pooled.reshape([batch_size, -1, pooled.shape[-1]]))
        return pooled.view(-1, pooled.shape[-1])[valid.any(-1).flatten()]


def unmask_top_k(block_ids: torch.Tensor, probs: torch.Tensor, k: int, mask_token_id: int) -> torch.Tensor:
    """Fill the `k` masked positions of every row whose best token is the most probable"""
    batch_size, block_size = block_ids.shape
    is_masked = block_ids == mask_token_id
    best_probs, best_tokens = probs.max(dim=-1)
    best_probs = best_probs.masked_fill(~is_masked, float("-inf"))
    top_probs, top_pos = best_probs.topk(min(k, block_size), dim=-1)
    batch_idx = torch.arange(batch_size, device=block_ids.device)[:, None]
    # A row with fewer than k masked positions keeps its tokens at the extra ones
    fill = torch.where(top_probs != float("-inf"), best_tokens[batch_idx, top_pos], block_ids[batch_idx, top_pos])
    return block_ids.clone().scatter_(1, top_pos, fill)


@dataclass
class PromptLayout:
    """A batch of prompts, right-aligned, each followed by the MASK slots that complete its
    last block of text. `(B, S)` tensors"""
    input_ids: torch.Tensor
    position_ids: torch.Tensor
    """-1 at the padding"""
    is_bos: torch.Tensor
    is_image: torch.Tensor
    """Image tokens and the "Image N" labels between them"""
    is_text: torch.Tensor
    """The text of the prompt and the MASK slots"""
    first_block_offsets: torch.Tensor
    """`(B,)` prompt tokens at the start of the first decoded block"""


class FoDiForConditionalGeneration(PreTrainedModel):
    config_class = FoDiConfig
    config: FoDiConfig
    main_input_name = "input_ids"
    _no_split_modules = ["FoDiBlock", "FoDiVisionBlock"]

    def __init__(self, config: FoDiConfig):
        super().__init__(config)
        self.transformer = FoDiTextModel(config)
        self.vision_backbone = FoDiVisionBackbone(config)
        if not config.weight_tying:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def _init_weights(self, module: nn.Module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, FoDiEmbedding):
            module.embedding.data.normal_(mean=0.0, std=std)
            module.new_embedding.data.normal_(mean=0.0, std=std)
        elif isinstance(module, FoDiVisionTransformer):
            module.positional_embedding.data.normal_(mean=0.0, std=std)

    def _autocast(self):
        """Half-precision weights run under autocast, as in training and in the evaluation of
        the paper: some operations compute in float32 and rely on it for the way back"""
        dtype = self.dtype
        return torch.autocast(self.device.type, dtype=dtype, enabled=dtype in (torch.bfloat16, torch.float16))

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_bias: torch.Tensor,
        position_ids: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
        image_token_pooling: Optional[torch.Tensor] = None,
        kv_cache: Optional[FoDiKVCache] = None,
        num_last_logits: Optional[int] = None,
    ) -> MaskedLMOutput:
        """One forward pass under an explicit attention rule; `generate` builds the inputs

        :param input_ids: `(B, T)`
        :param attention_bias: `(B, 1, T, K)` added to the attention scores, 0 where a query
            may attend a key and the lowest value of the dtype where it may not; `K` covers the
            tokens in `kv_cache`, then these `T`
        :param position_ids: `(B, T)`
        :param pixel_values: the crops of every prompt, see `FoDiVisionBackbone.forward`
        :param image_token_pooling: the pooled patches of every image token, same place
        :param kv_cache: keys and values of earlier passes, to which this pass adds its own
        :param num_last_logits: compute the logits of the last positions only
        """
        with self._autocast():
            x = self.transformer.wte(input_ids)
            if pixel_values is not None:
                image_features = self.vision_backbone(pixel_values, image_token_pooling)
                is_patch = input_ids.view(-1) == self.config.image_patch_token_id
                x.view(-1, x.shape[-1])[is_patch] += image_features

            pos_sin, pos_cos = rotary_tables(position_ids, self.config.head_dim, self.config.rope_theta)
            for block in self.transformer.blocks:
                x = block(x, attention_bias, pos_sin, pos_cos, kv_cache)
            if num_last_logits is not None:
                x = x[:, -num_last_logits:, :]
            x = self.transformer.ln_f(x)
            if self.config.weight_tying:
                logits = F.linear(x, self.transformer.wte.embedding, None)
            else:
                logits = self.lm_head(x)
        return MaskedLMOutput(logits=logits)

    def prompt_layout(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> PromptLayout:
        """Lay the prompts out for decoding

        The positions count the tokens of a prompt. In a prompt without an image the text
        starts again at 0 after BOS, which is how the model was trained on text.
        """
        config = self.config
        block_size = config.block_size
        device = input_ids.device
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        rows = [ids[mask.bool()] for ids, mask in zip(input_ids, attention_mask)]

        image_ends = []
        for row in rows:
            if len(row) == 0 or row[0] != config.bos_token_id:
                raise ValueError("Every prompt has to start with the BOS token, as the processor writes it")
            ends = (row == config.image_end_token_id).nonzero()
            image_ends.append(int(ends[-1]) + 1 if len(ends) else 1)
        lengths = torch.tensor([len(row) for row in rows], device=device)
        image_ends = torch.tensor(image_ends, device=device)
        first_block_offsets = (lengths - image_ends) % block_size
        totals = lengths + block_size - first_block_offsets

        shape = (len(rows), int(totals.max()))
        layout = PromptLayout(
            input_ids=torch.zeros(shape, dtype=input_ids.dtype, device=device),
            position_ids=torch.full(shape, -1, dtype=torch.long, device=device),
            is_bos=torch.zeros(shape, dtype=torch.bool, device=device),
            is_image=torch.zeros(shape, dtype=torch.bool, device=device),
            is_text=torch.zeros(shape, dtype=torch.bool, device=device),
            first_block_offsets=first_block_offsets,
        )
        for i, row in enumerate(rows):
            total, image_end = int(totals[i]), int(image_ends[i])
            start = shape[1] - total
            layout.input_ids[i, start:start + len(row)] = row
            layout.input_ids[i, start + len(row):] = config.mask_token_id
            layout.is_bos[i, start] = True
            layout.is_image[i, start + 1:start + image_end] = True
            layout.is_text[i, start + image_end:] = True
            if image_end > 1:
                layout.position_ids[i, start:] = torch.arange(total, device=device)
            else:
                layout.position_ids[i, start] = 0
                layout.position_ids[i, start + 1:] = torch.arange(total - 1, device=device)
        return layout

    def prompt_attention_mask(self, layout: PromptLayout) -> torch.Tensor:
        """`(B, S, S)`: whether the query (row) may attend the key (column), see the module docstring"""
        block = (layout.is_text.cumsum(dim=1) - 1) // self.config.block_size
        text_sees_text = (
            layout.is_text[:, :, None] & layout.is_text[:, None, :]
            & (block[:, None, :] <= block[:, :, None])
        )
        sees_image = ~layout.is_bos[:, :, None] & layout.is_image[:, None, :]
        return text_sees_text | sees_image | layout.is_bos[:, None, :]

    @torch.inference_mode()
    def decode_response(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_token_pooling: Optional[torch.Tensor] = None,
        max_new_tokens: int = 256,
        tokens_per_step: int = 1,
    ) -> list[torch.Tensor]:
        """The tokens decoded after every prompt, as whole blocks

        Decoding stops when every prompt has an EOS or after `max_new_tokens // block_size + 1`
        blocks. What follows the EOS of a prompt that ended before the others is not part of
        its answer.
        """
        config = self.config
        block_size = config.block_size
        mask_token_id = config.mask_token_id
        if tokens_per_step < 1:
            raise ValueError(f"tokens_per_step must be at least 1, got {tokens_per_step}")
        layout = self.prompt_layout(input_ids, attention_mask)
        batch_size, seq_len = layout.input_ids.shape
        device = layout.input_ids.device
        dtype = self.dtype
        lowest = torch.finfo(dtype).min
        blocks_left = max_new_tokens // block_size + 1

        prefill_bias = torch.zeros((batch_size, 1, seq_len, seq_len), dtype=dtype, device=device)
        prefill_bias.masked_fill_(~self.prompt_attention_mask(layout)[:, None], lowest)

        # The last block never starts another one, so the cache grows by at most
        # `blocks_left - 1` blocks
        capacity = seq_len + (blocks_left - 1) * block_size
        kv_cache = FoDiKVCache(config.num_hidden_layers, capacity)
        # A pass decodes the masked block. The pass that starts a block also reruns the
        # finished block in front of it, now as context that stays in the cache. Both halves
        # have their ids, positions and bias rows over every cache slot here
        block_ids = torch.full((batch_size, 2 * block_size), mask_token_id, dtype=layout.input_ids.dtype, device=device)
        block_positions = torch.zeros((batch_size, 2 * block_size), dtype=torch.long, device=device)
        block_bias = torch.full((batch_size, 1, 2 * block_size, capacity), lowest, dtype=dtype, device=device)
        masked_block = block_ids[:, block_size:]

        finished_blocks = []
        has_eos = torch.zeros(batch_size, dtype=torch.bool, device=device)
        prefilled = False
        new_block = False
        with self._autocast():
            while True:
                if not prefilled:
                    logits = self(
                        layout.input_ids, prefill_bias, layout.position_ids, pixel_values,
                        image_token_pooling, kv_cache=kv_cache, num_last_logits=block_size).logits
                    masked_block.copy_(layout.input_ids[:, -block_size:])
                    block_positions[:, block_size:] = layout.position_ids[:, -block_size:]
                    block_bias[:, :, block_size:, :seq_len] = prefill_bias[:, :, -block_size:]
                    del prefill_bias
                    kv_cache.commit(seq_len - block_size)  # the prompt stays, its last block is decoded
                    prefilled = True
                else:
                    num_tokens = 2 * block_size if new_block else block_size
                    rows = slice(2 * block_size - num_tokens, 2 * block_size)
                    end = kv_cache.length + num_tokens
                    logits = self(
                        block_ids[:, rows], block_bias[:, :, rows, :end], block_positions[:, rows],
                        kv_cache=kv_cache, num_last_logits=block_size).logits
                    if new_block:
                        kv_cache.commit(block_size)  # the finished block stays
                        new_block = False
                # A position whose best token is MASK would stay masked forever
                logits[..., mask_token_id] = torch.finfo(logits.dtype).min
                masked_block.copy_(unmask_top_k(masked_block, F.softmax(logits, dim=-1), tokens_per_step, mask_token_id))
                if (masked_block == mask_token_id).any():
                    continue

                finished = masked_block.clone()
                finished_blocks.append(finished)
                blocks_left -= 1
                is_eos = finished == config.eos_token_id
                if len(finished_blocks) == 1:
                    # The first block starts with the end of the prompt
                    in_block = torch.arange(block_size, device=device)
                    is_eos &= in_block[None, :] >= layout.first_block_offsets[:, None]
                has_eos |= is_eos.any(dim=-1)
                if blocks_left == 0 or bool(has_eos.all()):
                    break

                # The new block sees what the finished block saw and the finished block
                block_ids[:, :block_size] = finished
                masked_block.fill_(mask_token_id)
                block_positions[:, :block_size] = block_positions[:, block_size:].clone()
                block_positions[:, block_size:] += block_size
                block_bias[:, :, :block_size, :seq_len] = block_bias[:, :, block_size:, :seq_len].clone()
                block_bias[:, :, block_size:, seq_len:seq_len + block_size] = 0
                seq_len += block_size
                new_block = True

        tokens = torch.cat(finished_blocks, dim=1)
        return [row[offset:] for row, offset in zip(tokens, layout.first_block_offsets.tolist())]

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        pixel_values: Optional[torch.Tensor] = None,
        image_token_pooling: Optional[torch.Tensor] = None,
        max_new_tokens: int = 256,
        tokens_per_step: int = 1,
    ) -> torch.Tensor:
        """Decode an answer to every prompt

        :param input_ids: `(B, T)` prompts as the processor writes them
        :param attention_mask: `(B, T)`, 0 at the padding of `input_ids`
        :param max_new_tokens: the answer is decoded in whole blocks, up to
            `max_new_tokens // block_size + 1` of them
        :param tokens_per_step: positions of a block that a forward pass fills. 1 gives the
            best answers; a block of `block_size` tokens takes `block_size / tokens_per_step`
            passes
        :return: `(B, T + new tokens)`: `input_ids`, then the answers, each up to its EOS and
            padded with the pad token
        """
        responses = self.decode_response(
            input_ids, attention_mask, pixel_values, image_token_pooling, max_new_tokens, tokens_per_step)
        new_tokens = torch.full(
            (len(responses), max(len(r) for r in responses)), self.config.pad_token_id,
            dtype=input_ids.dtype, device=input_ids.device)
        for i, response in enumerate(responses):
            eos = (response == self.config.eos_token_id).nonzero()
            length = int(eos[0]) + 1 if len(eos) else len(response)
            new_tokens[i, :length] = response[:length]
        return torch.cat([input_ids, new_tokens], dim=1)


FoDiForConditionalGeneration.register_for_auto_class("AutoModelForImageTextToText")

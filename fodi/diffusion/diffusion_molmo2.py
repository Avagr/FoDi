import logging
import math
from typing import (
    Optional,
    Sequence,
    Tuple,
    List,
)

import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask

from fodi.config import DiffusionConfig
from fodi.diffusion.cuda_graphs import CudaGraphs
from fodi.diffusion.remaskers import Remasker
from fodi.diffusion.utils import MultimodalBlockAttentionBias
from fodi.models.model import (
    BlockDiffusionModel, OLMoOutput, OLMoGenerateOutput,
)
from fodi.models.molmo2.molmo2 import Molmo2, Molmo2Config
from fodi.nn.llm import StaticKVCache
from fodi.preprocessing.text_preprocessor import SEC_BOS, SEC_MULTIMODAL, SEC_NOISE_RESPONSE

log = logging.getLogger(__name__)

# Under CUDA graphs a decode pass attends over a window of cache slots rounded up to a
# multiple of this, so that one captured graph serves every block whose keys fit the
# window; the slots beyond the written ones are hidden by the bias
KEY_WINDOW_STEP = 256


# noinspection method-overriding
class DiffusionMolmo2(Molmo2, BlockDiffusionModel):

    def __init__(self, config: Molmo2Config, diffusion_config: DiffusionConfig, device=None):
        super().__init__(config, device=device)
        self.diffusion_config = diffusion_config

    def forward(
            self,
            input_ids: torch.LongTensor,
            attention_mask: Optional[torch.Tensor] = None,
            attention_bias: Optional[torch.Tensor] = None,
            block_mask: Optional[BlockMask] = None,
            response_mask: Optional[torch.Tensor] = None,
            input_embeddings: Optional[torch.FloatTensor] = None,
            subsegment_ids: Optional[torch.Tensor] = None,
            section_types: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.Tensor] = None,
            labels: Optional[torch.LongTensor] = None,
            loss_masks: Optional[torch.Tensor] = None,
            # Image data
            images: Optional[torch.Tensor] = None,
            image_masks: Optional[torch.Tensor] = None,
            token_pooling: Optional[torch.Tensor] = None,

            response_logits_only=False,
            past_key_values: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None,
            kv_cache: Optional[StaticKVCache] = None,
            use_cache: bool = False,
            num_last_logits: Optional[int] = None,
            **kwargs,
    ) -> OLMoOutput:
        """
        :param input_ids: A tensor of shape `(batch_size, seq_len)`.
        :param input_embeddings: A tensor of shape `(batch_size, seq_len, d_model)` with input
            embeddings. When provided, it is treated as the output of the input embedding layer.
        :param attention_mask: A tensor of shape `(batch_size, seq_len)` that indicates
            which input IDs are masked. A `1` value in the mask means that
            the corresponding input ID should *not* be ignored. A `0` means
            that the corresponding input ID is masked.

            This has the same meaning as the `attention_mask` in HuggingFace's `transformers`
            library.
        :param attention_bias: A tensor of shape `(batch_size, 1, seq_len, seq_len)`,
            `(1, 1, seq_len, seq_len)`, or `(seq_len, seq_len)`. This is used
            to introduce causal or other biases.

            If the tensor is a bool or byte tensor, a `True` or `1` at `attention_bias[:, :, i, j]`
            indicates that the i-th element in the sequence is allowed to attend to the j-th
            element in the sequence.

            If the tensor is a float tensor, it will just be added to the attention
            scores before the softmax.

            The default is causal, which corresponds to a lower-diagonal byte matrix of ones.
        :param block_mask: The attention rule as a flex-attention `BlockMask`
            (`FlexBlockAttentionMask`) in place of `attention_bias`; training only: no KV
            cache.
        :param response_mask: A tensor of shape `(batch_size, seq_len)` that indicates
            the response mask. A `1` value in the mask means that the corresponding token
            is a response token. A `0` means that the corresponding token is not
            a response token.
        :param past_key_values: Pre-computed keys and values for each attention block.
            Can be used to speed up sequential decoding. The `input_ids` which have
            their past given to this model should not be passed as `input_ids` as they have already been computed.
        :param kv_cache: Keys and values of the earlier passes of block-diffusion decoding in
            preallocated buffers (`StaticKVCache`); this pass writes its own after them in
            place and attends over both. Alternative to `past_key_values`.
        :param use_cache: If `True`, return key and value tensors for each block.
        :param num_last_logits: If set, only compute the logits for the last `num_last_logits` tokens
            of each sequence. Used during block-diffusion generation, where only the final block can
            contain masked positions.
        """
        if past_key_values:
            assert len(past_key_values) == self.config.llm.n_layers

        has_image = images is not None

        if input_ids is not None:
            input_ids = input_ids * (input_ids != -1).to(input_ids.dtype)

        assert not (
                has_image and input_embeddings is not None
        ), "Cannot provide both images and input embeddings."
        assert not (
                has_image and past_key_values is not None
        ), "Cached key and values should not be used with images."
        assert not (
                has_image and kv_cache is not None and kv_cache.length > 0
        ), "Images are only part of the pass that fills an empty cache."
        assert kv_cache is None or (past_key_values is None and not use_cache), \
            "kv_cache replaces past_key_values and use_cache"

        assert attention_mask is None, "Attention mask information must be encoded into attention bias"
        assert (attention_bias is None) != (block_mask is None), (
            "Diffusion models need the block-diffusion attention rule, as the dense "
            "attention_bias or as a flex block_mask (not both)")
        if block_mask is not None:
            assert past_key_values is None and kv_cache is None and not use_cache, \
                "block_mask does not support a KV cache"
        assert position_ids is not None, "Position ids must be provided for diffusion models"

        if input_embeddings is not None:
            x = input_embeddings
        else:
            x = self.transformer.wte(input_ids)

        if images is not None:
            vision_backbone_output = self.vision_backbone(
                images,
                image_masks,
                token_pooling,
            )
            image_features = vision_backbone_output
            is_high_res_patch = input_ids.view(-1) == self._image_high_res_id
            x.view(-1, x.shape[-1])[is_high_res_patch] += image_features

        all_block_kwargs = {} if block_mask is None else {"block_mask": block_mask}

        # Add input + positional embeddings and apply dropout.
        # shape: (batch_size, seq_len, d_model)
        x = self.transformer.emb_drop(x)  # type: ignore

        # normalized
        if self.config.llm.normalize_input_embeds:
            x = x * (self.config.llm.d_model ** 0.5)

        attn_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = (
            [] if use_cache else None
        )
        for block_idx, block in enumerate(self.transformer.blocks):
            if kv_cache is not None:
                layer_past = kv_cache  # every block writes and reads its own layer
            else:
                layer_past = None if past_key_values is None else past_key_values[block_idx]
            x, cache = block(
                x,
                attention_bias=attention_bias,
                position_ids=position_ids,
                drop_mask=response_mask,
                layer_past=layer_past,
                use_cache=use_cache,
                **all_block_kwargs,
            )
            if attn_key_values is not None:
                assert cache is not None
                attn_key_values.append(cache)

        if num_last_logits is not None:
            assert not response_logits_only
            # shape: (batch_size, num_last_logits, d_model)
            x = x[:, -num_last_logits:, :]

        # Apply final layer norm.
        # shape: (batch_size, seq_len or num_last_logits, d_model)
        x = self.transformer.ln_f(x)  # type: ignore

        if response_logits_only:
            x = x.view(-1, x.shape[-1])[response_mask.view(-1)]
            if self.config.llm.weight_tying:
                logits = self.transformer.wte(x, logits=True)
            else:
                logits = self.transformer.ff_out(x)  # type: ignore
            if self.config.llm.scale_logits:
                logits.mul_(1 / math.sqrt(self.config.llm.d_model))
        else:
            if self.config.llm.weight_tying:
                logits = self.transformer.wte(x, logits=True)
            else:
                logits = self.transformer.ff_out(x)  # type: ignore
            if self.config.llm.scale_logits:
                logits.mul_(1 / math.sqrt(self.config.llm.d_model))

        return OLMoOutput(
            logits=logits,
            attn_key_values=attn_key_values,
            hidden_states=None,
            labels=labels,
            loss_masks=loss_masks,
            response_mask=response_mask,
        )

    @torch.inference_mode()
    def generate(
            self,
            batch,
            max_steps,
            sampler: Remasker,
            min_steps: Optional[int] = None,
            final_sequence_scorer=None,
            constraints=None,
            is_distributed: bool = False,
            attention_bias_fn=None,
            cuda_graphs: bool = True,
    ) -> OLMoGenerateOutput:
        """Block-diffusion decoding of `batch`. `cuda_graphs`: on a CUDA device, capture the
        decode passes (not the prefill) as CUDA graphs and replay them, same outputs."""
        if 'attention_mask' in batch:
            del batch['attention_mask']
        image_args = dict(
            images=batch.get("images"),
            image_masks=batch.get("image_masks"),
            low_res_token_pooling=batch.get("low_res_token_pooling"),
            token_pooling=batch.get("token_pooling"),
            num_images=batch.get("num_images"),
            multimodal_type=batch.get("multimodal_type"),
            num_image_starts=batch.get("num_image_starts"),
        )

        if attention_bias_fn is None:
            attention_bias_fn = MultimodalBlockAttentionBias(self.diffusion_config)

        block_size = self.diffusion_config.block_size
        blocks_left = max_steps // block_size + 1

        # Convert into left-padded block-aligned sequences
        batch_size, seq_len = batch['input_ids'].shape
        device = batch['input_ids'].device
        padding_mask = batch["input_ids"] != -1
        unpadded_lengths = padding_mask.sum(dim=-1)
        text_start = (batch['section_types'] == SEC_MULTIMODAL).sum(dim=-1) + 1  # +1 for the BoS
        initial_block_padding = block_size - (unpadded_lengths - text_start) % block_size

        starting_sequence_lengths = initial_block_padding + unpadded_lengths
        padded_shape = (batch_size, starting_sequence_lengths.max())

        input_ids = torch.full(padded_shape, self.diffusion_config.mask_token_id,
                               dtype=batch['input_ids'].dtype, device=device)
        section_types = torch.ones(padded_shape, dtype=batch['section_types'].dtype, device=device)
        subsegment_ids = torch.zeros(padded_shape, dtype=batch['subsegment_ids'].dtype, device=device)
        position_ids = torch.zeros(padded_shape, dtype=batch['position_ids'].dtype, device=device)

        for i, init_pad, unpad_len, pos_start in zip(range(batch_size),
                                                     initial_block_padding,
                                                     unpadded_lengths,
                                                     batch['position_ids'].max(dim=-1)[0] + 1):
            boundary_point = -(unpad_len + init_pad)
            input_ids[i, boundary_point:-init_pad] = batch['input_ids'][i, :unpad_len]
            input_ids[i, :boundary_point] = -1
            section_types[i, boundary_point:-init_pad] = batch['section_types'][i, :unpad_len]
            section_types[i, :boundary_point] = -1
            subsegment_ids[i, boundary_point:-init_pad] = batch['subsegment_ids'][i, :unpad_len]
            subsegment_ids[i, :boundary_point] = -1
            position_ids[i, boundary_point:-init_pad] = batch['position_ids'][i, :unpad_len]
            position_ids[i, -init_pad:] = torch.arange(pos_start, pos_start + init_pad, device=device)
            position_ids[i, :boundary_point] = -1
        # The first decoded block, the last `block_size` text positions (prompt tail + MASK
        # slots), is a noised copy of a block that has no clean version: it sees every
        # earlier block and itself, like the PROMPT type would
        is_text = (section_types != SEC_MULTIMODAL) & (section_types != SEC_BOS) & (section_types != -1)
        text_from_end = is_text.flip(1).cumsum(1).flip(1)
        section_types[is_text & (text_from_end <= block_size)] = SEC_NOISE_RESPONSE

        forward_passes = 0
        generated_tokens = []
        bias_dtype = self.embedding_dtype()
        mask_token_id = self.diffusion_config.mask_token_id
        curr_seq_len = input_ids.shape[1]
        # The first generated block starts with the tail of the prompt
        first_block_offsets = (unpadded_lengths - text_start) % block_size
        has_eos = torch.zeros(batch_size, dtype=torch.bool, device=device)
        # Per pass, the tokens each row unmasked, -1 for a row the pass did not decode
        unmasked = []
        # Per finished block, the pass that unmasked each of its positions; -1 for the prompt
        # tail of the first block, which is never masked
        unmask_pass = []
        block_unmask_pass = torch.full((batch_size, block_size), -1, dtype=torch.long, device=device)
        # Every pass writes the keys and values of its block in place after the committed
        # prefix (the prompt, then every finished block); a finished block is committed when
        # it is rerun as clean context, the masked block's slots are rewritten by every pass.
        # The last block never starts another one, so at most `blocks_left - 1` block-start
        # passes extend the prefill by a block each
        capacity = curr_seq_len + (blocks_left - 1) * block_size
        kv_cache = StaticKVCache(self.config.llm.n_layers, capacity, device)
        # The decode passes read static buffers, so that a CUDA graph of a pass can be
        # replayed: the finished block (rerun as clean context when a block starts) and the
        # masked block, their position ids, and the bias rows of both over every cache slot,
        # `finfo.min` beyond the slots written so far
        block_ids = torch.full((batch_size, 2 * block_size), mask_token_id,
                               dtype=input_ids.dtype, device=device)
        block_positions = torch.zeros((batch_size, 2 * block_size), dtype=position_ids.dtype, device=device)
        block_bias = torch.full((batch_size, 1, 2 * block_size, capacity), torch.finfo(bias_dtype).min,
                                dtype=bias_dtype, device=device)
        masked_block = block_ids[:, block_size:]
        # Not under FSDP (`is_distributed`): a capture would record its unshard hooks
        graphs = CudaGraphs() if cuda_graphs and device.type == "cuda" and not is_distributed else None
        # Under graphs, one logits buffer per logits count, shared by the graphs that write
        # it, so that a graph does not keep an output of its own
        logits_buffers: dict[int, torch.Tensor] = {}
        new_block = False

        with torch.compiler.set_stance("force_eager"):
            while True:
                # Masked positions only ever occur in the last block, so logits are computed
                # for it alone; on the prefill the full-sequence logits would be a
                # (batch, prompt + vision, vocab) tensor
                num_last_logits = block_size
                if forward_passes == 0:
                    # The prefill: the prompt with its images and the first masked block
                    prefill_bias = attention_bias_fn(
                        section_types, subsegment_ids, position_ids, dtype=bias_dtype)
                    kv_cache.prepare(curr_seq_len)
                    logits = self(
                        input_ids=input_ids, attention_bias=prefill_bias, position_ids=position_ids,
                        kv_cache=kv_cache, num_last_logits=num_last_logits, **image_args).logits
                    masked_block.copy_(input_ids[:, -block_size:])
                    block_positions[:, block_size:] = position_ids[:, -block_size:]
                    block_bias[:, :, block_size:, :curr_seq_len] = prefill_bias[:, :, -block_size:]
                    del prefill_bias
                    kv_cache.commit(curr_seq_len - block_size)  # the prompt stays
                else:
                    # A block pass: the masked block. A block start: the finished block, rerun
                    # as clean context, then the new masked block. Under CUDA graphs the pass
                    # attends over a window rounded up to `KEY_WINDOW_STEP`, so that one graph
                    # serves every block whose keys fit it
                    num_tokens = 2 * block_size if new_block else block_size
                    end = kv_cache.length + num_tokens
                    window = end if graphs is None else min(
                        capacity, -(-end // KEY_WINDOW_STEP) * KEY_WINDOW_STEP)
                    kv_cache.prepare(num_tokens, window)
                    rows = slice(0 if new_block else block_size, 2 * block_size)
                    inputs = dict(input_ids=block_ids[:, rows], position_ids=block_positions[:, rows],
                                  attention_bias=block_bias[:, :, rows, :window])

                    def decode_pass():
                        logits = self(kv_cache=kv_cache, num_last_logits=num_last_logits, **inputs).logits
                        if graphs is None:
                            return logits
                        buffer = logits_buffers.get(num_last_logits)
                        if buffer is None:  # the eager first run of a shape, before its capture
                            buffer = logits_buffers[num_last_logits] = torch.empty_like(logits)
                        return buffer.copy_(logits)

                    if graphs is None:
                        logits = decode_pass()
                    else:
                        logits = graphs.run((num_tokens, window), decode_pass)
                    if new_block:
                        kv_cache.commit(block_size)  # the finished block stays
                        new_block = False
                # Never emit the MASK token: a masked position whose argmax is MASK would stay
                # masked and its block would never finish
                logits[..., mask_token_id] = torch.finfo(logits.dtype).min
                forward_passes += 1

                was_masked = masked_block == mask_token_id
                masked_block.copy_(sampler.sample(masked_block, F.softmax(logits, dim=-1)))
                # A row whose block is finished, or that ended in an earlier block, only waits
                # for the rest of the batch
                decoded = was_masked.any(dim=-1) & ~has_eos
                newly_unmasked = was_masked & (masked_block != mask_token_id)
                num_unmasked = newly_unmasked.sum(dim=-1)
                unmasked.append(torch.where(decoded, num_unmasked, -1))
                block_unmask_pass.masked_fill_(newly_unmasked, forward_passes)

                if sampler.finished_block(masked_block):
                    finished = masked_block.clone()
                    generated_tokens.append(finished)
                    unmask_pass.append(block_unmask_pass.clone())
                    blocks_left -= 1

                    is_eos = finished == sampler.eos_id
                    if len(generated_tokens) == 1:
                        # Only count EoS in generated positions, not the prompt tail
                        block_pos = torch.arange(block_size, device=device)
                        is_eos &= block_pos[None, :] >= first_block_offsets[:, None]
                    has_eos |= is_eos.any(dim=-1)

                    # Break once every sample has produced an EoS somewhere
                    if blocks_left == 0 or bool(has_eos.all()):
                        break

                    # The next pass reruns the finished block as clean context and opens a
                    # new masked block after it. The new block sees everything the finished
                    # block saw plus the finished block itself, which is the finished block's
                    # rows with its own columns made visible
                    block_ids[:, :block_size] = finished
                    masked_block.fill_(mask_token_id)
                    block_positions[:, :block_size] = block_positions[:, block_size:].clone()
                    block_positions[:, block_size:] += block_size
                    finished_rows = block_bias[:, :, block_size:, :curr_seq_len].clone()
                    block_bias[:, :, :block_size, :curr_seq_len] = finished_rows
                    block_bias[:, :, block_size:, curr_seq_len:curr_seq_len + block_size] = 0
                    curr_seq_len += block_size
                    new_block = True

        generated_tokens = torch.cat(generated_tokens, dim=1)
        token_ids = []
        for sample, offset in zip(generated_tokens, first_block_offsets):
            token_ids.append(sample[offset:].detach().cpu().numpy())
        unmasked = torch.stack(unmasked, dim=1).cpu().numpy()
        unmask_pass = torch.cat(unmask_pass, dim=1).cpu().numpy()
        return OLMoGenerateOutput(
            token_ids=token_ids,  # type: ignore[arg-type]
            scores=torch.zeros(batch_size, 1, device=device),  # type: ignore[arg-type]
            unmasked_per_pass=[row[row >= 0] for row in unmasked],
            unmask_pass=[row[offset:] for row, offset in zip(unmask_pass, first_block_offsets.tolist())],
        )

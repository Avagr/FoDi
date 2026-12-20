import dataclasses
import logging
from os.path import join
from typing import Dict, Any, Tuple, Optional

import torch
from torch.nn.attention.flex_attention import BlockMask, create_block_mask

from fodi.config import DiffusionConfig
from fodi.data.data_loader import get_noise_type_table
from fodi.data.label_sources import get_label_source
from fodi.diffusion.context import NoisingContext, derive_noising_seed
from fodi.diffusion.masking_log import MaskingSampleLogger
from fodi.diffusion.noisers import PerDatasetNoiser
from fodi.diffusion.visual_noisers import check_visual_noising_sources
from fodi.torch_util import get_global_rank
from fodi.preprocessing.text_preprocessor import SEC_BOS, SEC_PROMPT, SEC_CLEAN_RESPONSE, SEC_NOISE_RESPONSE, SEC_MULTIMODAL
from fodi.train.trainer import Trainer


log = logging.getLogger("train")

def clean_counterparts(section_types: torch.Tensor, subsegment_ids: torch.Tensor,
                       position_ids: torch.Tensor):
    """For every position the index of the clean token it stands for and whether that token
    exists, two `(B, S)` tensors; a clean position stands for itself

    A noised copy directly follows the clean response it mirrors (with its EOS padding and
    the prompt tail that shares its first block) and carries the position ids of those
    tokens. The clean text of a subsegment has consecutive position ids, so the clean
    version of a noised token is as many clean text tokens in front of the last clean
    position before the token as their position ids are apart (image tokens in between
    are neither clean text nor noised). It exists when that token is clean text of the
    same subsegment with the same position id, which the block `generate` decodes, a
    noised block without a clean version, has not.
    """
    seq_len = section_types.shape[1]
    index = torch.arange(seq_len, device=section_types.device).expand_as(section_types)
    noised = section_types >= SEC_NOISE_RESPONSE
    clean_text = (section_types == SEC_PROMPT) | (section_types == SEC_CLEAN_RESPONSE)
    response_end = torch.cummax(torch.where(noised, -1, index), dim=1).values.clamp(min=0)
    # Rank of every clean text token among those of its row, and the index at every rank
    # (a slot no clean token has collects the other tokens)
    rank = torch.cumsum(clean_text.long(), dim=1) - 1
    index_of_rank = torch.zeros_like(index)
    index_of_rank.scatter_(1, torch.where(clean_text, rank, seq_len - 1), index)
    counterpart_rank = rank.gather(1, response_end) - (
        position_ids.gather(1, response_end) - position_ids)
    clean = torch.where(
        noised, index_of_rank.gather(1, counterpart_rank.clamp(0, seq_len - 1).long()), index)
    exists = (clean_text.gather(1, clean)
              & (position_ids.gather(1, clean) == position_ids)
              & (subsegment_ids.gather(1, clean) == subsegment_ids))
    return clean, exists | ~noised


@dataclasses.dataclass
class BlockLayout:
    """Per-token `(B, S)` tensors of the block-diffusion attention rule: whether query i may
    attend key j is a comparison of these at i and at j (`multimodal_dialogue_block_causal`
    for the dense mask, `block_diffusion_mask_mod` for flex attention)"""
    section_types: torch.Tensor
    subsegment_ids: torch.Tensor
    example_id: torch.Tensor
    """Packed example of the token, `subsegment_ids // subsegment_increment`"""
    block: torch.Tensor
    """Block of a text token, counted over the text of its subsegment; 0 elsewhere"""
    stands_for: torch.Tensor
    """Block of the clean token a token of a copy stands for; `block` for other tokens"""


def block_layout(
        section_types: torch.Tensor,
        subsegment_ids: torch.Tensor,
        position_ids: torch.Tensor,
        block_size: int,
        subsegment_increment=100000,
) -> BlockLayout:
    """The per-token half of the attention rule, see `multimodal_dialogue_block_causal`"""
    batch_size, seq_len = section_types.shape
    device = section_types.device
    text_mask = (section_types == SEC_PROMPT) | (section_types == SEC_CLEAN_RESPONSE) | (
        section_types >= SEC_NOISE_RESPONSE)  # (B, S)

    # A segment is the text of one subsegment and its blocks are counted over the text
    # alone. It starts where the subsegment id differs from the one of the previous text
    # token: tokens of other modalities inside a conversation do not start a new one
    positions = torch.arange(seq_len, device=device).expand(batch_size, seq_len)
    last_text = torch.cummax(torch.where(text_mask, positions, -1), dim=1).values
    previous_text = torch.nn.functional.pad(last_text[:, :-1], (1, 0), value=-1)
    previous_id = torch.where(
        previous_text >= 0, subsegment_ids.gather(1, previous_text.clamp(min=0)), -1)
    seg_change = text_mask & (subsegment_ids != previous_id)

    # Within each segment, compute position offset
    # Position within segment = cumsum(active) - cumsum(active) at segment start
    cum_active = torch.cumsum(text_mask.int(), dim=1)  # (B, S)

    # For each segment, find the cumsum value just before the segment starts
    # seg_start_cum[b, t] = cum_active at the first token of this segment - 1
    # We can compute this using seg_change to mark starts
    seg_start_cum = torch.where(seg_change, cum_active - 1, 0)
    # Forward fill within each segment
    seg_start_cum = torch.cummax(seg_start_cum * text_mask.int(), dim=1).values

    # Position within segment (0-indexed)
    pos_in_seg = (cum_active - seg_start_cum - 1) * text_mask.int()  # (B, S)
    block_idx_in_seg = pos_in_seg // block_size  # (B, S)

    # The block a token stands for: its own, or for a token of a copy with a clean version
    # the block of that version
    clean_index, has_clean = clean_counterparts(section_types, subsegment_ids, position_ids)
    stands_for = torch.where(
        has_clean, block_idx_in_seg.gather(1, clean_index), block_idx_in_seg)  # (B, S)
    return BlockLayout(
        section_types, subsegment_ids, subsegment_ids // subsegment_increment,
        block_idx_in_seg, stands_for)


@torch.compile()
def multimodal_dialogue_block_causal(
        section_types: torch.Tensor,
        subsegment_ids: torch.Tensor,
        position_ids: torch.Tensor,
        block_size: int,
        subsegment_increment=100000,
) -> torch.Tensor:
    """Boolean `(B, S, S)` attention mask of the block-diffusion layout: query i may attend key j

    The text of a subsegment is its prompts and clean responses; a response with loss is
    followed by noised copies that mirror its position ids (`tokenize_message`). Blocks are
    counted over the text of the subsegment, BOS and image tokens excluded, and a token of a
    copy stands for the clean token with its position id (`clean_counterparts`):

    - BOS sees itself, an image token sees BOS and the image tokens of its example;
    - clean text sees BOS, the image tokens of its example and the clean text of its
      subsegment in the blocks up to its own (bidirectional inside a block);
    - a token of a copy sees BOS, the image tokens, the clean text of the blocks before the
      one it stands for, and the tokens of its own copy that stand for that block.

    Nothing else sees a token of a copy: the copies of a response are invisible to the clean
    text (so to every later turn), to the copies of other responses and to each other. A
    noised block without a clean version (the block `generate` decodes) stands for itself
    and sees every earlier block and itself.
    """
    layout = block_layout(
        section_types, subsegment_ids, position_ids, block_size, subsegment_increment)
    bos_mask = section_types == SEC_BOS
    noised_response_mask = section_types >= SEC_NOISE_RESPONSE
    multimodal_mask = section_types == SEC_MULTIMODAL
    clean_text_mask = (section_types == SEC_PROMPT) | (section_types == SEC_CLEAN_RESPONSE)
    text_mask = clean_text_mask | noised_response_mask  # (B, S)

    # Handle multimodal + BoS attention: no blocks, everything in the same segment attends to them
    example_id_mask = (layout.example_id[:, None] == layout.example_id[:, :, None])
    multimodal_mask = example_id_mask & multimodal_mask[:, None]

    multimodal_mask[bos_mask] = False
    multimodal_mask.mT[bos_mask] = True

    # Expand for pairwise comparison: i = query (rows), j = key (columns)
    same_seg = (subsegment_ids.unsqueeze(2) == subsegment_ids.unsqueeze(1)) & text_mask.unsqueeze(
        2) & text_mask.unsqueeze(1)  # (B, S_q, S_k)
    subsegment_mask = subsegment_ids.unsqueeze(2) <= subsegment_ids.unsqueeze(1)  # (B, S_q, S_k)

    block_i = layout.block.unsqueeze(2)  # (B, S, 1) - query
    block_j = layout.block.unsqueeze(1)  # (B, 1, S) - key
    key_is_clean = clean_text_mask.unsqueeze(1)  # (B, 1, S)
    query_is_noised = noised_response_mask.unsqueeze(2)  # (B, S, 1)

    # Clean text sees clean text only: the blocks up to its own
    clean_sees = key_is_clean & (block_j <= block_i)
    # A copy sees the clean text of the blocks before the one it stands for, and the tokens
    # of the same copy (same section type) in its own block
    same_copy = section_types.unsqueeze(2) == section_types.unsqueeze(1)  # (B, S_q, S_k)
    noised_sees = (key_is_clean & (block_j < layout.stands_for.unsqueeze(2))) | (same_copy & (block_j == block_i))
    allowed = torch.where(query_is_noised, noised_sees, clean_sees)

    mask = (same_seg & allowed) | (multimodal_mask & example_id_mask & subsegment_mask)

    return mask

@dataclasses.dataclass
class MultimodalBlockAttentionBias:
    diffusion_config: DiffusionConfig

    def __call__(
            self,
            section_types: torch.Tensor,
            subsegment_ids: torch.Tensor,
            position_ids: torch.Tensor,
            dtype: torch.dtype,
    ):
        mask = multimodal_dialogue_block_causal(
            section_types, subsegment_ids, position_ids, self.diffusion_config.block_size).unsqueeze(1)
        # torch.where with scalar args would promote the bias to float32 regardless of `dtype`
        bias = torch.zeros_like(mask, dtype=dtype)
        bias.masked_fill_(~mask, torch.finfo(dtype).min)
        return bias


def block_diffusion_mask_mod(layout: BlockLayout):
    """The rule of `multimodal_dialogue_block_causal` as a flex-attention `mask_mod`,
    `(b, h, q, kv) -> bool`: the same comparisons of the per-token values at the query and
    at the key (the dense builder is the reference, `tests/diffusion/test_flex_attention.py`)"""
    section_types, subsegment_ids, example_id, block, stands_for = (
        layout.section_types, layout.subsegment_ids, layout.example_id, layout.block,
        layout.stands_for)

    def mask_mod(b, h, q, kv):
        section_q, section_kv = section_types[b, q], section_types[b, kv]
        subsegment_q, subsegment_kv = subsegment_ids[b, q], subsegment_ids[b, kv]
        block_q, block_kv = block[b, q], block[b, kv]
        clean_q = (section_q == SEC_PROMPT) | (section_q == SEC_CLEAN_RESPONSE)
        clean_kv = (section_kv == SEC_PROMPT) | (section_kv == SEC_CLEAN_RESPONSE)
        noised_q, noised_kv = section_q >= SEC_NOISE_RESPONSE, section_kv >= SEC_NOISE_RESPONSE
        # Clean text sees the clean text of the blocks up to its own; a copy
        # sees the clean text of the blocks before the one it stands for and its own copy
        # (same section type) in its own block
        clean_sees = clean_kv & (block_kv <= block_q)
        noised_sees = (clean_kv & (block_kv < stands_for[b, q])) | (
            (section_q == section_kv) & (block_kv == block_q))
        text = ((subsegment_q == subsegment_kv) & (clean_q | noised_q) & (clean_kv | noised_kv)
                & ((noised_q & noised_sees) | (~noised_q & clean_sees)))
        # BOS and the image tokens of the example are seen by everything in it, the image
        # tokens not by BOS
        context = ((example_id[b, q] == example_id[b, kv]) & (subsegment_q <= subsegment_kv)
                   & ((section_kv == SEC_BOS) | ((section_kv == SEC_MULTIMODAL) & (section_q != SEC_BOS))))
        return text | context

    return mask_mod


@dataclasses.dataclass
class FlexBlockAttentionMask:
    """The block-diffusion rule as a flex-attention `BlockMask` for
    `DiffusionMolmo2.forward(block_mask=...)`, the `attention_bias_type='flex'` alternative to
    the dense bias of `MultimodalBlockAttentionBias` (docs/flex_attention.md): the kernel
    skips the fully masked 128-token tiles instead of reading a `(B, 1, S, S)` bias.
    Training only; `generate` keeps the dense bias."""
    diffusion_config: DiffusionConfig

    def __post_init__(self):
        # Eager `create_block_mask` materializes the (B, S, S) mask with int64 intermediates
        self._create_block_mask = torch.compile(create_block_mask)

    def __call__(
            self,
            section_types: torch.Tensor,
            subsegment_ids: torch.Tensor,
            position_ids: torch.Tensor,
            dtype: Optional[torch.dtype] = None,
    ) -> BlockMask:
        """`dtype` is the dense builder's argument and unused: the mask is boolean"""
        layout = block_layout(
            section_types, subsegment_ids, position_ids, self.diffusion_config.block_size)
        mask_mod = block_diffusion_mask_mod(layout)
        batch_size, seq_len = section_types.shape
        return self._create_block_mask(
            mask_mod, batch_size, None, seq_len, seq_len, device=section_types.device)


ATTENTION_BIAS_REGISTRY = {
    "basic": MultimodalBlockAttentionBias,
    "flex": FlexBlockAttentionMask,
}


def masked_token_loss_factor(noise_level: torch.Tensor, form: str) -> torch.Tensor:
    """Loss weight of a masked token from the level its copy was masked at (with
    probability p = 1 - level), `DiffusionConfig.loss_weight_form`

    'nelbo' is 1 / p, the negative-ELBO weight of masked diffusion with a linear schedule.
    The complementary noiser reports 1 - t on the inverted copy, so it is weighed by its
    own masking probability t."""
    if form == "nelbo":
        return 1. / (1. - noise_level + 1e-6)
    raise ValueError(f"Unknown loss_weight_form {form!r}")


@dataclasses.dataclass
class DiffusionTrainer(Trainer):
    diffusion_config: DiffusionConfig = None

    def __post_init__(self):
        if self.diffusion_config is None:
            raise ValueError("DiffusionConfig must be provided for DiffusionTrainer")

        log.info("Using diffusion trainer with config:")
        log.info(self.diffusion_config)

        # Falls back to the plain `noise_type` noiser unless batches carry per-dataset
        # `token_label_noiser` tags (see `WeightedDataset.noise_type`); the tag ids
        # index the spec table both sides derive from the mixture config
        noise_type_table = get_noise_type_table(self.cfg.data)
        check_visual_noising_sources(
            self.diffusion_config, noise_type_table,
            getattr(self.cfg.data, "label_sources", None))
        self.noiser = PerDatasetNoiser(self.diffusion_config, noise_type_table=noise_type_table)
        self.attention_bias = ATTENTION_BIAS_REGISTRY[self.diffusion_config.attention_bias_type](
            self.diffusion_config)
        self.masking_logger = self._build_masking_logger(noise_type_table)
        # For the coverage metric of the batches: a dataset without a store and answers
        # that match no stored unit both leave fill values
        self.stored_columns = [
            column for source in getattr(self.cfg.data, "label_sources", None) or []
            for column in get_label_source(source).columns]
        self.eos_token_id = (
            self.cfg.model.build_tokenizer().eos_token_id if self.stored_columns else None)

        self._noising_generator: Optional[torch.Generator] = None

        super().__post_init__()
        if self.diffusion_config.attention_bias_type == "flex" and self.device.type == "cuda" and (
                self.cfg.compile is None or self.cfg.compile.backend != "inductor"
                or self.cfg.model.llm.compile != "blocks"):
            raise ValueError(
                "attention_bias_type='flex' needs the blocks compiled with inductor "
                "(TrainConfig.compile, LlmConfig.compile='blocks'): outside torch.compile, "
                "flex_attention runs an unfused reference that materializes the "
                "(B, heads, S, S) scores")

    def _dataset_names(self):
        return getattr(getattr(self.dataset, "dataset", None), "dataset_names", None)

    def _build_masking_logger(self, noise_type_table) -> Optional[MaskingSampleLogger]:
        """Rank 0 documents how a few examples of each dataset were masked, if enabled"""
        if self.diffusion_config.log_masking_samples <= 0 or get_global_rank() != 0:
            return None
        if not self.cfg.save_folder or not hasattr(self.cfg.model, "build_tokenizer"):
            return None
        dataset_names = self._dataset_names()
        if not dataset_names:
            if self.cfg.data.dataset:
                dataset_names = [self.cfg.data.dataset]
            else:
                log.warning("Dataset names unavailable, not logging masking samples")
                return None
        try:
            tokenizer = self.cfg.model.build_tokenizer()
        except Exception:
            log.exception("Could not build a tokenizer, not logging masking samples")
            return None
        output_dir = join(self.cfg.save_folder, "masking_samples")
        log.info(f"Logging {self.diffusion_config.log_masking_samples} masking samples per "
                 f"dataset to {output_dir}")
        return MaskingSampleLogger(
            tokenizer, dataset_names, noise_type_table,
            default_noise_type=self.diffusion_config.noise_type,
            mask_token_id=self.diffusion_config.mask_token_id,
            output_dir=output_dir,
            samples_per_dataset=self.diffusion_config.log_masking_samples)

    def _prepare_diffusion_batch(self, batch: Dict[str, Any],
                                 ctx: Optional[NoisingContext] = None) -> Dict[str, Any]:
        """Noise a collated batch in place: mask tokens and weight the loss of a masked
        token by `masked_token_loss_factor` of the level its copy was masked at

        The attention rule is not part of it: it is built per forward pass
        (`_attention_kwargs`)."""
        noising_mask = batch["loss_masks"] > 0

        noised_inputs, noise_level = self.noiser(batch, noising_mask, ctx=ctx)
        if self.masking_logger is not None:
            self.masking_logger.log_batch(batch, noised_inputs, noise_level, self.global_step)
        batch["input_ids"] = noised_inputs
        loss_factor = masked_token_loss_factor(noise_level, self.diffusion_config.loss_weight_form)
        noised_positions = noised_inputs == self.diffusion_config.mask_token_id
        batch["loss_masks"] = torch.where(noised_positions, batch["loss_masks"] * loss_factor, 0.)

        if 'attention_mask' in batch:
            del batch['attention_mask']
        metrics = {"fraction_noised_tokens": noised_positions.float().mean()}
        if self.stored_columns:
            # The EOS and the block padding never have a stored value
            answer_tokens = noising_mask & (batch["labels"] != self.eos_token_id)
            for column in self.stored_columns:
                values = batch[f"token_label_{column.name}"][answer_tokens]
                has_value = (values != column.fill).reshape(len(values), -1).any(dim=1)
                metrics[f"label_coverage_{column.name}"] = \
                    has_value.sum() / answer_tokens.sum().clamp(min=1)
        self._batch_metrics.append(metrics)

        return batch

    def _attention_kwargs(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """The attention rule of a batch as the model forward takes it: the dense
        `attention_bias`, or the `block_mask` of flex attention (`attention_bias_type`)"""
        section_types, subsegment_ids, position_ids = (
            batch['section_types'], batch['subsegment_ids'], batch['position_ids'])
        # The bias gives a noised token without a clean version the view of the block that
        # `generate` decodes, every earlier block, which in a training row would include the
        # response the token is a copy of
        _, has_clean = clean_counterparts(section_types, subsegment_ids, position_ids)
        if not has_clean[section_types >= SEC_NOISE_RESPONSE].all():
            raise ValueError(
                "A noised token has no clean version with its position id in front of it: "
                "the noised copies have to directly follow the response they mirror")
        mask = self.attention_bias(section_types, subsegment_ids, position_ids,
                                   self.model.embedding_dtype())
        if isinstance(mask, BlockMask):
            return {"block_mask": mask}
        return {"attention_bias": mask}

    def train_batch(self, batch: Dict[str, Any], compute_metrics) -> Tuple[torch.Tensor, Optional[Dict]]:
        # Reseeded every step from (seed, step, rank), so a resumed run replays the draws
        generator = None
        if self.diffusion_config.noising_seed is not None:
            if self._noising_generator is None:
                self._noising_generator = torch.Generator(device=self.device)
            self._noising_generator.manual_seed(derive_noising_seed(
                self.diffusion_config.noising_seed, self.global_step, get_global_rank()))
            generator = self._noising_generator
        ctx = NoisingContext(global_step=self.global_step, generator=generator)
        self._prepare_diffusion_batch(batch, ctx)
        return super().train_batch(batch, compute_metrics)

    def model_forward(self, batch: Dict[str, Any], compute_z_loss: bool = False) -> Tuple:
        # The attention rule is built for one micro-batch (the dense bias is (B, 1, S, S)),
        # in a dict of its own because `train_batch` keeps every micro-batch alive until
        # the step is over
        return super().model_forward(
            {**batch, **self._attention_kwargs(batch)}, compute_z_loss=compute_z_loss)



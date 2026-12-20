import dataclasses
import math
import logging
from dataclasses import field
from typing import (
    ClassVar,
    Optional,
    Sequence,
    Tuple,
    Iterator,
    List,
    Dict,
)
import numpy as np
import torch
import torch.nn.functional as F
from torch.distributed.fsdp import fully_shard

from fodi import tokenizer
from fodi.config import ANY_VALUE, D, drop_removed_settings
from fodi.models.model_config import BaseModelConfig
from fodi.models.molmo2.molmo2_preprocessor import Molmo2PreprocessorConfig
from fodi.models.model import (
    OLMoOutput,
    OLMoGenerateOutput,
    ModelBase,
)
from fodi.preprocessing.data_formatter import DataFormatter
from fodi.nn.beam_search import BeamSearch, Constraint, FinalSequenceScorer, Sampler
from fodi.preprocessing.multimodal_collator import MMCollator
from fodi.preprocessing.multimodal_preprocessor import ExamplePreprocessor
from fodi.tokenizer import get_special_token_ids
from fodi.nn.llm import LlmConfig, Llm
from fodi.nn.vision_backbone import MolmoVisionBackbone, MolmoVisionBackboneConfig
from fodi.nn.varlen_attention import (
    VarlenPlan, build_attention_mask, build_varlen_plan, layout_from_ids)
from fodi.torch_util import BufferCache, get_default_device

log = logging.getLogger(__name__)

REMOVED_MODEL_SETTINGS = {
    # Context parallelism; of the model config, it only changed how the research code
    # collated the padded batches of training
    "cp_enabled": ANY_VALUE,
    "apply_cp_to_vision_backbone": ANY_VALUE,
}
"""`Molmo2Config` settings of the research code that saved configs still hold
(`drop_removed_settings`)"""


@dataclasses.dataclass
class Molmo2Config(BaseModelConfig):
    """Molmo2 model configuration"""
    _model_name: ClassVar[str] = "video_olmo"

    data_formatter: DataFormatter = field(default_factory=DataFormatter)
    """How to prompt the model for different tasks"""

    llm: LlmConfig = field(default_factory=LlmConfig)
    """LLM to use for generation"""

    vision_backbone: Optional[MolmoVisionBackboneConfig] = field(default_factory=MolmoVisionBackboneConfig)
    """Vision embedding module to get image features"""

    mm_preprocessor: Molmo2PreprocessorConfig = field(default_factory=Molmo2PreprocessorConfig)
    """How to crop images and encoding jointly with text"""

    bi_directional_attn: Optional[str] = None
    """Allow bidirectional attention for some tokens"""

    @classmethod
    def update_legacy_settings(cls, config: D) -> D:
        if "debug" in config:
            assert not config.pop("debug")
        if "shared_low_high_embedding" in config:
            del config["shared_low_high_embedding"]
        if "llm" not in config:
            raise NotImplementedError("Molmo v1 style configs (without `llm`) are not part of this release")
        config = drop_removed_settings(config, REMOVED_MODEL_SETTINGS, "model")
        config.llm = LlmConfig.update_legacy_settings(config.llm)
        if config.vision_backbone is not None:
            config.vision_backbone = MolmoVisionBackboneConfig.update_legacy_settings(config.vision_backbone)
        config.data_formatter = DataFormatter.update_legacy_settings(config.data_formatter)
        config.mm_preprocessor = Molmo2PreprocessorConfig.update_legacy_settings(config.mm_preprocessor)
        return config

    def build_tokenizer(self):
        """Tokenizer this model uses"""
        return self.llm.build_tokenizer()

    def build_preprocessor(
        self,
        for_inference,
        is_training=True,
        max_seq_len: Optional[int] = None,
        include_image=False
    ) -> ExamplePreprocessor:
        """
        Build a preprocessor that converts 'raw' image/text data from various tasks into tensors
        inputs/targets that can be passed to the model's forward/generate methods
        """
        return ExamplePreprocessor(
            self.data_formatter,
            self.mm_preprocessor.build(
                self.build_tokenizer(),
                self.vision_backbone.build_preprocessor(),
                max_seq_len
            ),
            for_inference=for_inference,
            is_training=is_training,
            include_image=include_image
        )

    def build_collator(self, output_shapes, pad_mode: str) -> MMCollator:
        """Collators for tensors from the preprocessor produces"""
        return MMCollator(
            get_special_token_ids(self.build_tokenizer()),
            output_shapes,
            pad=pad_mode,
        )

    def build_model(self, device=None, diffusion_config=None):
        if diffusion_config is None:
            return Molmo2(self, device)
        from fodi.diffusion.diffusion_molmo2 import DiffusionMolmo2
        return DiffusionMolmo2(self, diffusion_config, device)

    @property
    def max_sequence_length(self):
        return self.llm.max_sequence_length


class Molmo2(ModelBase):

    def __init__(self, config: Molmo2Config, device=None):
        super().__init__()
        self.config = config
        self.__cache = BufferCache()
        self.transformer: Llm = self.config.llm.build(self.__cache, device)
        self.vision_backbone: Optional[MolmoVisionBackbone] = None
        if self.config.vision_backbone is not None:
            self.vision_backbone = self.config.vision_backbone.build(self.config.llm, device)
        self.special_ids = tokenizer.get_special_token_ids(self.config.build_tokenizer())
        # Tokens that can have bidirectional attention (`bi_directional_attn`)
        self._image_token_ids = [self.special_ids[x] for x in [
            tokenizer.IMAGE_PATCH_TOKEN,
            tokenizer.IM_COL_TOKEN,
            tokenizer.IM_START_TOKEN,
            tokenizer.LOW_RES_IMAGE_START_TOKEN,
            tokenizer.FRAME_START_TOKEN,
            tokenizer.IM_END_TOKEN,
            tokenizer.FRAME_END_TOKEN,
            tokenizer.IMAGE_LOW_RES_TOKEN,
        ]]
        if self.config.bi_directional_attn:
            self.__cache["image_tokens"] = torch.as_tensor(
                self._image_token_ids, dtype=torch.long, device=get_default_device())

        if self.config.bi_directional_attn == "within_image":
            raise NotImplementedError("bi_directional_attn='within_image' is not part of this release")
        self._low_res_image_start = self.special_ids[tokenizer.LOW_RES_IMAGE_START_TOKEN]
        self._frame_end = self.special_ids[tokenizer.FRAME_END_TOKEN]
        self._frame_start = self.special_ids[tokenizer.FRAME_START_TOKEN]
        self._image_end_token_id = self.special_ids[tokenizer.IM_END_TOKEN]
        self._image_start_token_id = self.special_ids[tokenizer.IM_START_TOKEN]
        self._image_low_res_id = self.special_ids[tokenizer.IMAGE_LOW_RES_TOKEN]
        self._image_high_res_id = self.special_ids[tokenizer.IMAGE_PATCH_TOKEN]
        self._image_patch_id = self.special_ids[tokenizer.IMAGE_PATCH_TOKEN]
        self._image_col_token_id = self.special_ids[tokenizer.IM_COL_TOKEN]

    def reset_parameters(self):
        """Re-initialize the weights from scratch"""
        self.transformer.reset_parameters()
        if self.vision_backbone is not None:
            self.vision_backbone.reset_parameters()

    def apply_activation_checkpointing(self):
        """Enable activation checkpointing"""
        self.transformer.apply_activation_checkpointing()
        if self.vision_backbone is not None:
            self.vision_backbone.apply_activation_checkpointing()

    def apply_compile(self, **compile_kwargs):
        """Compile the model with `torch.compile`"""
        self.transformer.apply_compile(**compile_kwargs)
        self.vision_backbone.apply_compile(**compile_kwargs)

    def warmup_cache(self, device):
        """Pre-fill the buffer-cache"""
        if self.transformer.blocks[0].rotary_emb is not None:
            self.transformer.blocks[0].rotary_emb.warmup_cache(device)

    def build_attn_plan(self, input_ids, subsegment_ids=None) -> VarlenPlan:
        """The flash-attn varlen plan of a `[B, S]` batch (`-1` = padding) for
        `forward(attn_plan=...)`: the exact attention rule of this model (padding, causal,
        `bi_directional_attn` image blocks, subsegments) as varlen documents, built on the
        CPU (see `fodi/nn/varlen_attention.py`)"""
        def to_np(x):
            return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)

        valid, seg, img, frame = layout_from_ids(
            to_np(input_ids), None if subsegment_ids is None else to_np(subsegment_ids),
            self._image_token_ids, [self._frame_start, self._low_res_image_start])
        return build_varlen_plan(valid, seg, img, frame, self.config.bi_directional_attn)

    def embedding_dtype(self) -> torch.dtype:
        return self.transformer.wte.embedding.dtype

    def apply_fsdp2(self, **fully_shard_kwargs):
        """Fully shard this model using `fully_shard`"""
        if self.vision_backbone is not None:
            self.vision_backbone.apply_fsdp2(**fully_shard_kwargs)
        self.transformer.apply_fsdp2(**fully_shard_kwargs)
        fully_shard(self, **fully_shard_kwargs)

    def get_connector_parameters(self) -> Iterator[torch.Tensor]:
        parameters = list(self.vision_backbone.get_connector_parameters())
        if self.config.llm.additional_vocab_size:
            parameters.append(self.transformer.wte.new_embedding)
        return parameters

    def get_vit_parameters(self) -> Iterator[torch.Tensor]:
        if self.vision_backbone is None:
            return []
        else:
            return self.vision_backbone.image_vit.parameters()

    def get_llm_parameters(self) -> Iterator[torch.Tensor]:
        if self.config.llm.additional_vocab_size:
            return (
                param for param in self.transformer.parameters() if
                param is not self.transformer.wte.new_embedding
            )
        else:
            return self.llm.parameters()

    def get_non_weight_decay_params(self) -> Iterator[torch.Tensor]:
        exclude_list = {
            "wte", "attn_norm", "ff_norm",
            "pre_attn_norm", "post_attn_norm",
            "pre_ff_norm", "post_ff_norm",
            "ln_f",
            "pre_ln",
            "attention_norm", "ffn_norm",
            "lambda1", "lambda2",
            "positional_embedding", "class_embedding", "patch_embedding",
        }
        return (param for name, param in self.named_parameters() if
                any(part in exclude_list for part in name.split(".")))

    @property
    def device(self) -> torch.device:
        return self.transformer.ln_f.weight.device

    def num_params(self, include_embedding: bool = True) -> int:
        """Get the total number of parameters."""
        params = (np for np in self.named_parameters())
        if not include_embedding:
            params = filter(  # type: ignore
                lambda np: ".wte." not in np[0] and ".wpe." not in np[0],
                params,
            )
        return sum(p.numel() for _, p in params)

    def forward(
        self,
        input_ids: torch.LongTensor,
        input_embeddings: Optional[torch.FloatTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        attention_bias: Optional[torch.Tensor] = None,
        response_mask: Optional[torch.Tensor] = None,
        subsegment_ids: Optional[torch.Tensor] = None,
        section_types: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        labels: Optional[torch.LongTensor] = None,
        loss_masks: Optional[torch.Tensor] = None,
        # Image data
        images: Optional[torch.Tensor] = None,
        image_masks: Optional[torch.Tensor] = None,
        token_pooling: Optional[torch.Tensor] = None,

        response_logits_only = False,
        past_key_values: Optional[Sequence[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        last_logits_only: bool = False,
        output_hidden_states: Optional[bool] = None,
        append_last_valid_logits: Optional[torch.Tensor] = None,
        attn_plan: Optional[VarlenPlan] = None,
        crop_mask: Optional[torch.Tensor] = None,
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
        :param response_mask: A tensor of shape `(batch_size, seq_len)` that indicates
            the response mask. A `1` value in the mask means that the corresponding token
            is a response token. A `0` means that the corresponding token is not
            a response token.
        :param past_key_values: Pre-computed keys and values for each attention block.
            Can be used to speed up sequential decoding. The `input_ids` which have
            their past given to this model should not be passed as `input_ids` as they have already been computed.
        :param use_cache: If `True`, return key and value tensors for each block.
        :param last_logits_only: If `True`, only compute the logits for the last token of each sequence.
            This can speed up decoding when you only care about the next token.
        :param attn_plan: The attention rule of this batch as flash-attn varlen documents
            (`build_attn_plan`), used instead of the dense `[B, 1, S, S]` bias; no KV cache,
            no `attention_bias`.
        :param crop_mask: `(batch_size, num_crops)` bool, the crops of `images` to run
            through the ViT (the rest is collator padding that the token pooling never
            references); default: all of them.
        """
        output_hidden_states = output_hidden_states if output_hidden_states is not None else False

        if past_key_values:
            assert len(past_key_values) == self.config.llm.n_layers

        has_image = images is not None

        assert not (
            has_image and input_embeddings is not None
        ), "Cannot provide both images and input embeddings."
        assert not (
            has_image and past_key_values is not None
        ), "Cached key and values should not be used with images."

        batch_size, seq_len = input_ids.size() if input_embeddings is None else input_embeddings.size()[:2]
        dev = input_ids.device
        if past_key_values is None:
            past_length = 0
        else:
            past_length = past_key_values[0][0].size(-2)

        # Build position_ids and attention_mask if needed
        if input_ids is not None:
            if attention_mask is None:
                attention_mask = input_ids != -1
            input_ids = input_ids * (input_ids != -1).to(input_ids.dtype)
            if position_ids is None:
                if subsegment_ids is not None:
                    raise ValueError("Positioned ids must be given if using subsegment_ids")
                position_ids = torch.clamp(
                    torch.cumsum(attention_mask.to(torch.int32), dim=-1) - 1,
                    min=0,
                    ).broadcast_to((batch_size, attention_mask.shape[-1]))
        else:
            assert attention_mask is not None
            assert position_ids is not None

        # Transform the attention mask into a 3D tensor
        attention_mask_len = past_length + seq_len  # mask should include the K/V cache
        if len(attention_mask.shape) == 2:
            attention_mask = attention_mask[:, :attention_mask_len]
            attention_mask = attention_mask[:, None, :]
        assert attention_mask.shape[-1] == attention_mask_len

        if input_embeddings is not None:
            x = input_embeddings
        else:
            x = self.transformer.wte(input_ids)

        if attn_plan is not None:
            # The mask as flash-attn varlen documents (`fodi/nn/varlen_attention.py`), so the
            # blocks skip the dense bias entirely
            assert attention_bias is None and past_key_values is None and not use_cache, \
                "attn_plan replaces the attention bias and does not support a KV cache"
            if subsegment_ids is not None:
                assert not use_cache, "Subsegment_ids cannot be used with cache."
            attention_bias = None
        else:
            # Build causal mask
            if "causal_mask" not in self.__cache or self.__cache["causal_mask"].shape[-1] < attention_mask_len:
                self.__cache["causal_mask"] = torch.tril(torch.ones(
                    attention_mask_len, attention_mask_len,device=dev, dtype=torch.bool))[None, :, :]
            causal_mask = self.__cache["causal_mask"].to(dev)[:, :attention_mask_len, :attention_mask_len]

            # Modify to allow select bi-directional attention if configured. The tokens a
            # pass over the KV cache adds are decoded text, which attends causally to the
            # whole sequence under every mode (images cannot be given with a cache), so the
            # image blocks are only built for a pass without one: `input_ids` holds the
            # new tokens alone, and the rule is built over the cached keys too
            bi_directional_attn = None if past_length else self.config.bi_directional_attn
            img = frame = None
            if bi_directional_attn is not None:
                image_tokens = self.__cache["image_tokens"].to(input_ids.device)
                img = torch.any(input_ids[:, :, None] == image_tokens[None, None, :], -1)
            if subsegment_ids is not None:
                assert not use_cache, "Subsegment_ids cannot be used with cache."
            # Padding (keys), causal | bidirectional image blocks, subsegments: the rule is
            # shared with the flash-attn varlen plan (`fodi/nn/varlen_attention.py`)
            attention_mask = build_attention_mask(
                attention_mask, subsegment_ids, img, frame, bi_directional_attn, causal=causal_mask)
            attention_mask = attention_mask.unsqueeze(1)  # for head dimension

            # Convert mask to a float mask, and possibly combine with `attention_bias`
            if attention_bias is not None:
                attention_bias = torch.where(attention_mask, attention_bias, torch.finfo(x.dtype).min)
            else:
                attention_bias = torch.where(attention_mask, 0, torch.finfo(x.dtype).min)

        if images is not None:
            vision_backbone_output = self.vision_backbone(
                images, 
                image_masks, 
                token_pooling, 
                crop_mask=crop_mask,
            )
            image_features = vision_backbone_output
            is_high_res_patch = input_ids.view(-1) == self._image_high_res_id
            x.view(-1, x.shape[-1])[is_high_res_patch] += image_features

        all_block_kwargs = {}
        if attn_plan is not None:
            all_block_kwargs["attn_plan"] = attn_plan

        # Add input + positional embeddings and apply dropout.
        # shape: (batch_size, seq_len, d_model)
        x = self.transformer.emb_drop(x)  # type: ignore

        # normalized
        if self.config.llm.normalize_input_embeds:
            x = x * (self.config.llm.d_model ** 0.5)

        attn_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = (
            [] if use_cache else None
        )
        all_hidden_states = []
        for block_idx, block in enumerate(self.transformer.blocks):
            if output_hidden_states:
                # add hidden states
                all_hidden_states.append(x)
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

        if last_logits_only:
            # shape: (batch_size, 1, d_model)
            if append_last_valid_logits is not None:
                last_valid_output = x[
                    torch.arange(x.shape[0], device=x.device), append_last_valid_logits.to(x.device)]
                x = last_valid_output.unsqueeze(1)
            else:
                x = x[:, -1, :].unsqueeze(1)

        # Apply final layer norm.
        # shape: (batch_size, seq_len or 1, d_model)
        x = self.transformer.ln_f(x)  # type: ignore
        if output_hidden_states:
            # add final hidden state post-final-layernorm, following HuggingFace's convention
            all_hidden_states.append(x)

        if response_logits_only:
            assert not append_last_valid_logits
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
            hidden_states=tuple(all_hidden_states) if output_hidden_states else None,
            labels=labels,
            loss_masks=loss_masks,
            response_mask=response_mask,
        )

    def generate(
        self,
        batch,
        attention_bias: Optional[torch.Tensor] = None,
        max_steps: int = 10,
        beam_size: int = 1,
        per_node_beam_size: Optional[int] = None,
        sampler: Optional[Sampler] = None,
        min_steps: Optional[int] = None,
        final_sequence_scorer: Optional[FinalSequenceScorer] = None,
        constraints: Optional[List[Constraint]] = None,
        is_distributed: bool=False
    ) -> OLMoGenerateOutput:
        """
        Generate token IDs using beam search.

        Note that by default ``beam_size`` is set to 1, which is greedy decoding.

        :param input_ids: A tensor of shape `(batch_size, seq_len)`.
        :param attention_mask: A optional tensor of shape `(batch_size, seq_len)`, the same
            as for the forward method.
        :param attention_bias: A tensor of shape
            `(batch_size, 1, seq_len + tokens_to_generate, seq_len + tokens_to_generate)`,
            the same as for the forward method except only one shape is excepted here.

        For an explanation of the other arguments, see :class:`BeamSearch`.
        """
        input_ids: torch.LongTensor = batch["input_ids"]
        attention_mask: Optional[torch.Tensor] = batch.get("attention_mask")
        image_args = dict(
            images=batch.get("images"),
            image_masks=batch.get("image_masks"),
            low_res_token_pooling=batch.get("low_res_token_pooling"),
            token_pooling=batch.get("token_pooling"),
            num_images=batch.get("num_images"),
            multimodal_type=batch.get("multimodal_type"),
            num_image_starts=batch.get("num_image_starts"),
        )

        llm_cfg = self.config.llm

        beam_search = BeamSearch(
            llm_cfg.build_tokenizer().eos_token_id,
            max_steps=max_steps,
            beam_size=beam_size,
            per_node_beam_size=per_node_beam_size,
            sampler=sampler,
            min_steps=min_steps,
            final_sequence_scorer=final_sequence_scorer,
            constraints=constraints,
            distributed_model=is_distributed
        )

        # Validate inputs.
        batch_size, seq_len = input_ids.shape
        mask_len = seq_len + max_steps if llm_cfg.use_position_ids else seq_len
        position_ids: Optional[torch.Tensor] = None
        append_last_valid_logits: Optional[torch.Tensor] = None
        if llm_cfg.use_position_ids and attention_mask is None:
            attention_mask = input_ids != -1
            position_ids = torch.clamp(
                torch.cumsum(attention_mask.to(torch.int32), dim=-1) - 1,
                min=0
            )
            append_last_valid_logits = attention_mask.long().sum(dim=-1) - 1
            attention_mask = torch.cat(
                [attention_mask, attention_mask.new_ones((batch_size, max_steps))],
                dim=1,
            )
        if attention_mask is not None:
            assert attention_mask.shape == (batch_size, mask_len)
        if attention_bias is not None:
            assert len(attention_bias.shape) == 4
            assert attention_bias.shape[:2] == (batch_size, 1)
            assert (
                seq_len + beam_search.max_steps
                <= attention_bias.shape[2]
                == attention_bias.shape[3]
                <= llm_cfg.max_sequence_length
            )

        tokens_generated = 0

        def flatten_past_key_values(
            past_key_values: List[Tuple[torch.Tensor, torch.Tensor]],
        ) -> Dict[str, torch.Tensor]:
            out = {}
            for i, (key, value) in enumerate(past_key_values):
                out[f"past_key_{i}"] = key
                out[f"past_value_{i}"] = value
            return out

        def unflatten_past_key_values(
            past_key_values: Dict[str, torch.Tensor],
        ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
            out = []
            for i in range(self.config.llm.n_layers):
                past_key = past_key_values[f"past_key_{i}"]
                past_value = past_key_values[f"past_value_{i}"]
                out.append((past_key, past_value))
            return out

        def step(
            last_predictions: torch.Tensor, state: Dict[str, torch.Tensor]
        ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
            nonlocal tokens_generated
            nonlocal position_ids
            nonlocal image_args
            nonlocal append_last_valid_logits
            attention_mask = state.get("attention_mask")
            attention_bias = state.get("attention_bias")

            if tokens_generated > 0:
                past_key_values = unflatten_past_key_values(state)
                input_ids = last_predictions.unsqueeze(1)
                if not llm_cfg.use_position_ids and attention_mask is not None:
                    group_size = input_ids.shape[0]
                    attention_mask = torch.cat((attention_mask, attention_mask.new_ones((group_size, 1))), dim=-1)
                if llm_cfg.use_position_ids:
                    position_ids = position_ids[:, -1:] + 1
                    _, *last_dims = position_ids.size()
                    _position_ids = (
                        position_ids.unsqueeze(1)
                        .expand(batch_size, beam_size, *last_dims)
                        .reshape(batch_size * beam_size, *last_dims)
                    )
                else:
                    _position_ids = None

                _image_args = {}
                _append_last_valid_logits = None
            else:
                past_key_values = None
                input_ids = state["input_ids"]
                _image_args = image_args
                _position_ids = position_ids
                _append_last_valid_logits = append_last_valid_logits

            tokens_generated += 1

            # Run forward pass of model to get logits, then normalize to get log probs.
            # We allow the pre-fill stage to compile, but generation is not compiled
            # since it would require recompiling for each step as the KV cache grows
            output = self(
                input_ids,
                attention_mask=attention_mask,
                attention_bias=attention_bias,
                position_ids=_position_ids,
                past_key_values=past_key_values,
                use_cache=True,
                last_logits_only=True,
                append_last_valid_logits=_append_last_valid_logits,
                **_image_args
            )
            log_probs = F.log_softmax(output.logits[:, -1, :], dim=-1)

            # Create new state.
            state = flatten_past_key_values(output.attn_key_values)
            if attention_mask is not None:
                state["attention_mask"] = attention_mask
            if attention_bias is not None:
                state["attention_bias"] = attention_bias

            return log_probs, state

        initial_preds = input_ids.new_zeros((batch_size,))  # This is arbitrary, we won't use this.
        state: dict[str, torch.Tensor] = {"input_ids": input_ids}
        if attention_mask is not None:
            state["attention_mask"] = attention_mask
        if attention_bias is not None:
            state["attention_bias"] = attention_bias
        with torch.inference_mode(), torch.compiler.set_stance("force_eager"):
            token_ids, scores = beam_search.search(initial_preds, state, step)

        return OLMoGenerateOutput(
            token_ids=token_ids,  # type: ignore[arg-type]
            scores=scores,  # type: ignore[arg-type]
        )

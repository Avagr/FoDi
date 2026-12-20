from __future__ import annotations

from typing import NamedTuple, Optional, List, Tuple, Dict, Union, Iterator

import numpy as np
import torch
import torchmetrics

from fodi.nn.beam_search import Constraint, FinalSequenceScorer, Sampler


class OLMoOutput(NamedTuple):
    logits: torch.FloatTensor
    """
    A tensor of shape `(batch_size, seq_len, vocab_size)` representing the log probabilities
    for the next token *before* normalization via (log) softmax.
    """

    attn_key_values: Optional[List[Tuple[torch.Tensor, torch.Tensor]]]
    """
    Attention keys and values from each block.
    """

    hidden_states: Optional[Tuple[torch.Tensor]]
    """
    Hidden states from each block.
    """

    metrics: Optional[Dict[str, Union[torch.Tensor, torchmetrics.Metric]]] = None
    """
    Model-specific metrics and losses
    """

    internal: Optional[Dict[str, torch.Tensor]] = None
    """
    Internal data the might be used for visualizations
    """

    labels: Optional[torch.LongTensor] = None
    """
    Labels for the input sequence, a tensor of shape `(batch_size, seq_len)`.
    """

    loss_masks: Optional[torch.FloatTensor] = None
    """
    Loss masks for the input sequence, a tensor of shape `(batch_size, seq_len)`.
    """

    response_mask: Optional[torch.BoolTensor] = None
    """
    Response mask for the input sequence, a tensor of shape `(batch_size, seq_len)
    """


class OLMoGenerateOutput(NamedTuple):
    token_ids: torch.LongTensor
    """
    The generated token IDs, a tensor of shape `(batch_size, beam_size, max_steps)`.
    These do *not* include the original input IDs.
    """

    scores: torch.FloatTensor
    """
    The scores of the generated sequences, a tensor of shape `(batch_size, beam_size)`.
    """

    internal: Optional[Dict] = None
    """
    Internal data the might be used for visualizations
    """

    unmasked_per_pass: Optional[List[np.ndarray]] = None
    """
    Block-diffusion decoding only: per example, the number of tokens each forward pass that
    decoded the example unmasked. Passes the example only sat through, because its block was
    already finished or it had ended in an EoS block before, are left out, so the counts do
    not depend on the batch the example was decoded in.
    """

    unmask_pass: Optional[List[np.ndarray]] = None
    """
    Block-diffusion decoding only: per example, for every token of `token_ids` the forward
    pass of the batch that unmasked it. Only the order is meaningful: the passes of a row
    are not consecutive when it waits for the other rows of its batch.
    """


class BlockDiffusionModel:
    """Marker mixin for models trained/decoded with block diffusion.

    Model-agnostic code (e.g. the inference evaluator) keys on this class instead of a
    concrete model type to decide whether generation needs a `Remasker` sampler.
    """


class ModelBase(torch.nn.Module):

    def reset_parameters(self):
        """Re-initialize the weights from scratch"""
        raise NotImplementedError()

    def apply_activation_checkpointing(self):
        """Enable activation checkpointing"""
        raise NotImplementedError()

    def apply_compile(self, **compile_kwargs):
        """Compile the model with `torch.compile`"""
        raise NotImplementedError()

    def warmup_cache(self, device):
        """Pre-fill the buffer-cache"""
        raise NotImplementedError()

    def embedding_dtype(self) -> torch.dtype:
        """dtype of the input embeddings, used e.g. to build attention biases that match it"""
        return next(self.parameters()).dtype

    def apply_fsdp2(self, **fully_shard_kwargs):
        """Fully shard this model using `fully_shard`"""
        raise NotImplementedError()

    def get_connector_parameters(self) -> Iterator[torch.Tensor]:
        raise NotImplementedError()

    def get_vit_parameters(self) -> Iterator[torch.Tensor]:
        raise NotImplementedError()

    def get_llm_parameters(self) -> Iterator[torch.Tensor]:
        raise NotImplementedError()

    def get_non_weight_decay_params(self) -> Iterator[torch.Tensor]:
        raise NotImplementedError()

    @property
    def device(self) -> torch.device:
        raise NotImplementedError()

    def num_params(self, include_embedding: bool = True) -> int:
        raise NotImplementedError()

    def forward(self, *args, **kwargs) -> OLMoOutput:
        raise NotImplementedError()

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
        is_distributed: bool=False,
    ) -> OLMoGenerateOutput:
        raise NotImplementedError()

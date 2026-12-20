import logging
from typing import Dict, Any, List, Optional, Tuple, Union

import numpy as np
import torch

from fodi import tokenizer
from fodi.preprocessing.preprocessor_utils import TensorSpec, VariablePaddingSpec
from fodi.preprocessing.text_preprocessor import SEC_NOISE_RESPONSE

log = logging.getLogger(__name__)

numpy_to_torch_dtype_dict = {
    np.dtype("bool"): torch.bool,
    np.dtype("uint8"): torch.uint8,
    np.dtype("int8"): torch.int8,
    np.dtype("int16"): torch.int16,
    np.dtype("int32"): torch.int32,
    np.dtype("int64"): torch.int64,
    np.dtype("float16"): torch.float16,
    np.dtype("float32"): torch.float32,
    np.dtype("float64"): torch.float64,
    np.dtype("complex64"): torch.complex64,
    np.dtype("complex128"): torch.complex128,
    np.bool: torch.bool,
    np.uint8: torch.uint8,
    np.int8: torch.int8,
    np.int16: torch.int16,
    np.int32: torch.int32,
    np.int64: torch.int64,
    np.float16: torch.float16,
    np.float32: torch.float32,
    np.float64: torch.float64,
    np.complex64: torch.complex64,
    np.complex128: torch.complex128,
}


def _collate(tensors, max_shape=None, dtype=None, pad=None, pad_value=-1, allow_truncate=True):
    batch_shape = np.stack([x.shape for x in tensors if x is not None], 0).max(0)
    if pad == "to_max":
        row_shape = np.array(max_shape)
        assert np.all(batch_shape[1:] <= row_shape[1:])
        if not allow_truncate:
            if batch_shape[0] > row_shape[0]:
                raise ValueError("Truncation weirdness")
            assert batch_shape[0] <= row_shape[0]
    elif pad is None:
        row_shape = batch_shape
    else:
        raise NotImplementedError(pad)

    # get the max per dim for all the dims in [1:] in tensor
    tensor = [x for x in tensors if x is not None][0]
    arr = np.full([len(tensors)] + row_shape.tolist(), pad_value,
                  dtype=dtype or tensor.dtype)
    for ix, tensor in enumerate(tensors):
        if tensor is not None:
            t = tensor[:row_shape[0]]
            slices = tuple(slice(None, dim) for dim in t.shape)
            arr[(ix,) + slices] = t
    return torch.from_numpy(arr)


def diffusion_loss_tokens(ex) -> np.ndarray:
    """The loss weights that make a truncated example worth training: under the diffusion
    layout those of the noised copies alone (the clean response carries weights too under
    `ar_diffusion`), otherwise all of them"""
    loss_masks = ex["loss_masks"]
    copies = ex["section_types"] >= SEC_NOISE_RESPONSE
    return loss_masks * copies if np.any(copies) else loss_masks


def drop_rows_cut_before_their_loss(batch: List[Dict[str, Any]], max_sequence_len: int,
                                    n_dropped: int) -> Tuple[List[Dict[str, Any]], int]:
    """The rows of `batch` that keep a loss token once cut at `max_sequence_len`, and the
    updated running count of dropped rows

    A conversation longer than the sequence length loses its tail: under the diffusion
    layout the noised copies, which carry all the loss. Such a row would train on nothing,
    so it is dropped and logged with the count (`n_dropped` is per collator, so per data
    worker). The caller decides what to do with a batch that lost every row.
    """
    kept = []
    for ex in batch:
        loss = diffusion_loss_tokens(ex)
        if np.any(loss != 0) and np.all(loss[:max_sequence_len] == 0):
            n_dropped += 1
            log.warning(
                f"Dropped a {len(loss)}-token example whose loss tokens start at position "
                f"{int(np.flatnonzero(loss)[0])}, beyond the {max_sequence_len}-token sequence "
                f"length ({n_dropped} dropped so far by this data worker)")
        else:
            kept.append(ex)
    return kept, n_dropped


class MMCollator:
    """Converts list of examples from our datasets into a tensor batch"""
    TEXT_KEYS = ["input_tokens", "target_tokens", "loss_masks", "subsegment_ids", "section_types", "position_ids"]
    # One dtype per key whatever example leads the batch: the preprocessor emits int32
    # section types for text-only examples and int64 for examples with images, int32
    # subsegment ids for multi-annotation examples and int64 otherwise, and the compiled
    # blocks guard on the dtype of every tensor they read (a recompile per variant)
    TEXT_KEY_DTYPES = {
        "input_tokens": np.int64, "target_tokens": np.int64, "loss_masks": np.float32,
        "subsegment_ids": np.int64, "section_types": np.int64, "position_ids": np.int64}

    def __init__(self, special_tokens,
                 shapes_to_pad_to: Optional[Dict[str, Union[VariablePaddingSpec, TensorSpec]]]=None,
                 pad=None, skip_padding=None):
        """
        :param max_text_len: truncate examples longer than this length
        :param pad: how to pad the tensors
        :param max_crops: max number of crops to use if padding to the max sequence length
        """
        if pad:
            assert shapes_to_pad_to is not None
        self.shapes_to_pad_to = shapes_to_pad_to
        self.pad = pad
        self.n_dropped = 0
        """Rows dropped by this collator because the cut at the sequence length left them
        no loss token (`drop_rows_cut_before_their_loss`)"""
        self._special_tokens = np.array([
            special_tokens[tokenizer.IM_END_TOKEN],
            special_tokens[tokenizer.IM_START_TOKEN],
            special_tokens[tokenizer.IM_COL_TOKEN],
            special_tokens[tokenizer.IMAGE_LOW_RES_TOKEN],
            special_tokens[tokenizer.IMAGE_PATCH_TOKEN],
        ])[None, :]

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        assert len(batch) > 0, "Given an empty batch"
        if self.pad is not None:
            max_sequence_len = self.shapes_to_pad_to["tokens"].shape[0]
            for ex in batch:
                if np.any(self._special_tokens == ex["input_tokens"][max_sequence_len:][:, None]):
                    raise ValueError("An image would have gotten truncated!")
            batch, self.n_dropped = drop_rows_cut_before_their_loss(
                batch, max_sequence_len, self.n_dropped)
            if not batch:
                raise ValueError(f"Every row of the batch has its loss tokens beyond the "
                                 f"{max_sequence_len}-token sequence length")
        else:
            max_sequence_len = None

        # Collate text fields
        out = {}

        # Copy so per-batch keys don't accumulate on the class-level list
        current_text_keys = list(self.TEXT_KEYS)
        for key in batch[0].keys():
            if key.startswith("token_label_"):
                current_text_keys.append(key)
        for key in current_text_keys:
            # If one example has subsegment_ids, all examples need it as well
            # Note it is okay if some batches have subsegment_ids and some (for different devices)
            # don't since it only used to modify the attention mask
            if key == "subsegment_ids":
                if any(key in ex for ex in batch):
                    for ex in batch:
                        if "subsegment_ids" not in ex:
                            ex["subsegment_ids"] = np.ones_like(ex["input_tokens"])
                else:
                    continue
            dtype = self.TEXT_KEY_DTYPES.get(key, batch[0][key].dtype)
            # Keys with per-token vectors (e.g. stored `token_label_*` columns) pad on the
            # token axis only
            row_shape = [max_sequence_len] + list(batch[0][key].shape[1:])
            out[key] = _collate([ex.get(key) for ex in batch], row_shape, dtype, pad=self.pad)

        # Collate any other fields
        for key, spec in self.shapes_to_pad_to.items():
            if key == "tokens":
                continue
            tensors = [ex.get(key) for ex in batch]
            if all(x is None for x in tensors):
                if self.pad is not None:
                    # Create an all-padding input, we might need this to make sure each device
                    # in a FSDP setup gets the same inputs
                    out[key] = torch.full(
                        [len(tensors)] + list(spec.shape), -1,
                        dtype=numpy_to_torch_dtype_dict[spec.dtype],
                        )
            else:
                if isinstance(spec, VariablePaddingSpec):
                    pad = None
                else:
                    pad = self.pad
                pad_value = 0 if spec.dtype == np.uint8 else -1
                out[key] = _collate([ex.get(key) for ex in batch], spec.shape,
                                    dtype=spec.dtype, pad=pad, pad_value=pad_value, allow_truncate=False)

        out["input_ids"] = out.pop("input_tokens")

        if "target_tokens" in out:
            out["labels"] = out.pop("target_tokens")
        
        out["metadata"] = [ex.get("metadata", {}) for ex in batch]

        # Maybe add worker state
        if "data_worker_state" in batch[0]:
            out["data_worker_state"] = [ex["data_worker_state"] for ex in batch]
        return out

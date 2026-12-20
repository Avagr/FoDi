"""Build `visual_loss` label stores: the per-token cross-entropy of every answer token under
the base autoregressive Molmo2 model, with the real image and with the image blurred down to
colour blobs (see docs/label_stores.md §5.1)

    # One GPU, one dataset
    python scripts/build_visual_loss_store.py --dataset chart_qa --checkpoint models/Molmo2-4B-SFT

    # Every GPU of the node, several datasets in one launch, packed sequences, stored under
    # the 8B variant of the source so a 4B store can live next to it
    torchrun --nproc-per-node=8 scripts/build_visual_loss_store.py \
        --dataset chart_qa,doc_qa,pixmo_cap_qa:validation --checkpoint models/Molmo2-8B --pack \
        --source visual_loss_8b

    # The same launch after a crash: complete parts are kept, only the rest is scored
    torchrun --nproc-per-node=8 scripts/build_visual_loss_store.py ... --resume

Every example is run twice through the model under teacher forcing, exactly as a training
run would tokenize it (`for_inference=False, is_training=True`, answer variants enumerated
over rng epochs): once as is, and once with every image replaced by a
Gaussian blur so wide that only colour blobs remain (`--blur_radius` at `--blur_ref_size`,
scaled with the image's geometric-mean side, so a 640x426 image gets radius 40 by default).
The two conditions share the rng, so their token layouts are identical and only the pixels
differ. Value `j` of an answer's `loss_full` / `loss_blur` column is the cross-entropy (nats)
of predicting answer token `j` given everything before it; -1 marks tokens that could not
be scored (an answer truncated by the sequence length, or a sequence skipped because its
image tokens would not fit).

Alignment rides the training tokenization path: the example is preprocessed with a stand-in
label store whose single column tags every token of a scored answer with `slot * 2**20 +
position` (`SlotLabels`), so after interleaving, truncation and packing each labelled batch
position still says which answer and which of its tokens it is.

Answer variants: an example whose rng epochs yield several answer texts (pixmo_cap
transcripts, VQA tie-breaks, multiple-choice relabelling) is scored in one message tree per
condition holding every conversation that carries a new answer, each with the prompt of its
epoch (`--no_merge_variants` scores every epoch on its own, as the older versions did). This
is exact: in a tree a branch attends only to the shared BOS + image prefix and to itself, so
the cross-entropy of an answer does not depend on which other branches share its sequence.
The blurred condition reuses the real one's tokenization and only recomputes the crops.

Attention: with `--attention flash` (the default on a GPU with flash-attn installed) the
model's attention rule (padding, causality, packing and tree subsegments, bidirectional image
blocks) is run as flash-attn varlen documents built per batch on the CPU
(`Molmo2.build_attn_plan`, `fodi/nn/varlen_attention.py`) instead of the dense `[B, S, S]`
bias, which no flash kernel accepts; `--attention dense` keeps the bias.

Batching: examples are enumerated in `--window` sized windows (in DataLoader workers,
`--num_workers`), their sequences optionally packed first-fit-decreasing into rows of
`--pack_seq_len` tokens (`--pack`, using the training packer's merge rules), and `--batch_size`
rows (or `--batch_tokens` padded tokens) go through one forward, while the next batch is
collated, planned and pinned in a background thread; the cross-entropy is computed in
`--ce_chunk` row chunks so the fp32 logits never exist all at once, and the ViT only encodes
the crops that are not collator padding. Results are written in parts of `--checkpoint_every`
examples (`<store>/parts/part-<start>-<end>`), so a crashed or killed run loses at most one
part and `--resume` picks up where it stopped; under `torchrun` (or several launches sharing
the store) every process claims the next part still to do (`part-...claim` files, exclusive
create on the shared FS) and rank 0 merges every part into the store at the end. Per-stage
wall-clock shares (waiting for workers, packing, batch preparation, forward, CE, scatter,
write) are logged every `--log_every` examples to show what bounds the run.
"""
import argparse
import collections
import contextlib
import copy
import dataclasses
import functools
import io
import json
import logging
import math
import os
import re
import shutil
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from os.path import abspath, join
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from PIL import Image, ImageFilter
from tqdm import tqdm

from fodi.data.answer_units import assistant_messages
from fodi.data.dynamic_packer import pack
from fodi.data.label_sources import get_label_source
from fodi.data.label_store import (
    ColumnSpec, LabelStoreWriter, default_label_store_root, digest_text, label_store_path,
    merge_label_stores, read_meta, store_exists)
from fodi.data.label_store_build import store_meta
from fodi.data.utils import make_random_state
from fodi.nn.varlen_attention import VarlenPlan, flash_varlen_available
from fodi.preprocessing.image_preprocessor import load_image
from fodi.preprocessing.multimodal_collator import MMCollator
from fodi.torch_util import get_global_rank, get_local_rank

log = logging.getLogger(__name__)

SOURCE = "visual_loss"
COND_FULL, COND_BLUR = 0, 1
COLUMN_OF_COND = {COND_FULL: "loss_full", COND_BLUR: "loss_blur"}

# The stand-in label column: `slot * SLOT_STRIDE + token position` (see `SlotLabels`)
SLOT_STRIDE = 1 << 20
UNIT_TOK = ColumnSpec("unit_tok", "int64")
UNIT_TOK_KEY = f"token_label_{UNIT_TOK.name}"

DEFAULT_BLUR_RADIUS = 40.0
DEFAULT_BLUR_REF_SIZE = (640, 426)


# ----------------------------------------------------------------------------- blur


def parse_size(text: str) -> Tuple[int, int]:
    """`"640x426"` -> `(640, 426)` (width, height)"""
    try:
        w, h = text.lower().split("x")
        w, h = int(w), int(h)
    except ValueError:
        raise ValueError(f"Expected WIDTHxHEIGHT, got {text!r}")
    if w <= 0 or h <= 0:
        raise ValueError(f"Image size must be positive, got {text!r}")
    return w, h


def blur_radius_for(width: int, height: int, radius: float = DEFAULT_BLUR_RADIUS,
                    ref_size: Tuple[int, int] = DEFAULT_BLUR_REF_SIZE) -> float:
    """The blur radius for a `width x height` image that covers the same fraction of the
    image as `radius` does on a `ref_size` image: scaled with the geometric-mean side, so
    it does not depend on the aspect ratio"""
    return radius * math.sqrt(width * height) / math.sqrt(ref_size[0] * ref_size[1])


def blur_image(image: np.ndarray, radius: float = DEFAULT_BLUR_RADIUS,
               ref_size: Tuple[int, int] = DEFAULT_BLUR_REF_SIZE) -> np.ndarray:
    """A copy of a uint8 HxWx3 image blurred down to colour blobs (PIL's Gaussian blur is a
    box-blur approximation whose cost barely depends on the radius)"""
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError(f"Expected a uint8 HxWx3 image, got {image.dtype} {image.shape}")
    h, w = image.shape[:2]
    r = blur_radius_for(w, h, radius, ref_size)
    out = np.array(Image.fromarray(image).filter(ImageFilter.GaussianBlur(radius=r)))
    assert out.shape == image.shape and out.dtype == np.uint8
    return out


def load_and_blur(item: dict, blur_fn: Callable[[np.ndarray], np.ndarray]) -> Tuple[dict, Optional[dict]]:
    """`(item_full, item_blur)`: the example with its images decoded to uint8 arrays (which
    `ExamplePreprocessor` passes through untouched) and a copy with every image blurred;
    `item_blur` is None for text-only examples"""
    if "video" in item:
        raise NotImplementedError("visual_loss stores are only built for image datasets")
    full, blur = dict(item), dict(item)
    has_image = False
    if "image" in item:
        has_image = True
        if isinstance(item["image"], (list, tuple)):
            arrays = [load_image(x) for x in item["image"]]
            full["image"] = arrays
            blur["image"] = [blur_fn(x) for x in arrays]
        else:
            array = load_image(item["image"])
            full["image"] = array
            blur["image"] = blur_fn(array)
    if "images" in item:
        has_image = True
        arrays = [load_image(x) for x in item["images"]]
        full["images"] = arrays
        blur["images"] = [blur_fn(x) for x in arrays]
    return full, (blur if has_image else None)


def disable_hf_image_decoding(dataset) -> List[str]:
    """Make the HF `datasets.Dataset`s a dataset wrapper holds return their image columns
    as `{"bytes", "path"}` dicts instead of decoded PIL images (`Image.decode_example` calls
    `image.load()`, so every replay epoch would decode the pixels); returns the
    `attribute.column` names that were switched. `lazy_images` turns the dicts back into
    lazily opened images, which only decode inside `load_image`."""
    try:
        import datasets
    except ImportError:
        return []
    switched = []
    for attr, value in list(vars(dataset).items()):
        if not isinstance(value, datasets.Dataset):
            continue
        for column, feature in value.features.items():
            if isinstance(feature, datasets.Image) and feature.decode:
                value = value.cast_column(column, datasets.Image(decode=False))
                switched.append(f"{attr}.{column}")
        setattr(dataset, attr, value)
    return switched


def lazy_image(value):
    """A `{"bytes", "path"}` image dict (an HF image column with decoding disabled) as a
    lazily opened PIL image or a path; anything else unchanged"""
    if isinstance(value, dict) and "bytes" in value and "path" in value:
        if value["bytes"] is not None:
            return Image.open(io.BytesIO(value["bytes"]))
        return value["path"]
    return value


def lazy_images(item: dict) -> dict:
    """`item` with every image dict of its `image` / `images` fields replaced by `lazy_image`"""
    item = dict(item)
    if "image" in item:
        if isinstance(item["image"], (list, tuple)):
            item["image"] = [lazy_image(x) for x in item["image"]]
        else:
            item["image"] = lazy_image(item["image"])
    if "images" in item:
        item["images"] = [lazy_image(x) for x in item["images"]]
    return item


# ----------------------------------------------------------------------------- alignment


class SlotLabels:
    """Stands in for `ExampleLabels` (`fodi/data/label_store.py`) inside the preprocessor

    Instead of stored values, every token of an answer that is to be scored gets
    `slot * SLOT_STRIDE + position`, so after tokenization, interleaving, truncation and
    packing each labelled position of the batch still says which answer and which of its
    tokens it is. Answers without a slot (already scored in an earlier epoch) get -1, like
    prompt and EOS tokens.
    """
    columns = [UNIT_TOK]

    def __init__(self, slot_by_digest: Dict[int, int]):
        self.slot_by_digest = dict(slot_by_digest)

    def lookup(self, text: str, token_ids: Sequence[int]) -> Dict[str, np.ndarray]:
        n = len(token_ids)
        if n >= SLOT_STRIDE:
            raise ValueError(f"An answer of {n} tokens exceeds the slot stride {SLOT_STRIDE}")
        slot = self.slot_by_digest.get(digest_text(text))
        if slot is None:
            return {UNIT_TOK.name: np.full(n, -1, dtype=np.int64)}
        return {UNIT_TOK.name: slot * SLOT_STRIDE + np.arange(n, dtype=np.int64)}


def score_mask_from_labels(unit_tok: torch.Tensor) -> torch.Tensor:
    """`[B, S]` bool: the positions whose next-token prediction is a labelled answer token

    The label channel is aligned with `input_ids`, and on the autoregressive path the token
    at input position `p` is the target of position `p - 1`, so position `p - 1` is scored.
    """
    mask = torch.zeros_like(unit_tok, dtype=torch.bool)
    mask[:, :-1] = unit_tok[:, 1:] >= 0
    return mask


def scatter_ce(unit_tok: np.ndarray, ce_row: np.ndarray, flat: np.ndarray,
               slot_offsets: np.ndarray) -> int:
    """Write the cross-entropy of every labelled token of one batch row into `flat` (the
    window's per-slot token values, -1 = unwritten); returns the number of tokens written

    The label at input position `p` marks the token predicted at position `p - 1`. The first
    occurrence wins when an answer text appears twice in one example (both share a slot).
    """
    positions = np.flatnonzero(unit_tok >= 0)
    positions = positions[positions > 0]
    if len(positions) == 0:
        return 0
    slots, toks = np.divmod(unit_tok[positions], SLOT_STRIDE)
    dest = slot_offsets[slots] + toks
    values = ce_row[positions - 1]
    if np.any(values < 0):
        raise RuntimeError("A labelled answer token was not scored")
    dest, first = np.unique(dest, return_index=True)
    values = values[first]
    unwritten = flat[dest] < 0
    flat[dest[unwritten]] = values[unwritten]
    return int(unwritten.sum())


def truncate_sequence(data: dict, seq_len: int, image_special_ids: np.ndarray) -> bool:
    """Cut a preprocessed sequence to `seq_len` tokens in place (the collator does not
    truncate when it pads to the batch max); False if an image token would be cut, in which
    case the sequence has to be skipped"""
    n = len(data["input_tokens"])
    if n <= seq_len:
        return True
    if np.any(np.isin(data["input_tokens"][seq_len:], image_special_ids)):
        return False
    for key in list(data):
        if key in MMCollator.TEXT_KEYS or key.startswith("token_label_"):
            data[key] = data[key][:seq_len]
    return True


def image_special_token_ids(tokenizer) -> np.ndarray:
    return np.array([
        tokenizer.image_end_token_id,
        tokenizer.image_start_token_id,
        tokenizer.image_col_token_id,
        tokenizer.image_patch_token_id,
        tokenizer.image_low_res_token_id,
    ])


# ----------------------------------------------------------------------------- enumeration


@dataclasses.dataclass
class UnitRec:
    """One answer of one example and the slots that score it (`None` blur slot for text-only
    examples, which reuse `loss_full`)"""
    text: str
    token_ids: np.ndarray
    slot_full: int
    slot_blur: Optional[int]


@dataclasses.dataclass
class Seq:
    """One preprocessed sequence to score: example `idx`, rng `epoch`, image condition"""
    idx: int
    epoch: int
    cond: int
    data: dict

    @property
    def n_tokens(self) -> int:
        return len(self.data["input_tokens"])

    @property
    def n_crops(self) -> int:
        return int(self.data["images"].shape[0]) if "images" in self.data else 0


def local_slot(unit_ix: int, cond: int) -> int:
    """Example-local slot of `(answer, condition)`; the driver offsets it per window"""
    return 2 * unit_ix + cond


def conversations(messages) -> List[List[str]]:
    """The conversations of a formatter output: one (a list of strings) or several (a
    message tree, a list of lists)"""
    if isinstance(messages[0], str):
        return [list(messages)]
    return [list(m) for m in messages]


def has_visual(item: dict) -> bool:
    return "image" in item or "images" in item


def is_single_image(item: dict) -> bool:
    """One decoded image or none: what the merged-variant path handles (image groups,
    `images` lists and videos take the per-epoch path)"""
    if "video" in item or "images" in item:
        return False
    return "image" not in item or not isinstance(item["image"], (list, tuple))


def preprocess_messages(preprocessor, messages, image: Optional[np.ndarray], rng, stored_labels) -> dict:
    """`ExamplePreprocessor.__call__` without the formatter: tokenize already formatted
    `messages` (one conversation, or a list of them for a message tree) with the decoded
    `image` (None for text) exactly as the training path does, labelling the answers
    through `stored_labels`"""
    return preprocessor.preprocessor(
        messages, image=image, rng=rng, is_training=preprocessor.is_training, stored_labels=stored_labels)


def blur_crops(preprocessor, blurred: np.ndarray, rng) -> np.ndarray:
    """The `images` array (patchified crops) of a blurred image from the image preprocessor
    alone: the tokens, pooling map and everything else of a sequence depend only on the
    image size, so the blurred condition reuses the real one's"""
    return preprocessor.preprocessor.image_preprocessor(blurred, is_training=preprocessor.is_training, rng=rng).images


def with_images(data: dict, images: np.ndarray, slot_shift: int) -> dict:
    """A copy of a preprocessed sequence with other crops and its slot labels shifted by
    `slot_shift` slots (every array is copied: `pack` mutates its inputs)"""
    if "images" not in data or data["images"].shape != images.shape:
        raise RuntimeError(f"The blurred crops have shape {images.shape}, the real ones "
                           f"{None if 'images' not in data else data['images'].shape}")
    out = {k: (v.copy() if isinstance(v, np.ndarray) else copy.copy(v)) for k, v in data.items()}
    out["images"] = images
    labels = out[UNIT_TOK_KEY]
    out[UNIT_TOK_KEY] = np.where(labels >= 0, labels + slot_shift * SLOT_STRIDE, labels)
    return out


def per_epoch_sequences(preprocessor, item: dict, new: Dict[int, str], units: Dict[int, UnitRec],
                        blur_fn, rng, idx: int, epoch: int, seq_len: Optional[int],
                        image_special_ids: np.ndarray) -> Tuple[List[Seq], int]:
    """`(sequences, skipped)` of one epoch preprocessed on its own: the example with its real
    images and with blurred ones, both labelled with the slots of the epoch's `new` answers
    (`rng`: the state right after the dataset's draws)"""
    item_full, item_blur = load_and_blur(item, blur_fn)
    conditions = [(COND_FULL, item_full)]
    if item_blur is not None:
        conditions.append((COND_BLUR, item_blur))
    epoch_seqs = []
    for cond, cond_item in conditions:
        cond_item["token_label_store"] = SlotLabels({
            d: (units[d].slot_full if cond == COND_FULL else units[d].slot_blur) for d in new})
        epoch_seqs.append(Seq(idx, epoch, cond, preprocessor(cond_item, copy.deepcopy(rng))))
    if len(epoch_seqs) == 2 and not np.array_equal(
            epoch_seqs[0].data["input_tokens"], epoch_seqs[1].data["input_tokens"]):
        raise RuntimeError(f"Example {idx}: blurring changed the token layout")
    fits = [seq_len is None or truncate_sequence(s.data, seq_len, image_special_ids) for s in epoch_seqs]
    if all(fits):
        return epoch_seqs, 0
    return [], len(epoch_seqs)


def merged_sequences(preprocessor, pending: List[Tuple[int, List[str]]], units: Dict[int, UnitRec],
                     image: Optional[np.ndarray], blurred: Optional[np.ndarray], rng, idx: int,
                     seq_len: Optional[int], image_special_ids: np.ndarray) -> Tuple[List[Seq], int, int]:
    """`(sequences, skipped, groups)`: the `pending` `(epoch, conversation)`s of an example
    scored as message trees, one per condition and group; a group that does not fit
    `seq_len` (or whose trailing conversations the text preprocessor dropped) is split in
    half until it does, a single conversation that does not fit is cut like anywhere else.
    `rng` is the state the image preprocessor would see in the first epoch."""
    labels = SlotLabels({d: u.slot_full for d, u in units.items()})

    def expected_slots(convs):
        return {units[d].slot_full for _, conv in convs for a in conv[1::2]
                for d in [digest_text(a)] if d in units}

    seqs: List[Seq] = []
    skipped = groups = 0
    queue = [list(pending)]
    while queue:
        convs = queue.pop(0)
        messages = convs[0][1] if len(convs) == 1 else [conv for _, conv in convs]
        data = preprocess_messages(preprocessor, messages, image, copy.deepcopy(rng), labels)
        labelled = data[UNIT_TOK_KEY]
        complete = expected_slots(convs) <= set((labelled[labelled >= 0] // SLOT_STRIDE).tolist())
        fits = seq_len is None or len(data["input_tokens"]) <= seq_len
        if not (complete and fits) and len(convs) > 1:
            mid = len(convs) // 2
            queue[:0] = [convs[:mid], convs[mid:]]
            continue
        groups += 1
        epoch = convs[0][0]
        pair = [Seq(idx, epoch, COND_FULL, data)]
        if blurred is not None:
            pair.append(Seq(idx, epoch, COND_BLUR, with_images(
                data, blur_crops(preprocessor, blurred, copy.deepcopy(rng)), slot_shift=COND_BLUR)))
        if all(seq_len is None or truncate_sequence(s.data, seq_len, image_special_ids) for s in pair):
            seqs.extend(pair)
        else:
            skipped += len(pair)
    return seqs, skipped, groups


def enumerate_example(
        dataset, preprocessor, idx: int, epochs: int, patience: int,
        blur_fn: Callable[[np.ndarray], np.ndarray], seq_len: Optional[int],
        image_special_ids: np.ndarray, merge_variants: bool = True,
) -> Tuple[List[UnitRec], List[Seq], Dict[str, int]]:
    """Every distinct answer of example `idx` (enumerated over rng epochs) and the
    sequences that score them, with the real and with blurred images

    With `merge_variants`, every conversation that brings a new answer is collected over the
    epochs (with the prompt of its epoch) and the example is scored as one message tree per
    condition (`merged_sequences`), decoding and encoding its image once; otherwise, and for
    image groups, `images` lists and videos, every epoch with a new answer is preprocessed
    on its own (`per_epoch_sequences`). Answers are labelled with the example-local slots
    of their first occurrence.
    """
    if epochs < 1:
        raise ValueError("epochs must be >= 1")
    units: Dict[int, UnitRec] = {}
    seqs: List[Seq] = []
    stats = dict(skipped_seqs=0, merged_groups=0)
    tokenizer = preprocessor.tokenizer
    stale = 0
    pending: List[Tuple[int, List[str]]] = []
    first: Optional[Tuple[dict, Any]] = None  # item and post-formatter rng of the first productive epoch
    for epoch in range(epochs):
        rng = make_random_state(idx, epoch)
        item = lazy_images(dataset.get(idx, rng))
        # Every consumer gets the rng state right after the dataset's draws, so the text
        # replay, the full and the blurred preprocessing see identical prompt/crop draws
        fmt_rng = copy.deepcopy(rng)
        messages = preprocessor.format_text(item, fmt_rng)
        convs = conversations(messages)
        if len(convs) > 1:
            fmt_rng.shuffle(list(range(len(convs))))  # `ExamplePreprocessor` shuffles the conversations
        new: Dict[int, str] = {}
        for text in assistant_messages(messages):
            digest = digest_text(text)
            if digest not in units and digest not in new:
                new[digest] = text
        stale = 0 if new else stale + 1
        if new:
            for digest, text in new.items():
                unit_ix = len(units)
                units[digest] = UnitRec(
                    text, np.asarray(tokenizer.encode(text), dtype=np.int32),
                    slot_full=local_slot(unit_ix, COND_FULL),
                    slot_blur=local_slot(unit_ix, COND_BLUR) if has_visual(item) else None)
            if merge_variants and is_single_image(item):
                if first is None:
                    first = (item, fmt_rng)
                for conv in convs:
                    if any(digest_text(a) in new for a in conv[1::2]):
                        pending.append((epoch, conv))
            else:
                epoch_seqs, skipped = per_epoch_sequences(
                    preprocessor, item, new, units, blur_fn, rng, idx, epoch, seq_len, image_special_ids)
                seqs.extend(epoch_seqs)
                stats["skipped_seqs"] += skipped
        if stale >= patience:
            break
    if pending:
        item_full, item_blur = load_and_blur(first[0], blur_fn)
        group_seqs, skipped, groups = merged_sequences(
            preprocessor, pending, units, item_full.get("image"),
            None if item_blur is None else item_blur["image"], first[1], idx, seq_len, image_special_ids)
        seqs.extend(group_seqs)
        stats["skipped_seqs"] += skipped
        stats["merged_groups"] += groups
    return list(units.values()), seqs, stats


ON_ERROR_POLICIES = ("skip", "raise")

# Failures get a full traceback the first few times per process, one line afterwards
_FAILURE_TRACEBACKS = 3
_failures_logged = 0


def _log_failure(idx: int, exc: BaseException):
    global _failures_logged
    _failures_logged += 1
    log.warning(f"Example {idx} failed and is stored without answers: {exc!r}",
                exc_info=_failures_logged <= _FAILURE_TRACEBACKS)


class _EnumerationDataset(torch.utils.data.Dataset):
    """`enumerate_example` over an index range, so DataLoader workers do the decoding,
    blurring and preprocessing

    With `on_error="skip"` an example whose loading, decoding (corrupt or truncated image
    files, bad EXIF blocks, ...) or preprocessing raises is logged, counted and stored with
    no answers, so its tokens get the fill value at training time like any answer without
    a stored unit; `"raise"` propagates the error.
    """

    def __init__(self, dataset, preprocessor, indices: Sequence[int], epochs: int, patience: int,
                 blur_fn, seq_len: Optional[int], image_special_ids: np.ndarray,
                 on_error: str = "skip", merge_variants: bool = True):
        if on_error not in ON_ERROR_POLICIES:
            raise ValueError(f"on_error must be one of {ON_ERROR_POLICIES}, got {on_error!r}")
        self.dataset = dataset
        self.preprocessor = preprocessor
        self.indices = list(indices)
        self.epochs = epochs
        self.patience = patience
        self.blur_fn = blur_fn
        self.seq_len = seq_len
        self.image_special_ids = image_special_ids
        self.on_error = on_error
        self.merge_variants = merge_variants

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]
        try:
            units, seqs, stats = enumerate_example(
                self.dataset, self.preprocessor, idx, self.epochs, self.patience, self.blur_fn,
                self.seq_len, self.image_special_ids, merge_variants=self.merge_variants)
        except Exception as e:
            if self.on_error == "raise":
                e.add_note(f"While enumerating example {idx}")
                raise
            _log_failure(idx, e)
            return idx, [], [], dict(skipped_seqs=0, merged_groups=0, failed=1)
        stats["failed"] = 0
        return idx, units, seqs, stats


def _identity(x):
    return x


def _worker_init(worker_id: int, torch_threads: int = 1):
    # torch caps DataLoader workers at one intra-op thread; the torchvision resize of large
    # images is the hottest CPU step, so this is the knob when the workers are the bottleneck
    torch.set_num_threads(max(1, torch_threads))


def iter_examples(dataset, preprocessor, indices: Sequence[int], epochs: int, patience: int,
                  blur_fn, seq_len: Optional[int], image_special_ids: np.ndarray,
                  num_workers: int = 0, prefetch_examples: int = 0, on_error: str = "skip",
                  worker_threads: int = 1, merge_variants: bool = True,
                  ) -> Iterator[Tuple[int, List[UnitRec], List[Seq], Dict[str, int]]]:
    """`(idx, units, seqs, stats)` for `indices`, in order

    `prefetch_examples` is how far the workers run ahead of the consumer (two windows are
    kept in flight, so the next window is ready while the GPU scores the current one).
    """
    ds = _EnumerationDataset(dataset, preprocessor, indices, epochs, patience, blur_fn, seq_len,
                             image_special_ids, on_error=on_error, merge_variants=merge_variants)
    if num_workers <= 0:
        for i in range(len(ds)):
            yield ds[i]
    else:
        # Forked workers inherit the dataset and preprocessor instead of unpickling them;
        # they never touch CUDA, so forking after the model was loaded is fine
        import multiprocessing
        context = "fork" if "fork" in multiprocessing.get_all_start_methods() else None
        prefetch_factor = max(2, -(-2 * prefetch_examples // num_workers))
        loader = torch.utils.data.DataLoader(
            ds, batch_size=None, num_workers=num_workers, collate_fn=_identity,
            multiprocessing_context=context, prefetch_factor=prefetch_factor,
            worker_init_fn=functools.partial(_worker_init, torch_threads=worker_threads))
        yield from loader


# ----------------------------------------------------------------------------- packing / batching


class SlotTable:
    """The window-global slots: one per (answer, condition) of every example of the window,
    holding the answer's token count; `flat()` is the per-token value buffer they index"""

    def __init__(self):
        self.sizes: List[int] = []
        self._offsets: Optional[np.ndarray] = None

    def register(self, units: List[UnitRec]) -> int:
        """Add an example's local slots (`2 * unit + cond`, both conditions); returns the
        base to add to its local slot ids"""
        base = len(self.sizes)
        for unit in units:
            self.sizes.extend([len(unit.token_ids)] * 2)
        self._offsets = None
        return base

    @property
    def offsets(self) -> np.ndarray:
        if self._offsets is None:
            self._offsets = np.concatenate([[0], np.cumsum(self.sizes)]).astype(np.int64)
        return self._offsets

    def flat(self) -> np.ndarray:
        return np.full(int(self.offsets[-1]), -1, dtype=np.float32)

    def values(self, flat: np.ndarray, slot: int) -> np.ndarray:
        return flat[self.offsets[slot]:self.offsets[slot + 1]].copy()


def offset_slots(data: dict, base: int):
    """Turn the example-local slot ids of a sequence's label channel into window-global ones"""
    labels = data[UNIT_TOK_KEY]
    data[UNIT_TOK_KEY] = np.where(labels >= 0, labels + base * SLOT_STRIDE, labels)


def first_fit_decreasing(seqs: List[Seq], max_tokens: int, max_crops: Optional[int]) -> List[List[Seq]]:
    """Bin sequences by token and crop budget (a sequence that exceeds a budget on its own
    gets its own bin)"""
    bins: List[List[Seq]] = []
    tokens_left: List[int] = []
    crops_left: List[int] = []
    for seq in sorted(seqs, key=lambda s: s.n_tokens, reverse=True):
        for b in range(len(bins)):
            if seq.n_tokens <= tokens_left[b] and (max_crops is None or seq.n_crops <= crops_left[b]):
                bins[b].append(seq)
                tokens_left[b] -= seq.n_tokens
                crops_left[b] -= seq.n_crops
                break
        else:
            bins.append([seq])
            tokens_left.append(max_tokens - seq.n_tokens)
            crops_left.append((max_crops or 0) - seq.n_crops)
    return bins


def build_rows(seqs: List[Seq], do_pack: bool, pack_seq_len: Optional[int],
               pack_max_crops: Optional[int]) -> List[dict]:
    """Batch rows for `seqs`: packed bins or one sequence per row (longest first, so rows of
    similar length, in particular both conditions of an example, share a forward). Rows
    always go through the training packer, which also settles `subsegment_ids`."""
    if do_pack:
        if not pack_seq_len:
            raise ValueError("Packing needs --pack_seq_len or --seq_len")
        bins = first_fit_decreasing(seqs, pack_seq_len, pack_max_crops)
    else:
        bins = [[s] for s in sorted(seqs, key=lambda s: s.n_tokens, reverse=True)]
    # `pack` mutates its inputs, which is fine: a sequence is packed exactly once
    return [pack(*[s.data for s in b]) for b in bins]


def _chunks(items: List[Any], size: int) -> Iterator[List[Any]]:
    for i in range(0, len(items), size):
        yield items[i:i + size]


def make_batches(rows: List[dict], batch_size: int, batch_tokens: int = 0) -> List[List[dict]]:
    """Rows per forward: `batch_size` rows, or as many as fit `batch_tokens` padded tokens
    (rows x longest row; a longer row gets a batch of its own). Rows arrive longest first."""
    if batch_tokens <= 0:
        return list(_chunks(rows, batch_size))
    batches: List[List[dict]] = []
    current: List[dict] = []
    longest = 0
    for row in rows:
        n = len(row["input_tokens"])
        if current and (len(current) + 1) * max(longest, n) > batch_tokens:
            batches.append(current)
            current, longest = [], 0
        current.append(row)
        longest = max(longest, n)
    if current:
        batches.append(current)
    return batches


def _windows(it: Iterable[Any], size: int, timers: Optional["Timers"] = None) -> Iterator[List[Any]]:
    """`size`-sized lists of `it`; the time spent waiting for the next item is `wait`"""
    buf = []
    it = iter(it)
    while True:
        t = time.perf_counter()
        try:
            x = next(it)
        except StopIteration:
            break
        finally:
            if timers is not None:
                timers.add("wait", time.perf_counter() - t)
        buf.append(x)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf


# ----------------------------------------------------------------------------- model


def build_config(checkpoint: str):
    """The model config of `launch_scripts/sft.py` (the formatter settings a training run
    looks answers up with)"""
    from launch_scripts.sft import get_model
    return get_model(checkpoint)


def load_model(cfg, checkpoint: str, device: torch.device, dtype: str = "bf16") -> torch.nn.Module:
    """The base autoregressive model on `device`, single process, no FSDP"""
    from fodi.train.checkpointer import MODEL_FILENAME, is_unsharded_checkoint, load_model_state
    if getattr(cfg.mm_preprocessor, "diffusion_config", None) is not None:
        raise ValueError("visual_loss stores are built with the base autoregressive model, "
                         "but the checkpoint config has a diffusion_config")
    with torch.device("meta"):
        model = cfg.build_model()
    if dtype == "bf16":
        # Cast on the meta device (free), so `to_empty` allocates bf16 weights directly and
        # the fp32 checkpoint is cast while it is copied in: the peak is the bf16 model, not
        # an fp32 copy that would otherwise stay reserved in the caching allocator
        model.to(torch.bfloat16)
    elif dtype != "fp32":
        raise ValueError(dtype)
    model.to_empty(device=device)
    t0 = time.perf_counter()
    if is_unsharded_checkoint(checkpoint):
        # Not `load_model_state`: its unsharded path broadcasts from rank 0 and needs a
        # process group; the saved dict is the plain module state dict
        path = join(checkpoint, MODEL_FILENAME)
        try:
            state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        except Exception:
            state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        del state
    else:
        load_model_state(checkpoint, model)
    log.info(f"Loaded weights from {checkpoint} in {time.perf_counter() - t0:.1f}s")
    model.eval()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model


def build_preprocessor_and_collator(cfg, seq_len: Optional[int]):
    preprocessor = cfg.build_preprocessor(for_inference=False, is_training=True, max_seq_len=seq_len)
    shapes = preprocessor.get_output_shapes()  # slow (dummy huge images), computed once
    collator = cfg.build_collator(shapes, None)
    return preprocessor, collator, shapes


def to_device(obj, device: torch.device):
    """Tensors (asynchronously, from pinned memory), plans, lists and dicts of them"""
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, VarlenPlan):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_device(v, device) for v in obj)
    return obj


def pin_memory(obj):
    if isinstance(obj, torch.Tensor):
        return obj.pin_memory()
    if isinstance(obj, dict):
        return {k: pin_memory(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(pin_memory(v) for v in obj)
    return obj


def chunked_cross_entropy(logits: torch.Tensor, labels: torch.Tensor, chunk: int) -> torch.Tensor:
    """Per-row cross-entropy of `[N, V]` logits in fp32, `chunk` rows at a time (the same
    kernel per row as in one go, without an fp32 copy of every logit at once)"""
    n = logits.shape[0]
    if chunk <= 0 or chunk >= n:
        return F.cross_entropy(logits.float(), labels, reduction="none")
    return torch.cat([F.cross_entropy(logits[i:i + chunk].float(), labels[i:i + chunk], reduction="none")
                      for i in range(0, n, chunk)])


def prepare_batch(model, collator, rows: List[dict], opts: "Options", device: torch.device) -> dict:
    """The CPU side of one forward (run in a background thread): collate `rows`, the score
    mask and labels, the varlen attention plan (`opts.attention == "flash"`), the crop
    mask of the ViT, and pinned copies of everything when the model is on a GPU"""
    t0 = time.perf_counter()
    num_crops = [int(row["images"].shape[0]) if "images" in row else 0 for row in rows]
    batch = collator(rows)
    mask = score_mask_from_labels(batch[UNIT_TOK_KEY])
    prepared = dict(mask=mask, inputs=None, labels=None)
    if bool(mask.any()):
        inputs = {k: v for k, v in batch.items()
                  if k not in ("labels", "loss_masks", "metadata", UNIT_TOK_KEY)}
        if opts.attention == "flash":
            inputs["attn_plan"] = model.build_attn_plan(batch["input_ids"], batch.get("subsegment_ids"))
        if opts.crop_mask and "images" in inputs:
            n_crops = inputs["images"].shape[1]
            if min(num_crops) < n_crops:
                inputs["crop_mask"] = torch.arange(n_crops)[None, :] < torch.tensor(num_crops)[:, None]
        labels = batch["labels"].view(-1)[mask.view(-1)].long()
        if device.type == "cuda":
            inputs, labels, mask = pin_memory(inputs), labels.pin_memory(), mask.pin_memory()
        prepared.update(inputs=inputs, labels=labels, mask=mask)
    prepared["seconds"] = time.perf_counter() - t0
    return prepared


def score_prepared(model, prepared: dict, device: torch.device, autocast_dtype: Optional[torch.dtype],
                   ce_chunk: int = 0, timers: Optional["Timers"] = None) -> List[np.ndarray]:
    """One forward over a prepared batch; per row the `[S]` cross-entropy at every scored
    position (-1 elsewhere), scored positions being those whose next token is labelled"""
    mask = prepared["mask"]
    ce_full = torch.full(mask.shape, -1.0, dtype=torch.float32)
    if prepared["inputs"] is not None:
        timers = timers or Timers()
        with timers.time("forward"):
            inputs = to_device(prepared["inputs"], device)
            with torch.inference_mode(), torch.autocast(
                    device_type=device.type, dtype=autocast_dtype or torch.bfloat16,
                    enabled=autocast_dtype is not None):
                out = model(**inputs, response_mask=mask.to(device, non_blocking=True),
                            response_logits_only=True)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
        with timers.time("ce"), torch.inference_mode():
            # `[N, V]` in the row-major order of the mask, like the trainer's loss
            logits = out.logits.view(-1, out.logits.shape[-1])
            ce = chunked_cross_entropy(logits, prepared["labels"].to(device, non_blocking=True), ce_chunk)
            ce_full[mask] = ce.float().cpu()
    return [ce_full[i].numpy() for i in range(mask.shape[0])]


def score_rows(model, collator, rows: List[dict], device: torch.device,
               autocast_dtype: Optional[torch.dtype], opts: Optional["Options"] = None) -> List[np.ndarray]:
    """`prepare_batch` + `score_prepared` in one go"""
    opts = opts or Options()
    return score_prepared(model, prepare_batch(model, collator, rows, opts, device), device, autocast_dtype,
                          opts.ce_chunk)


# ----------------------------------------------------------------------------- driver


class Timers:
    """Wall-clock accumulators per pipeline stage"""
    STAGES = ("wait", "pack", "prep", "forward", "ce", "scatter", "write")

    def __init__(self):
        self.seconds: Dict[str, float] = collections.defaultdict(float)

    def add(self, name: str, seconds: float):
        self.seconds[name] += seconds

    @contextlib.contextmanager
    def time(self, name: str):
        t = time.perf_counter()
        try:
            yield
        finally:
            self.add(name, time.perf_counter() - t)

    def summary(self) -> str:
        total = max(sum(self.seconds.values()), 1e-9)
        names = [s for s in self.STAGES if s in self.seconds] + sorted(set(self.seconds) - set(self.STAGES))
        return " ".join(f"{name} {self.seconds[name] / total:.0%}" for name in names)


@dataclasses.dataclass
class Options:
    epochs: int = 8
    patience: int = 3
    seq_len: Optional[int] = 8192
    window: int = 32
    """Examples enumerated, packed and scored together"""
    batch_size: int = 8
    """Rows per forward (when `batch_tokens` is 0)"""
    batch_tokens: int = 0
    """Padded tokens per forward (rows x longest row); 0 = `batch_size` rows"""
    pack: bool = False
    pack_seq_len: Optional[int] = None
    """Tokens per packed row (default: `seq_len`)"""
    pack_max_crops: Optional[int] = None
    """Crops per packed row (default: the preprocessor's per-example maximum)"""
    num_workers: int = 0
    worker_threads: int = 1
    """torch threads per DataLoader worker (the torchvision resize runs on the CPU)"""
    on_error: str = "skip"
    """`skip`: store failed examples (undecodable images, ...) without answers; `raise`"""
    checkpoint_every: int = 2000
    """Examples per part: the unit of checkpointing and resuming"""
    resume: bool = False
    """Reuse the complete parts of an earlier run of the same configuration"""
    log_every: int = 100
    progress: bool = False
    """A tqdm bar per dataset (rank 0 only under torchrun)"""
    attention: str = "dense"
    """`flash`: the model's attention rule as flash-attn varlen documents built per batch
    (`Molmo2.build_attn_plan`); `dense`: the model's own `[B, S, S]` bias"""
    merge_variants: bool = True
    """Score every answer variant of an example in one message tree per condition"""
    crop_mask: bool = True
    """Tell the ViT which crops are collator padding, so it does not encode them"""
    ce_chunk: int = 4096
    """Rows of logits whose fp32 cross-entropy is computed at a time"""


# ----------------------------------------------------------------------------- parts

PARTS_DIR = "parts"
PART_RE = re.compile(r"^part-(\d+)-(\d+)$")
MARKER_FILE = "in_progress.json"

# Meta fields a part must share with the current run to be reused by `--resume` (the
# values they determine); `pack`/`pack_seq_len` are left out as packing does not change them
RESUME_KEYS = ("source", "dataset", "split", "checkpoint", "model_config", "dtype",
               "seq_len", "epochs", "patience", "blur_radius", "blur_ref_size", "tokenizer",
               "message_format", "always_start_with_space")


@dataclasses.dataclass(frozen=True, order=True)
class Part:
    """A contiguous index range of a dataset, stored as one small label store"""
    start: int
    end: int
    path: str

    @property
    def n(self) -> int:
        return self.end - self.start

    @property
    def indices(self) -> range:
        return range(self.start, self.end)

    @property
    def name(self) -> str:
        return os.path.basename(self.path)


def parts_dir(out_path: str) -> str:
    return join(out_path, PARTS_DIR)


def part_path(out_path: str, start: int, end: int) -> str:
    return join(parts_dir(out_path), f"part-{start:08d}-{end:08d}")


def discover_parts(out_path: str) -> List[Part]:
    """The part directories under `out_path`, by their index range (taken from the name, so a
    complete store of any earlier run can be adopted by moving it to `parts/part-<start>-<end>`)"""
    root = parts_dir(out_path)
    if not os.path.isdir(root):
        return []
    parts = []
    for entry in os.listdir(root):
        m = PART_RE.match(entry)
        if m and os.path.isdir(join(root, entry)):
            parts.append(Part(int(m.group(1)), int(m.group(2)), join(root, entry)))
    return sorted(parts)


def part_problem(part: Part, expected_meta: Dict[str, Any]) -> Optional[str]:
    """Why `part` cannot be used as is (None when it is complete and matches the run)"""
    if not store_exists(part.path):
        return "no meta.json (incomplete)"
    try:
        meta = read_meta(part.path)
    except Exception as e:
        return f"unreadable meta.json ({e})"
    if meta.get("num_examples") != part.n:
        return f"{meta.get('num_examples')} examples, expected {part.n}"
    for key in RESUME_KEYS:
        if meta.get(key) != expected_meta.get(key):
            return f"{key}={meta.get(key)!r}, this run has {expected_meta.get(key)!r}"
    for file in ["example_offsets.npy", "unit_digests.npy", "token_offsets.npy", "token_ids.npy"]:
        if not os.path.exists(join(part.path, file)):
            return f"missing {file}"
    return None


def plan_parts(out_path: str, n: int, checkpoint_every: int, expected_meta: Dict[str, Any],
               resume: bool) -> Tuple[List[Part], List[Part]]:
    """`(reused, todo)`: the complete parts of an earlier run that cover part of `[0, n)` and
    match this run (only with `resume`), and the parts that tile the rest in chunks of
    `checkpoint_every`. Deterministic, so every rank plans the same parts."""
    if checkpoint_every <= 0:
        raise ValueError("checkpoint_every must be positive")
    reused: List[Part] = []
    if resume:
        cursor = 0
        for part in discover_parts(out_path):
            if part.start >= part.end or part.end > n:
                log.info(f"Ignoring {part.name}: outside [0, {n})")
                continue
            if part.start < cursor:
                log.info(f"Ignoring {part.name}: overlaps an earlier part")
                continue
            problem = part_problem(part, expected_meta)
            if problem:
                log.info(f"Not reusing {part.name}: {problem}")
                continue
            reused.append(part)
            cursor = part.end
    todo: List[Part] = []
    cursor = 0
    for boundary in [p.start for p in reused] + [n]:
        for start in range(cursor, boundary, checkpoint_every):
            end = min(start + checkpoint_every, boundary)
            todo.append(Part(start, end, part_path(out_path, start, end)))
        cursor = boundary if not reused or boundary == n else next(p.end for p in reused if p.start == boundary)
    return reused, todo


def merge_parts(out_path: str, parts: List[Part], expected_meta: Dict[str, Any], n: int):
    """Merge the parts tiling `[0, n)` into the store at `out_path` and remove them; raises
    (touching nothing) when any part is missing or incomplete"""
    parts = sorted(parts)
    problems = []
    cursor = 0
    for part in parts:
        if part.start != cursor:
            problems.append(f"gap [{cursor}, {part.start})")
        problem = part_problem(part, expected_meta)
        if problem:
            problems.append(f"{part.name}: {problem}")
        cursor = part.end
    if cursor != n:
        problems.append(f"gap [{cursor}, {n})")
    if problems:
        raise RuntimeError(
            f"Cannot merge {out_path}: {len(problems)} problem(s), the parts are left in place "
            f"(re-run with --resume to score the missing ones): " + "; ".join(problems[:20])
            + (" ..." if len(problems) > 20 else ""))
    if not parts:
        LabelStoreWriter(out_path, get_label_source(SOURCE).columns, meta=expected_meta).close()
    else:
        merge_label_stores([p.path for p in parts], out_path, remove_shards=True)
    root = parts_dir(out_path)
    if os.path.isdir(root):
        leftovers = os.listdir(root)
        if leftovers:
            log.warning(f"{root} still holds {leftovers[:5]}{'...' if len(leftovers) > 5 else ''} "
                        f"(ignored parts of other runs), remove it by hand")
        else:
            os.rmdir(root)
    marker = join(out_path, MARKER_FILE)
    if os.path.exists(marker):
        os.remove(marker)


CLAIM_SUFFIX = ".claim"
PROGRESS_PREFIX = "progress-"


def claim_part(part: Part, rank: int = 0) -> bool:
    """Take `part` for this process: a `.claim` directory next to it (`mkdir` is atomic on
    every POSIX and network file system, unlike exclusive file creation on some FUSE
    mounts), so any number of processes can work through the same list of parts; False
    when another process holds it"""
    claim = part.path + CLAIM_SUFFIX
    os.makedirs(os.path.dirname(part.path), exist_ok=True)
    try:
        os.mkdir(claim)
    except FileExistsError:
        return False
    with open(join(claim, "owner.json"), "w") as f:
        json.dump(dict(rank=rank, host=socket.gethostname(), pid=os.getpid(),
                       started=datetime.now(timezone.utc).isoformat(timespec="seconds")), f)
    return True


def release_part(part: Part):
    shutil.rmtree(part.path + CLAIM_SUFFIX, ignore_errors=True)


def part_order(todo: List[Part], rank: int, world_size: int) -> Tuple[List[Part], int]:
    """`(parts, own)`: the order in which `rank` walks the parts still to do, its round-robin
    share first (no two processes start on the same part) and the other processes' parts
    after that, to steal what is left once its own are done; `own` is the size of the share"""
    mine = todo[rank::world_size]
    others = [p for i, p in enumerate(todo) if i % world_size != rank]
    return mine + others, len(mine)


def clear_claims(out_path: str) -> int:
    """Remove the claim files (and the progress files, see `GlobalProgress`) of an earlier
    run, done once before any process of a new run claims parts; returns the number of
    claims removed"""
    root = parts_dir(out_path)
    if not os.path.isdir(root):
        return 0
    stale = [f for f in os.listdir(root) if f.endswith(CLAIM_SUFFIX)]
    for f in stale:
        path = join(root, f)
        if os.path.isdir(path):
            shutil.rmtree(path, ignore_errors=True)
        else:
            os.remove(path)  # a claim file of the first version
    for f in os.listdir(root):
        if f.startswith(PROGRESS_PREFIX):
            os.remove(join(root, f))
    return len(stale)


class GlobalProgress:
    """The progress of every process of a run over one dataset, through one small file per
    process in the parts directory (`progress-<rank>.json`, rewritten after every window),
    so rank 0's bar can count the examples all processes scored against the dataset"""

    def __init__(self, out_path: str, rank: int, world_size: int):
        self.root = parts_dir(out_path)
        self.rank = rank
        self.world_size = world_size

    def path(self, rank: int) -> str:
        return join(self.root, f"{PROGRESS_PREFIX}{rank:05d}.json")

    def publish(self, examples: int):
        os.makedirs(self.root, exist_ok=True)
        tmp = self.path(self.rank) + ".tmp"
        with open(tmp, "w") as f:
            json.dump(dict(examples=int(examples), updated=time.time()), f)
        os.replace(tmp, self.path(self.rank))  # atomic, so readers never see a partial file

    def total_done(self) -> int:
        done = 0
        for rank in range(self.world_size):
            try:
                with open(self.path(rank)) as f:
                    done += int(json.load(f)["examples"])
            except (OSError, ValueError, KeyError):
                pass
        return done

    def remove_all(self):
        if not os.path.isdir(self.root):
            return
        for entry in os.listdir(self.root):
            if entry.startswith(PROGRESS_PREFIX):
                os.remove(join(self.root, entry))


def write_marker(out_path: str, world_size: int):
    """Record that a run is writing into `out_path` (removed by a successful merge)"""
    os.makedirs(out_path, exist_ok=True)
    with open(join(out_path, MARKER_FILE), "w") as f:
        json.dump(dict(host=socket.gethostname(), pid=os.getpid(),
                       started=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                       world_size=world_size, argv=sys.argv), f, indent=2)


def read_marker(out_path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(join(out_path, MARKER_FILE)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def prepare_output_dir(out_path: str, n: int, expected_meta: Dict[str, Any], overwrite: bool,
                       resume: bool, is_writer: bool) -> str:
    """What to do about `out_path` before scoring: `"skip"` (a finished store of this run's
    settings, resuming) or `"proceed"`. Removes an existing directory under `overwrite`;
    refuses a non-empty directory otherwise unless `resume`. Only the writer rank changes
    anything on disk."""
    if overwrite and resume:
        raise ValueError("--overwrite and --resume exclude each other")
    if not (os.path.isdir(out_path) and os.listdir(out_path)):
        return "proceed"
    if overwrite:
        if is_writer:
            shutil.rmtree(out_path)
        return "proceed"
    if resume:
        if store_exists(out_path):
            problem = part_problem(Part(0, n, out_path), expected_meta)
            if problem is None:
                log.info(f"{out_path} is complete, skipping")
                return "skip"
            log.warning(f"{out_path} holds a finished store that does not match this run "
                        f"({problem}); it is rebuilt from the parts")
        marker = read_marker(out_path)
        if marker:
            log.warning(f"{out_path}: a run started {marker.get('started')} on {marker.get('host')} "
                        f"(pid {marker.get('pid')}, {marker.get('world_size')} process(es)) has "
                        f"not finished; make sure it is dead before resuming")
        return "proceed"
    raise ValueError(
        f"{out_path} is not empty (a finished store, or the parts of an earlier run); pass "
        f"--resume to reuse its complete parts or --overwrite to discard it")


# ----------------------------------------------------------------------------- driver


def run(dataset, preprocessor, collator, model, device: torch.device,
        autocast_dtype: Optional[torch.dtype], parts: List[Part], opts: Options,
        meta: Dict[str, Any], blur_fn, name: str = "",
        claim: Optional[Callable[[Part], bool]] = None,
        expected_parts: Optional[int] = None,
        global_progress: Optional[GlobalProgress] = None) -> Dict[str, Any]:
    """Score every example of `parts` (in order, those that `claim` grants when given) and
    write each part's store

    The progress bar covers this process's share: `expected_parts` (default: all) sizes it,
    it grows if the process claims more and shrinks to what it scored at the end. With
    `global_progress` it covers every process instead: all of `parts`, advanced by the
    example counts the processes publish after every window.
    """
    source = get_label_source(SOURCE)
    image_special_ids = image_special_token_ids(preprocessor.tokenizer)
    stats: Dict[str, Any] = dict(
        examples=0, units=0, tokens=0, unscored_full=0, unscored_blur=0, skipped_seqs=0,
        failed_examples=0, sum_full=0.0, sum_blur=0.0, n_scored_pairs=0, parts=0, seqs=0,
        merged_groups=0, forwards=0)
    timers = Timers()
    t0 = time.perf_counter()
    # Under claiming a process does not know its share in advance: the bar starts at the
    # expected share (the parts left, split over the processes) and follows the claims
    if expected_parts is None:
        expected_parts = len(parts)
    total = 0  # examples of the parts claimed so far
    all_examples = sum(p.n for p in parts)
    pbar = tqdm(total=all_examples if global_progress is not None else sum(p.n for p in parts[:expected_parts]),
                desc=name or "examples", unit="ex", dynamic_ncols=True, disable=not opts.progress)
    prep = ThreadPoolExecutor(max_workers=1)

    def progress_line():
        rate = stats["examples"] / max(time.perf_counter() - t0, 1e-9)
        mem = (f", peak GPU memory {torch.cuda.max_memory_allocated(device) / 2 ** 30:.1f} GB"
               if device.type == "cuda" else "")
        if global_progress is not None:
            share = (f"{stats['examples']} examples here, {global_progress.total_done()}/{all_examples} "
                     f"over all processes")
        else:
            share = f"{stats['examples']}/{max(total, pbar.total or 0)} examples"
        return (f"{name}: {share}, {stats['units']} units, "
                f"{stats['seqs']} sequences in {stats['forwards']} forwards, {_summary(stats)}, "
                f"{rate:.2f} ex/s, stages: {timers.summary()}{mem}, {time.perf_counter() - t0:.0f}s")

    try:
        for part in parts:
            if claim is not None and not claim(part):
                continue
            if claim is not None and store_exists(part.path):
                # Finished by another process in the meantime (only possible when claims
                # are not exclusive on this file system): never score a part twice
                log.warning(f"{name}: {part.name} is already complete, skipping it")
                release_part(part)
                continue
            total += part.n
            if global_progress is None and total > (pbar.total or 0):
                pbar.total = total
                pbar.refresh()
            shutil.rmtree(part.path, ignore_errors=True)  # an incomplete attempt, if any
            writer = LabelStoreWriter(part.path, source.columns, meta=meta)
            examples = iter_examples(dataset, preprocessor, part.indices, opts.epochs, opts.patience,
                                     blur_fn, opts.seq_len, image_special_ids, opts.num_workers,
                                     prefetch_examples=opts.window, on_error=opts.on_error,
                                     worker_threads=opts.worker_threads, merge_variants=opts.merge_variants)
            for window in _windows(examples, opts.window, timers):
                with timers.time("pack"):
                    slots = SlotTable()
                    seqs: List[Seq] = []
                    bases = []
                    for idx, units, ex_seqs, ex_stats in window:
                        base = slots.register(units)
                        bases.append(base)
                        for seq in ex_seqs:
                            offset_slots(seq.data, base)
                        seqs.extend(ex_seqs)
                        stats["skipped_seqs"] += ex_stats["skipped_seqs"]
                        stats["merged_groups"] += ex_stats.get("merged_groups", 0)
                        stats["failed_examples"] += ex_stats.get("failed", 0)
                    stats["seqs"] += len(seqs)
                    flat = slots.flat()
                    rows = build_rows(seqs, opts.pack, opts.pack_seq_len or opts.seq_len, opts.pack_max_crops)
                    batches = make_batches(rows, opts.batch_size, opts.batch_tokens)
                # The next batch is collated, planned and pinned while this one is scored
                pending = prep.submit(prepare_batch, model, collator, batches[0], opts, device) if batches else None
                for i, batch_rows in enumerate(batches):
                    prepared = pending.result()
                    timers.add("prep", prepared["seconds"])
                    if i + 1 < len(batches):
                        pending = prep.submit(prepare_batch, model, collator, batches[i + 1], opts, device)
                    ce_rows = score_prepared(model, prepared, device, autocast_dtype, opts.ce_chunk, timers)
                    with timers.time("scatter"):
                        for row, ce_row in zip(batch_rows, ce_rows):
                            scatter_ce(row[UNIT_TOK_KEY], ce_row, flat, slots.offsets)
                    stats["forwards"] += 1
                with timers.time("write"):
                    for (idx, units, _, _), base in zip(window, bases):
                        records = []
                        for unit in units:
                            full = slots.values(flat, base + unit.slot_full)
                            blur = full.copy() if unit.slot_blur is None else slots.values(flat, base + unit.slot_blur)
                            records.append((unit.text, unit.token_ids, {"loss_full": full, "loss_blur": blur}))
                            scored = (full >= 0) & (blur >= 0)
                            stats["units"] += 1
                            stats["tokens"] += len(full)
                            stats["unscored_full"] += int((full < 0).sum())
                            stats["unscored_blur"] += int((blur < 0).sum())
                            stats["sum_full"] += float(full[scored].sum())
                            stats["sum_blur"] += float(blur[scored].sum())
                            stats["n_scored_pairs"] += int(scored.sum())
                        writer.add_example(records)
                        stats["examples"] += 1
                        if opts.log_every and stats["examples"] % opts.log_every == 0:
                            log.info(progress_line())
                if stats["failed_examples"] >= FAIL_GUARD and stats["failed_examples"] == stats["examples"]:
                    # Skipping is for the odd corrupt file, not for a broken setup
                    raise RuntimeError(
                        f"{name}: every one of the first {stats['examples']} examples failed, "
                        f"see the warnings above (run with --on_error raise for the full error)")
                n_pairs = max(stats["n_scored_pairs"], 1)
                pbar.set_postfix(full=f"{stats['sum_full'] / n_pairs:.3f}",
                                 blur=f"{stats['sum_blur'] / n_pairs:.3f}",
                                 units=stats["units"], skipped=stats["skipped_seqs"],
                                 failed=stats["failed_examples"], part=stats["parts"], refresh=False)
                if global_progress is not None:
                    global_progress.publish(stats["examples"])
                    if not pbar.disable:
                        pbar.n = global_progress.total_done()
                        pbar.refresh()
                else:
                    pbar.update(len(window))
            if writer.num_examples != part.n:
                raise RuntimeError(f"{name}: {part.name} got {writer.num_examples} examples, expected {part.n}")
            writer.close()
            if claim is not None:
                release_part(part)
            stats["parts"] += 1
            log.info(f"{name}: wrote {part.name} ({stats['parts']} parts, "
                     f"{stats['examples']}/{total} examples, {time.perf_counter() - t0:.0f}s)")
    finally:
        prep.shutdown(wait=True)
        if global_progress is not None:
            global_progress.publish(stats["examples"])
            if not pbar.disable:
                pbar.n = global_progress.total_done()
        else:
            pbar.total = total  # what this process actually scored
        pbar.refresh()
        pbar.close()
    stats["seconds"] = time.perf_counter() - t0
    stats["stage_seconds"] = dict(timers.seconds)
    if device.type == "cuda":
        stats["max_memory_gb"] = torch.cuda.max_memory_allocated(device) / 2 ** 30
    log.info(f"{name}: scored {stats['examples']} examples / {stats['units']} units in "
             f"{stats['parts']} parts; {progress_line()}")
    return stats


FAIL_GUARD = 16
"""Abort when this many examples failed and none succeeded"""


def _summary(stats: Dict[str, Any]) -> str:
    n = max(stats["n_scored_pairs"], 1)
    unscored = stats["unscored_full"] + stats["unscored_blur"]
    return (f"mean loss full={stats['sum_full'] / n:.3f} blur={stats['sum_blur'] / n:.3f} over "
            f"{stats['n_scored_pairs']} tokens, {unscored} unscored values, "
            f"{stats['skipped_seqs']} skipped sequences, {stats['failed_examples']} failed examples")


def build_store(dataset, preprocessor, collator, model, device: torch.device,
                autocast_dtype: Optional[torch.dtype], out_path: str, n: int, opts: Options,
                meta: Dict[str, Any], blur_fn, name: str = "") -> Dict[str, Any]:
    """Single-process build of the store of the first `n` examples: plan, score, merge"""
    reused, todo = plan_parts(out_path, n, opts.checkpoint_every, meta, opts.resume)
    if reused:
        log.info(f"{name}: reusing {len(reused)} parts ({sum(p.n for p in reused)} examples)")
    clear_claims(out_path)
    write_marker(out_path, 1)
    stats = run(dataset, preprocessor, collator, model, device, autocast_dtype, todo, opts, meta,
                blur_fn, name=name, claim=claim_part)
    merge_parts(out_path, reused + todo, meta, n)
    stats["reused_examples"] = sum(p.n for p in reused)
    log.info(f"{name}: merged {len(reused) + len(todo)} parts into {out_path}")
    return stats


def save_debug_images(dataset, blur_fn, out_dir: str, n: int):
    """JPEGs of the first `n` image examples, real and blurred, for eyeballing the blur"""
    os.makedirs(out_dir, exist_ok=True)
    saved = 0
    for idx in range(len(dataset)):
        if saved >= n:
            break
        try:
            item = lazy_images(dataset.get(idx, make_random_state(idx, 0)))
            if "video" in item:
                continue
            full, blur = load_and_blur(item, blur_fn)
        except Exception as e:
            log.warning(f"Debug images: example {idx} failed to load: {e!r}")
            continue
        if blur is None:
            continue
        images = full["image"] if "image" in full else full["images"]
        blurred = blur["image"] if "image" in blur else blur["images"]
        if not isinstance(images, list):
            images, blurred = [images], [blurred]
        for k, (a, b) in enumerate(zip(images, blurred)):
            Image.fromarray(a).save(join(out_dir, f"{idx:06d}_{k}_full.jpg"), quality=90)
            Image.fromarray(b).save(join(out_dir, f"{idx:06d}_{k}_blur.jpg"), quality=90)
        saved += 1
    log.info(f"Saved {saved} full/blurred image pairs to {out_dir}")


def resolve_attention(choice: str, device: torch.device, dtype: str) -> str:
    """`flash` or `dense` for `--attention`; flash needs a GPU, bf16 and flash-attn"""
    reasons = []
    if device.type != "cuda":
        reasons.append("no GPU")
    if dtype != "bf16":
        reasons.append(f"dtype {dtype}")
    if not flash_varlen_available():
        reasons.append("flash-attn is not installed")
    if choice == "flash" and reasons:
        raise SystemExit(f"--attention flash is not possible: {', '.join(reasons)}")
    if choice == "auto":
        choice = "dense" if reasons else "flash"
    log.info(f"Attention: {choice}" + (f" ({', '.join(reasons)})" if reasons and choice == "dense" else ""))
    return choice


def parse_datasets(spec: str, default_split: str) -> List[Tuple[str, str]]:
    """`"a,b:validation"` -> `[("a", default_split), ("b", "validation")]`"""
    out = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        name, _, split = token.partition(":")
        out.append((name, split or default_split))
    if not out:
        raise ValueError("No datasets given")
    if len(set(out)) != len(out):
        raise ValueError(f"Duplicate datasets in {spec!r}")
    return out


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Build visual_loss label stores (per-token answer cross-entropy with the "
                    "real vs. a blurred image) with the base autoregressive Molmo2 model")
    parser.add_argument("--dataset", required=True,
                        help="Comma-separated dataset names for get_dataset_by_name, each "
                             "optionally with its own split as name:split")
    parser.add_argument("--split", default="train", help="Split of datasets given without one")
    parser.add_argument("--checkpoint", required=True, help="Molmo2 checkpoint dir (4B or 8B)")
    parser.add_argument("--seq_len", type=int, default=8192,
                        help="Max tokens of one example's sequence (longer ones are cut, or "
                             "skipped when the cut would hit image tokens)")
    parser.add_argument("--root", default=None, help="Label store root ($MOLMO_DATA_DIR/label_stores)")
    parser.add_argument("--source", default=SOURCE,
                        help="Registered source to write under: visual_loss, or visual_loss_8b "
                             "to keep the stores of two models side by side")
    parser.add_argument("--epochs", type=int, default=8, help="Rng epochs to enumerate answer variants")
    parser.add_argument("--patience", type=int, default=3,
                        help="Stop an example after this many epochs without a new answer")
    parser.add_argument("--limit", type=int, default=None, help="Only the first N examples (debugging)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Discard an existing store or the parts of an earlier run")
    parser.add_argument("--resume", action="store_true",
                        help="Reuse the complete parts of an earlier run with the same settings "
                             "and score only the rest; a finished store is skipped")
    parser.add_argument("--checkpoint_every", type=int, default=2000,
                        help="Examples per part (the unit of checkpointing and --resume)")
    parser.add_argument("--num_workers", type=int, default=8,
                        help="DataLoader workers decoding, blurring and preprocessing examples")
    parser.add_argument("--worker_threads", type=int, default=1,
                        help="torch threads per worker (the image resize runs on the CPU); raise "
                             "it when the log shows the run waiting for the workers")
    parser.add_argument("--window", type=int, default=32,
                        help="Examples enumerated, packed and scored together")
    parser.add_argument("--batch_size", type=int, default=8, help="Rows per forward")
    parser.add_argument("--batch_tokens", type=int, default=0,
                        help="Padded tokens per forward (rows x longest row) instead of a fixed "
                             "number of rows, e.g. 65536; 0 = --batch_size rows")
    parser.add_argument("--attention", choices=["auto", "flash", "dense"], default="auto",
                        help="flash: the model's attention rule as flash-attn varlen documents "
                             "(needs a GPU, bf16 and flash-attn); dense: the model's [B, S, S] "
                             "bias; auto: flash when possible")
    parser.add_argument("--no_merge_variants", action="store_true",
                        help="Score every rng epoch that yields a new answer on its own instead "
                             "of one message tree per example and condition")
    parser.add_argument("--no_crop_mask", action="store_true",
                        help="Let the ViT encode the collator's padding crops too")
    parser.add_argument("--ce_chunk", type=int, default=4096,
                        help="Rows of logits whose fp32 cross-entropy is computed at a time")
    parser.add_argument("--vit_bf16_attention", action="store_true",
                        help="Run the ViT's attention in bf16 instead of the fp32 it was trained "
                             "with (faster, slightly different features)")
    parser.add_argument("--compile", action="store_true",
                        help="torch.compile the transformer and ViT blocks (dynamic shapes; "
                             "experimental)")
    parser.add_argument("--pack", action="store_true", help="Pack sequences into rows")
    parser.add_argument("--pack_seq_len", type=int, default=None,
                        help="Tokens per packed row (default: --seq_len)")
    parser.add_argument("--pack_max_crops", type=int, default=None,
                        help="Crops per packed row (default: the preprocessor's per-example max)")
    parser.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16",
                        help="bf16: bf16 weights and autocast; fp32: everything in fp32")
    parser.add_argument("--blur_radius", type=float, default=DEFAULT_BLUR_RADIUS,
                        help="PIL GaussianBlur radius at --blur_ref_size")
    parser.add_argument("--blur_ref_size", default="%dx%d" % DEFAULT_BLUR_REF_SIZE,
                        help="WIDTHxHEIGHT the radius is given for; other sizes scale with "
                             "sqrt(area)")
    parser.add_argument("--save_debug_images", type=int, default=0,
                        help="Dump this many real/blurred image pairs per dataset to "
                             "<store>/debug_images")
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--no_progress", action="store_true", help="No tqdm bars")
    parser.add_argument("--progress_scope", choices=["global", "rank"], default="global",
                        help="Under torchrun: the bar (on rank 0) counts the examples of all "
                             "processes against the dataset (global; every process publishes "
                             "its count to parts/progress-<rank>.json), or this process's own "
                             "expected share (rank)")
    parser.add_argument("--on_error", choices=ON_ERROR_POLICIES, default="skip",
                        help="skip: an example whose image cannot be loaded/decoded (or that "
                             "fails preprocessing) is logged and stored without answers; "
                             "raise: abort on the first such example")
    parser.add_argument("--eager_images", action="store_true",
                        help="Keep HF image columns decoding eagerly (by default they are opened "
                             "lazily so the answer-variant replay epochs never decode pixels)")
    return parser.parse_args(argv)


def main(argv=None):
    from fodi.data.get_dataset import get_dataset_by_name
    from fodi.util import prepare_cli_environment, select_checkpoint

    args = parse_args(argv)
    # The HF tokenizer's thread pool does not survive forked DataLoader workers
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    if distributed:
        # Ranks only ever meet at barriers, and finish their share hours apart: a CPU (gloo)
        # group with a long timeout, not NCCL, whose 10-minute watchdog would abort the job
        torch.cuda.set_device(get_local_rank())
        dist.init_process_group(backend="gloo", timeout=timedelta(days=30))
    rank = get_global_rank()
    prepare_cli_environment()
    device = torch.device("cuda", get_local_rank()) if torch.cuda.is_available() else torch.device("cpu")
    if device.type != "cuda":
        log.warning("No GPU found, running on CPU")

    source = get_label_source(args.source)
    root = args.root or default_label_store_root()
    datasets = parse_datasets(args.dataset, args.split)
    checkpoint = select_checkpoint(args.checkpoint)
    ref_size = parse_size(args.blur_ref_size)
    blur_fn = functools.partial(blur_image, radius=args.blur_radius, ref_size=ref_size)

    cfg = build_config(checkpoint)
    if args.pack and getattr(getattr(cfg, "vision_backbone", None), "pooling_attention_mask", True) is False:
        log.warning("Packing with pooling_attention_mask=False (see DataLoaderConfig)")
    if args.vit_bf16_attention:
        cfg.vision_backbone.vit.float32_attention = False
    attention = resolve_attention(args.attention, device, args.dtype)
    preprocessor, collator, shapes = build_preprocessor_and_collator(cfg, args.seq_len)

    # Datasets, sizes and store metadata first: the output directories are checked (and
    # cleared on rank 0) before the model takes the GPU
    jobs = []
    for name, split in datasets:
        label = f"{name}/{split}"
        out_path = label_store_path(root, args.source, name, split)
        dataset = get_dataset_by_name(name, split)
        if not args.eager_images:
            switched = disable_hf_image_decoding(dataset)
            if switched:
                log.info(f"{label}: lazy image decoding for {switched}")
        n = len(dataset) if args.limit is None else min(len(dataset), args.limit)
        meta = store_meta(source, name, split, preprocessor, args.epochs, args.patience)
        meta.update(
            checkpoint=abspath(checkpoint), model_config=type(cfg).__name__,
            d_model=getattr(cfg.llm, "d_model", None), n_layers=getattr(cfg.llm, "n_layers", None),
            dtype=args.dtype, seq_len=args.seq_len,
            blur_radius=args.blur_radius, blur_ref_size=list(ref_size),
            pack=args.pack, pack_seq_len=args.pack_seq_len or args.seq_len, limit=args.limit,
            # Provenance of the fast paths: they leave the values unchanged up to kernel
            # rounding, so `--resume` does not compare them
            attention=attention, merge_variants=not args.no_merge_variants,
            vit_float32_attention=not args.vit_bf16_attention, bi_directional_attn=cfg.bi_directional_attn)
        action = prepare_output_dir(out_path, n, meta, args.overwrite, args.resume, rank == 0)
        if action == "proceed":
            jobs.append((label, out_path, dataset, n, meta))
    if distributed:
        dist.barrier()
    if not jobs:
        log.info("Nothing to do")
        if distributed:
            dist.destroy_process_group()
        return

    model = load_model(cfg, checkpoint, device, args.dtype)
    crop_mask = not args.no_crop_mask
    if hasattr(model, "warmup_cache"):
        model.warmup_cache(device)
    if args.compile:
        model.apply_compile(dynamic=True)
    autocast_dtype = torch.bfloat16 if args.dtype == "bf16" else None
    opts = Options(
        epochs=args.epochs, patience=args.patience, seq_len=args.seq_len, window=args.window,
        batch_size=args.batch_size, batch_tokens=args.batch_tokens, pack=args.pack,
        pack_seq_len=args.pack_seq_len or args.seq_len,
        pack_max_crops=args.pack_max_crops or (shapes["images"].shape[0] if "images" in shapes else None),
        num_workers=args.num_workers, worker_threads=args.worker_threads, on_error=args.on_error,
        checkpoint_every=args.checkpoint_every, resume=args.resume, log_every=args.log_every,
        progress=rank == 0 and not args.no_progress, attention=attention,
        merge_variants=not args.no_merge_variants, crop_mask=crop_mask, ce_chunk=args.ce_chunk)
    log.info(f"Scoring {[job[0] for job in jobs]} with {checkpoint} "
             f"({type(cfg).__name__}, {args.dtype}, bi_directional_attn={cfg.bi_directional_attn}, "
             f"vit fp32 attention={not args.vit_bf16_attention}) on {world_size} process(es), {opts}")

    failed = []
    for label, out_path, dataset, n, meta in jobs:
        if rank == 0 and args.save_debug_images:
            save_debug_images(dataset, blur_fn, join(out_path, "debug_images"), args.save_debug_images)
        if not distributed:
            build_store(dataset, preprocessor, collator, model, device, autocast_dtype, out_path, n,
                        opts, meta, blur_fn, name=label)
            continue
        reused, todo = plan_parts(out_path, n, opts.checkpoint_every, meta, opts.resume)
        log.info(f"{label}: {n} examples in {len(reused) + len(todo)} parts, {len(reused)} reused "
                 f"({sum(p.n for p in reused)} examples); every process claims its round-robin "
                 f"share of the {len(todo)} parts still to do, then what the others left")
        if rank == 0:
            # Claims of a dead earlier run are cleared before any rank starts claiming
            stale = clear_claims(out_path)
            if stale:
                log.info(f"{label}: cleared {stale} stale part claims")
            write_marker(out_path, world_size)
        dist.barrier()
        global_progress = GlobalProgress(out_path, rank, world_size) if args.progress_scope == "global" else None
        order, own = part_order(todo, rank, world_size)
        run(dataset, preprocessor, collator, model, device, autocast_dtype, order, opts, meta,
            blur_fn, name=label, claim=functools.partial(claim_part, rank=rank),
            expected_parts=own, global_progress=global_progress)
        dist.barrier()
        if rank == 0:
            if global_progress is not None:
                log.info(f"{label}: all processes done, {global_progress.total_done()} examples scored "
                         f"in this run")
                global_progress.remove_all()
            try:
                merge_parts(out_path, reused + todo, meta, n)
                log.info(f"{label}: merged {len(reused) + len(todo)} parts into {out_path}")
            except Exception as e:
                # Keep going with the other datasets; every part written so far stays on disk
                log.error(f"{label}: merge failed, its parts are kept for --resume: {e}")
                failed.append(label)
        dist.barrier()
    if distributed:
        dist.destroy_process_group()
    if failed:
        raise SystemExit(f"Merge failed for {failed}, see the log")


if __name__ == "__main__":
    main()

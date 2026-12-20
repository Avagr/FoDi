"""Precomputed per-token label stores

A label store holds numerical per-token data for the *answer* tokens of every example of one
dataset split, produced offline by a "label source" (see `fodi/data/label_sources.py`) and
read back in the dataloader workers, where `InterleavedTextPreprocessor.tokenize_message`
attaches each stored column to the batch as a `token_label_<column>` channel.

On-disk layout (one directory per `(source, dataset, split)`, a handful of large `.npy` files
in a ragged/CSR layout, memory-mapped at read time so random access is two offset reads and a
slice and the page cache is shared by every worker on a node):

    <root>/<source>/<dataset_name>/<split>/
      meta.json             format version, counts, column spec, provenance
      example_offsets.npy   int64 [N+1]  units of example i are [o[i], o[i+1])
      unit_digests.npy      uint64 [U]   blake2b-64 of the unit's exact assistant message text
      token_offsets.npy     int64 [U+1]  tokens of unit u are [t[u], t[u+1])
      token_ids.npy         int32 [T]    the answer's tokenizer ids when the store was built
      col_<column>.npy      [T] or [T, d...] the stored per-token values

A *unit* is one assistant message. Examples are indexed in the dataset's own `__len__`
space (the `idx` given to `DeterministicDataset.get`). An example can have several units:
one per annotation of a multi-annotation example, one per assistant turn, plus one per
distinct answer variant for datasets that randomize the answer text. Units are matched at
read time by the digest of the message text (never by position, since annotation order is
shuffled per example) and then verified against the stored token ids.
"""
import dataclasses
import hashlib
import json
import logging
import os
import shutil
from datetime import datetime, timezone
from os.path import join, exists
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

log = logging.getLogger(__name__)

FORMAT_VERSION = 1
META_FILE = "meta.json"
EXAMPLE_OFFSETS_FILE = "example_offsets.npy"
UNIT_DIGESTS_FILE = "unit_digests.npy"
TOKEN_OFFSETS_FILE = "token_offsets.npy"
TOKEN_IDS_FILE = "token_ids.npy"
COLUMN_FILE_PREFIX = "col_"

# Batch keys the existing label plumbing produces (`token_label_<name>`); a stored column
# with one of these names would collide with the on-the-fly labeller or the packer's
# special handling of `token_label_word`
RESERVED_COLUMNS = frozenset({"word", "pos", "json", "noiser", "dataset"})

# Signed ints and floats only: the collator pads every `token_label_*` key with -1
ALLOWED_DTYPES = frozenset({"int8", "int16", "int32", "int64", "float16", "float32", "float64"})

ON_MISS_POLICIES = ("fill", "warn", "error")

DEFAULT_ROOT_SUBDIR = "label_stores"

# HF tokenizer names that load the very same tokenizer (identical `tokenizer.json`, vocabulary
# and added tokens; checked 2026-10-16), so a store built under one of them is read under
# another without a provenance warning: Molmo2-8B names `Qwen/Qwen3-8B`, Molmo2-4B
# `Qwen/Qwen3-4B-Instruct-2507`
SAME_TOKENIZERS = frozenset({"Qwen/Qwen3-8B", "Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3-4B"})


def default_label_store_root() -> str:
    """`$MOLMO_DATA_DIR/label_stores`, the default location of all stores"""
    if "MOLMO_DATA_DIR" not in os.environ:
        raise ValueError("Set MOLMO_DATA_DIR or pass an explicit label store root")
    return join(os.environ["MOLMO_DATA_DIR"], DEFAULT_ROOT_SUBDIR)


def label_store_path(root: str, source: str, dataset_name: str, split: str) -> str:
    return join(root, source, dataset_name, split)


def store_exists(path: str) -> bool:
    return exists(join(path, META_FILE))


def digest_text(text: str) -> int:
    """64-bit digest of a message string, the key units are matched by"""
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little")


class LabelStoreMiss(LookupError):
    """Raised under the `error` miss policy when an answer has no stored unit"""


def preprocessor_provenance(preprocessor) -> Dict[str, Optional[str]]:
    """The settings that determine answer text and tokenization, recorded in a store's
    `meta.json` when it is built and compared (with a warning) when it is opened"""
    tokenizer = getattr(preprocessor, "tokenizer", None)
    hf_tokenizer = getattr(tokenizer, "tokenizer", None)
    formatter = getattr(preprocessor, "formatter", None)
    return dict(
        tokenizer=getattr(hf_tokenizer, "name_or_path", None),
        message_format=getattr(formatter, "message_format", None),
        always_start_with_space=getattr(formatter, "always_start_with_space", None),
    )


@dataclasses.dataclass(frozen=True)
class ColumnSpec:
    """One stored per-token column

    `shape` is the trailing shape of every token's value (`()` for a scalar per token,
    `(d,)` for a vector), `fill` the value emitted for tokens without a label (prompt
    tokens, EOS/padding, and answers with no stored unit).
    """
    name: str
    dtype: str
    shape: Tuple[int, ...] = ()
    fill: float = -1

    def __post_init__(self):
        if not self.name or not self.name.isidentifier():
            raise ValueError(f"Column name must be an identifier, got {self.name!r}")
        if self.name in RESERVED_COLUMNS:
            raise ValueError(
                f"Column name {self.name!r} is reserved by the token label plumbing "
                f"({sorted(RESERVED_COLUMNS)})")
        dtype = np.dtype(self.dtype).name
        if dtype not in ALLOWED_DTYPES:
            raise ValueError(
                f"Column {self.name!r}: dtype {self.dtype!r} not supported, use one of "
                f"{sorted(ALLOWED_DTYPES)} (the collator pads with -1)")
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "shape", tuple(int(x) for x in self.shape))
        if any(x <= 0 for x in self.shape):
            raise ValueError(f"Column {self.name!r}: shape must be positive, got {self.shape}")

    @property
    def np_dtype(self) -> np.dtype:
        return np.dtype(self.dtype)

    def fill_row(self):
        """Fill value of one token as a Python scalar or nested list, for list-building code"""
        if not self.shape:
            return self.fill
        return np.full(self.shape, self.fill, dtype=self.np_dtype).tolist()

    def fill_array(self, n: int) -> np.ndarray:
        return np.full((n,) + self.shape, self.fill, dtype=self.np_dtype)

    def to_json(self) -> Dict[str, Any]:
        return dict(name=self.name, dtype=self.dtype, shape=list(self.shape), fill=self.fill)

    @classmethod
    def from_json(cls, data: Dict[str, Any]) -> "ColumnSpec":
        return cls(data["name"], data["dtype"], tuple(data.get("shape", ())), data.get("fill", -1))


def _column_file(name: str) -> str:
    return f"{COLUMN_FILE_PREFIX}{name}.npy"


class LabelStoreWriter:
    """Builds one store directory

    Feed `add_example` once per example index, in index order, with that example's units
    as `(text, token_ids, {column: array})` tuples (an empty list for examples without
    answers). Arrays are accumulated in memory and written as single `.npy` files on
    `close()`; use shards + `merge_label_stores` for datasets too large for that.
    """

    def __init__(self, path: str, columns: Sequence[ColumnSpec], meta: Optional[Dict[str, Any]] = None):
        self.path = path
        self.columns = list(columns)
        names = [c.name for c in self.columns]
        if len(set(names)) != len(names):
            raise ValueError(f"Duplicate column names: {names}")
        if not self.columns:
            raise ValueError("A store needs at least one column")
        self.meta = dict(meta or {})
        self._example_offsets: List[int] = [0]
        self._digests: List[int] = []
        self._token_offsets: List[int] = [0]
        self._token_ids: List[np.ndarray] = []
        self._values: Dict[str, List[np.ndarray]] = {c.name: [] for c in self.columns}
        self._closed = False

    @property
    def num_examples(self) -> int:
        return len(self._example_offsets) - 1

    @property
    def num_units(self) -> int:
        return len(self._digests)

    def add_example(self, units: Iterable[Tuple[str, Sequence[int], Dict[str, np.ndarray]]]):
        if self._closed:
            raise RuntimeError("Writer is closed")
        seen = set()
        for text, token_ids, values in units:
            digest = digest_text(text)
            if digest in seen:
                # The same answer text twice in one example (e.g. duplicate annotations)
                # is one unit: lookups are by text, so a second copy could never be used
                continue
            seen.add(digest)
            token_ids = np.asarray(token_ids, dtype=np.int32)
            if token_ids.ndim != 1:
                raise ValueError(f"token_ids must be 1-D, got shape {token_ids.shape}")
            n = len(token_ids)
            for col in self.columns:
                if col.name not in values:
                    raise ValueError(f"Unit is missing column {col.name!r}")
                arr = np.asarray(values[col.name])
                if arr.shape != (n,) + col.shape:
                    raise ValueError(
                        f"Column {col.name!r}: expected shape {(n,) + col.shape} for a "
                        f"{n}-token answer, got {arr.shape}")
                if not np.can_cast(arr.dtype, col.np_dtype, casting="same_kind"):
                    raise ValueError(
                        f"Column {col.name!r}: cannot cast {arr.dtype} to {col.dtype}")
                self._values[col.name].append(arr.astype(col.np_dtype, copy=False))
            self._digests.append(digest)
            self._token_ids.append(token_ids)
            self._token_offsets.append(self._token_offsets[-1] + n)
        self._example_offsets.append(len(self._digests))

    def close(self):
        if self._closed:
            return
        self._closed = True
        os.makedirs(self.path, exist_ok=True)
        num_tokens = self._token_offsets[-1]
        np.save(join(self.path, EXAMPLE_OFFSETS_FILE), np.asarray(self._example_offsets, dtype=np.int64))
        np.save(join(self.path, UNIT_DIGESTS_FILE), np.asarray(self._digests, dtype=np.uint64))
        np.save(join(self.path, TOKEN_OFFSETS_FILE), np.asarray(self._token_offsets, dtype=np.int64))
        np.save(join(self.path, TOKEN_IDS_FILE), _concat(self._token_ids, np.int32, ()))
        for col in self.columns:
            np.save(join(self.path, _column_file(col.name)),
                    _concat(self._values[col.name], col.np_dtype, col.shape))
        meta = dict(self.meta)
        meta.update(
            format_version=FORMAT_VERSION,
            num_examples=self.num_examples,
            num_units=self.num_units,
            num_tokens=int(num_tokens),
            columns=[c.to_json() for c in self.columns],
            created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        )
        with open(join(self.path, META_FILE), "w") as f:
            json.dump(meta, f, indent=2)
        # Free the buffers
        self._token_ids = []
        self._values = {c.name: [] for c in self.columns}

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.close()


def _concat(arrays: List[np.ndarray], dtype, shape) -> np.ndarray:
    if not arrays:
        return np.zeros((0,) + tuple(shape), dtype=dtype)
    return np.concatenate(arrays, axis=0).astype(dtype, copy=False)


def read_meta(path: str) -> Dict[str, Any]:
    with open(join(path, META_FILE)) as f:
        meta = json.load(f)
    version = meta.get("format_version")
    if version != FORMAT_VERSION:
        raise ValueError(f"{path}: label store format version {version}, expected {FORMAT_VERSION}")
    return meta


def merge_label_stores(shard_dirs: Sequence[str], out_dir: str, remove_shards: bool = False):
    """Concatenate shard stores (in the given example order) into one store"""
    if not shard_dirs:
        raise ValueError("No shards to merge")
    metas = [read_meta(d) for d in shard_dirs]
    columns = [ColumnSpec.from_json(c) for c in metas[0]["columns"]]
    for d, m in zip(shard_dirs[1:], metas[1:]):
        if [ColumnSpec.from_json(c) for c in m["columns"]] != columns:
            raise ValueError(f"Shard {d} has a different column spec than {shard_dirs[0]}")
    os.makedirs(out_dir, exist_ok=True)

    example_offsets = [np.zeros(1, dtype=np.int64)]
    token_offsets = [np.zeros(1, dtype=np.int64)]
    unit_base = 0
    token_base = 0
    for d in shard_dirs:
        ex_off = np.load(join(d, EXAMPLE_OFFSETS_FILE))
        tok_off = np.load(join(d, TOKEN_OFFSETS_FILE))
        example_offsets.append(ex_off[1:] + unit_base)
        token_offsets.append(tok_off[1:] + token_base)
        unit_base += int(ex_off[-1])
        token_base += int(tok_off[-1])
    np.save(join(out_dir, EXAMPLE_OFFSETS_FILE), np.concatenate(example_offsets))
    np.save(join(out_dir, TOKEN_OFFSETS_FILE), np.concatenate(token_offsets))
    for file in [UNIT_DIGESTS_FILE, TOKEN_IDS_FILE] + [_column_file(c.name) for c in columns]:
        np.save(join(out_dir, file), np.concatenate([np.load(join(d, file)) for d in shard_dirs]))

    meta = dict(metas[0])
    meta.update(
        num_examples=sum(m["num_examples"] for m in metas),
        num_units=int(unit_base),
        num_tokens=int(token_base),
        created=datetime.now(timezone.utc).isoformat(timespec="seconds"),
    )
    with open(join(out_dir, META_FILE), "w") as f:
        json.dump(meta, f, indent=2)
    if remove_shards:
        for d in shard_dirs:
            shutil.rmtree(d)


class LabelStore:
    """Read side of one store directory

    Arrays are memory-mapped lazily on first access, so the object is cheap to construct in
    the main process and to pickle into dataloader workers (handles are dropped on pickling
    and re-opened in the worker). `LabelStore.empty(columns, n)` stands in for a dataset that
    has no store: every lookup silently returns fills, so the mixture keeps emitting the
    same channels for every dataset.
    """

    def __init__(
        self,
        path: Optional[str],
        columns: Optional[Sequence[ColumnSpec]] = None,
        on_miss: str = "warn",
        name: Optional[str] = None,
        expected_meta: Optional[Dict[str, Any]] = None,
        num_examples: Optional[int] = None,
    ):
        if on_miss not in ON_MISS_POLICIES:
            raise ValueError(f"on_miss must be one of {ON_MISS_POLICIES}, got {on_miss!r}")
        self.path = path
        self.on_miss = on_miss
        self.name = name or (path if path else "empty")
        self._arrays: Optional[Dict[str, np.ndarray]] = None
        self.stats = dict(hits=0, misses=0, drift=0)
        self._warned = False
        if path is None:
            if columns is None or num_examples is None:
                raise ValueError("An empty store needs explicit columns and num_examples")
            self.meta = dict(num_examples=int(num_examples), num_units=0, num_tokens=0,
                             columns=[c.to_json() for c in columns])
            self.columns = list(columns)
            return
        self.meta = read_meta(path)
        stored = {c["name"]: ColumnSpec.from_json(c) for c in self.meta["columns"]}
        if columns is None:
            self.columns = list(stored.values())
        else:
            self.columns = []
            for col in columns:
                if col.name not in stored:
                    raise ValueError(
                        f"{path}: store has no column {col.name!r} (has {sorted(stored)})")
                if stored[col.name] != col:
                    raise ValueError(
                        f"{path}: column {col.name!r} is {stored[col.name]} in the store but "
                        f"{col} is expected")
                self.columns.append(col)
        if expected_meta:
            for key, expected in expected_meta.items():
                actual = self.meta.get(key)
                if expected is None or actual is None or actual == expected:
                    continue
                if key == "tokenizer" and {actual, expected} <= SAME_TOKENIZERS:
                    continue
                log.warning(f"{path}: store was built with {key}={actual!r} but the "
                            f"current setup has {key}={expected!r}; answers whose "
                            f"tokenization changed will miss")

    @classmethod
    def empty(cls, columns: Sequence[ColumnSpec], num_examples: int, name: str = "empty") -> "LabelStore":
        return cls(None, columns=columns, on_miss="fill", name=name, num_examples=num_examples)

    @property
    def is_empty(self) -> bool:
        return self.path is None

    def __len__(self) -> int:
        return int(self.meta["num_examples"])

    @property
    def num_units(self) -> int:
        return int(self.meta["num_units"])

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_arrays"] = None  # memmaps would pickle with all their data
        return state

    def _open(self) -> Dict[str, np.ndarray]:
        if self._arrays is None:
            arrays = {}
            for key, file in [("example_offsets", EXAMPLE_OFFSETS_FILE), ("digests", UNIT_DIGESTS_FILE),
                              ("token_offsets", TOKEN_OFFSETS_FILE), ("token_ids", TOKEN_IDS_FILE)]:
                arrays[key] = np.load(join(self.path, file), mmap_mode="r")
            for col in self.columns:
                arrays[col.name] = np.load(join(self.path, _column_file(col.name)), mmap_mode="r")
            if len(arrays["example_offsets"]) != len(self) + 1:
                raise ValueError(f"{self.path}: example_offsets does not match meta.json")
            self._arrays = arrays
        return self._arrays

    def example(self, idx: int) -> "ExampleLabels":
        return ExampleLabels([self.unit_range(idx)])

    def unit_range(self, idx: int) -> Tuple["LabelStore", int, int]:
        if self.is_empty:
            return self, 0, 0
        if not 0 <= idx < len(self):
            raise IndexError(f"{self.name}: example {idx} out of range for {len(self)} examples")
        offsets = self._open()["example_offsets"]
        return self, int(offsets[idx]), int(offsets[idx + 1])

    def unit_text_digests(self, start: int, end: int) -> np.ndarray:
        return self._open()["digests"][start:end]

    def unit_token_ids(self, unit: int) -> np.ndarray:
        arrays = self._open()
        s, e = arrays["token_offsets"][unit], arrays["token_offsets"][unit + 1]
        return arrays["token_ids"][s:e]

    def unit_values(self, unit: int, column: str) -> np.ndarray:
        arrays = self._open()
        s, e = arrays["token_offsets"][unit], arrays["token_offsets"][unit + 1]
        return arrays[column][s:e]

    def _record_miss(self, text: str, drift: bool):
        self.stats["drift" if drift else "misses"] += 1
        if self.is_empty or self.on_miss == "fill":
            return
        what = ("answer text found but its tokenization differs from the stored one"
                if drift else "no stored unit for this answer")
        message = (f"Label store {self.name}: {what} ({self.stats['hits']} hits, "
                   f"{self.stats['misses']} misses, {self.stats['drift']} tokenizer drifts so "
                   f"far); answer starts {text[:60]!r}")
        if self.on_miss == "error":
            raise LabelStoreMiss(message)
        if not self._warned:
            self._warned = True
            log.warning(message + "; filling with the column fill values, further misses "
                        "from this store are only counted")


class ExampleLabels:
    """The units of one example, across one or more stores of different sources

    `lookup` is what `tokenize_message` calls once per assistant message: each source is
    matched independently by text digest and verified against its stored token ids; a
    miss in one source only fills that source's columns.
    """

    def __init__(self, parts: Sequence[Tuple[LabelStore, int, int]]):
        self.parts = list(parts)
        self.columns: List[ColumnSpec] = [c for store, _, _ in self.parts for c in store.columns]

    def fill_row(self, column: str):
        return self._column(column).fill_row()

    def dtype(self, column: str) -> np.dtype:
        return self._column(column).np_dtype

    def _column(self, name: str) -> ColumnSpec:
        for col in self.columns:
            if col.name == name:
                return col
        raise KeyError(name)

    def fills(self, n: int) -> Dict[str, np.ndarray]:
        return {c.name: c.fill_array(n) for c in self.columns}

    def lookup(self, text: str, token_ids: Sequence[int]) -> Dict[str, np.ndarray]:
        """Stored values of every column for one assistant message (fills on a miss)"""
        token_ids = np.asarray(token_ids, dtype=np.int32)
        n = len(token_ids)
        out = {}
        digest = np.uint64(digest_text(text))
        for store, start, end in self.parts:
            unit = None
            drift = False
            if end > start:
                for cand in np.flatnonzero(store.unit_text_digests(start, end) == digest):
                    cand = int(start + cand)
                    if np.array_equal(store.unit_token_ids(cand), token_ids):
                        unit = cand
                        break
                    drift = True
            if unit is None:
                store._record_miss(text, drift)
                for col in store.columns:
                    out[col.name] = col.fill_array(n)
            else:
                store.stats["hits"] += 1
                for col in store.columns:
                    out[col.name] = np.asarray(store.unit_values(unit, col.name))
        return out


class LabelStoreSet:
    """One store per label source for the same dataset split"""

    def __init__(self, stores: Sequence[LabelStore]):
        self.stores = list(stores)
        if not self.stores:
            raise ValueError("Empty store set")
        n = len(self.stores[0])
        for store in self.stores[1:]:
            if len(store) != n:
                raise ValueError(
                    f"Stores disagree on the number of examples: {self.stores[0].name} has {n}, "
                    f"{store.name} has {len(store)}")
        names = [c.name for s in self.stores for c in s.columns]
        if len(set(names)) != len(names):
            raise ValueError(f"Column names must be unique across sources, got {names}")

    def __len__(self) -> int:
        return len(self.stores[0])

    @property
    def columns(self) -> List[ColumnSpec]:
        return [c for s in self.stores for c in s.columns]

    def example(self, idx: int) -> ExampleLabels:
        return ExampleLabels([store.unit_range(idx) for store in self.stores])

    def stats(self) -> Dict[str, Dict[str, int]]:
        return {store.name: dict(store.stats) for store in self.stores}

import dataclasses
from typing import Dict, List

import numpy as np

from fodi.config import BaseConfig
from fodi.preprocessing.preprocessor_utils import TOKEN_POOLING_KEYS

EXAMPLE_SUBSEGMENT_INCREMENT = 100000


def pack(*examples: Dict) -> Dict:
    keys = set()
    for ex in examples:
        keys.update(ex)
    keys = {k for k in keys if "metadata" != k}
    for key in sorted(k for k in keys if k.startswith("token_label_")):
        missing = [ix for ix, ex in enumerate(examples) if key not in ex]
        if missing:
            # A missing per-token key would concatenate as an empty array and silently
            # misalign the packed row, so every dataset in a mixture must emit the same
            # `token_label_*` keys (see `DataLoaderConfig._build_mixture`)
            raise ValueError(
                f"Token label key {key!r} is missing from packed examples {missing}; "
                f"every dataset in the mixture must emit the same token_label_* keys")
    if "subsegment_ids" not in keys:
        keys.add("subsegment_ids")
    patch_keys = [
        k for k in TOKEN_POOLING_KEYS if k in keys]
    if "images" in keys:
        assert len(patch_keys) > 0, "Example had images but no image->token mapping idx"
    image_offset = 0

    for example_ix, example in enumerate(examples):
        # Patch indices need to be offset by total number of images patches
        if "images" in example:
            n_patches = np.prod(example["images"].shape[:2])
            for k in patch_keys:
                if k in example:
                    assert np.all(example[k] < n_patches)
                    example[k] = np.where(example[k] >= 0, example[k] + image_offset, example[k])
            image_offset += n_patches
            assert "position_ids" in example
        n_tokens = len(example["input_tokens"])

        # Modify or add subsegment ids to prevent intra-example attention
        # Tokens can only attend to subsegments >= then their subsegment, so
        # we give example increasing subsegments to prevent cross-example attention
        example_subsegment_id = example_ix * EXAMPLE_SUBSEGMENT_INCREMENT
        if "subsegment_ids" not in example:
            example["subsegment_ids"] = np.full([n_tokens], example_subsegment_id)
        else:
            example["subsegment_ids"] += example_subsegment_id

    if "images" in keys:
        img = next(iter(ex for ex in examples if "images" in ex))["images"]
        for ex in examples:
            if "images" not in ex:
                ex["images"] = np.zeros([0] + list(img.shape[1:]), dtype=img.dtype)

    for ex in examples:
        for key in patch_keys:
            max_pooling_shape = max(ex[key].shape[1] for ex in examples if key in ex)
            if key not in ex:
                ex[key] = np.full([0, max_pooling_shape], -1)
            elif ex[key].shape[1] < max_pooling_shape:
                delta = max_pooling_shape - ex[key].shape[1]
                ex[key] = np.pad(ex[key], [[0, 0], [0, delta]], constant_values=-1)
    def _empty_for(key):
        # Missing keys concatenate as empty arrays; match the trailing dims and dtype of an
        # example that has the key so >1-D tensors (e.g. `pixel_values` [n, dim]) still merge.
        for ex in examples:
            if key in ex and isinstance(ex[key], np.ndarray):
                template = ex[key]
                return np.zeros([0] + list(template.shape[1:]), dtype=template.dtype)
        return np.array([], dtype=np.float32)

    out = {k: np.concatenate([ex[k] if k in ex else _empty_for(k) for ex in examples], axis=0)
           for k in keys if k != "metadata"}
    out["metadata"] = [ex.get("metadata", {}) for ex in examples]
    return out


@dataclasses.dataclass
class PackingConfig(BaseConfig):
    buffer_size: int = 32
    mode: str = "dynamic_solver"

    text_weight: float = 1.0
    """Text token weight for the dynamic solver"""

    image_weight: float = 1.0
    """Image token weight for the dynamic solver"""

    shortcut_max_len_images: bool = False
    """Don't buffer examples that have the max number of images"""

    track_packing_state: bool = True

    def bulid(self, text_max_len, image_max_len):
        if self.mode == "dynamic_solver":
            text_c = Constraint("input_tokens", text_max_len, True, self.text_weight, max(1, text_max_len // 512))
            # Granularity keeps the solver's DP table bounded: with patch-level image lengths
            # (e.g. `pixel_values` with max_len 16384) granularity 1 means a multi-GB table per call
            image_c = Constraint("images", image_max_len, self.shortcut_max_len_images,
                                 self.image_weight, max(1, image_max_len // 512))
            return DynamicSolver(self.buffer_size, [text_c, image_c])
        else:
            raise ValueError(self.mode)


@dataclasses.dataclass
class Constraint:
    key: str
    """Key in example dictionaries to contain"""

    max_len: int
    """Max total length of `key` tensors in the packed examples"""

    allow_shortcut: bool
    """Don't buffer examples that are at `max_len` on their own"""

    weight: float
    """Value to put on this example in the solver"""

    granularity: int
    """Granularity to run the solver at"""

    def get_quantized_value(self, val: int):
        return (val + self.granularity - 1) // self.granularity

    def get_quantized_max_len(self):
        # Floor so example values rounding up can never pack past `max_len`
        return self.max_len // self.granularity


def select_subset_2d_knapsack(t_values, i_values, max_t, max_i, obj_vals):
    """Vectorized 2D knapsack dynamic program solver"""
    M = len(t_values)

    # DP table with quantized dimensions
    dp = np.zeros((M + 1, max_t + 1, max_i + 1), dtype=np.float32)

    # Vectorized DP fill
    for item in range(1, M + 1):
        t_val_q = t_values[item - 1]
        i_val_q = i_values[item - 1]
        obj_val = obj_vals[item - 1]

        # Copy previous layer
        dp[item] = dp[item - 1]

        # Vectorized update where item can fit
        if t_val_q <= max_t and i_val_q <= max_i:
            # Create shifted view for the "take item" case
            take_val = dp[item - 1, :max_t + 1 - t_val_q, :max_i + 1 - i_val_q] + obj_val

            # Update positions where taking item is better
            dp[item, t_val_q:, i_val_q:] = np.maximum(
                dp[item, t_val_q:, i_val_q:],
                take_val
            )

    # Backtrack to find solution
    selected_indices = []
    t_rem_q, i_rem_q = max_t, max_i

    for item in range(M, 0, -1):
        t_val_q = t_values[item - 1]
        i_val_q = i_values[item - 1]

        if (t_val_q <= t_rem_q and i_val_q <= i_rem_q and
                dp[item, t_rem_q, i_rem_q] != dp[item - 1, t_rem_q, i_rem_q]):
            selected_indices.append(item - 1)
            t_rem_q -= t_val_q
            i_rem_q -= i_val_q
    return selected_indices


@dataclasses.dataclass
class BufferedExample:
    example_id: int
    value: float
    quantized_lens: Dict[str, int]
    example: Dict


class DynamicSolver:
    """Pack examples by running a dynamic program to optimize what examples to pack"""

    def __init__(self, max_buffer_size: int, constraints: List[Constraint], verbosity=0):
        self.max_buffer_size = max_buffer_size
        self._buffer: List[BufferedExample] = []
        self.verbosity = verbosity
        self.constraints = constraints

    def _example_str(self, example):
        return ' '.join(f"{c.key}={len(example.get(c.key, []))}" for c in self.constraints)

    def get_buffered_example_ids(self):
        return [x.example_id for x in self._buffer]

    def __call__(self, example_id: int, example: Dict) -> List:
        for constraint in self.constraints:
            if constraint.allow_shortcut:
                m = len(example[constraint.key])
                if constraint.get_quantized_value(m) >= constraint.get_quantized_max_len():
                    if self.verbosity > 1:
                        print(f"Example already at constraints: {self._example_str(example)}")
                    return pack(example)

        quantized_lens = {}
        value = 0
        for c in self.constraints:
            if c.key in example:
                quantized_lens[c.key] = c.get_quantized_value(len(example[c.key]))
                value += len(example[c.key]) * c.weight
            else:
                quantized_lens[c.key] = 0
        buffered_example = BufferedExample(
            example_id, quantized_lens=quantized_lens, value=value, example=example)

        if len(self._buffer) < self.max_buffer_size:
            self._buffer.append(buffered_example)
            if self.verbosity > 1:
                print(f"Add to pool: {self._example_str(example)}, buffer_sz{len(self._buffer)}")
            return None

        if len(self.constraints) != 2:
            raise NotImplementedError("Solver currently only supports exactly 2 constraints")

        if self.verbosity > 1:
            for c in self.constraints:
                print(f"{c.key}: {[len(x.example.get(c.key, [])) for x in self._buffer]}")

        c1, c2 = list(self.constraints)
        indices = select_subset_2d_knapsack(
            [ex.quantized_lens[c1.key] for ex in self._buffer],
            [ex.quantized_lens[c2.key] for ex in self._buffer],
            c1.get_quantized_max_len(),
            c2.get_quantized_max_len(),
            [ex.value for ex in self._buffer]
        )
        if len(indices) == 0:
            raise RuntimeError("No indices returned by select_subset_2d_knapsack")

        if self.verbosity > 0:
            print(f"Yield {indices}")
            for c in self.constraints:
                vals = [len(self._buffer[i].example.get(c.key, ())) for i in indices]
                print(f"{c.key}: {sum(vals)} {vals}")

        out = pack(*(self._buffer[i].example for i in indices))
        for ix in sorted(indices, reverse=True):
            self._buffer.pop(ix)
        self._buffer.append(buffered_example)
        return out

import dataclasses

import numpy as np
import pytest
import torch

from fodi.config import DiffusionConfig
from fodi.data.dataset import DeterministicDataset
from fodi.diffusion.context import NoisingContext
from fodi.diffusion.noisers import (
    DEFAULT_NOISER_ID, MASK_TOKEN_ID, NOISER_REGISTRY,
    ComplementaryNoiser, Noiser, PerDatasetNoiser, build_noise_type_table,
    validate_noise_type_spec)
from fodi.preprocessing.text_preprocessor import SEC_NOISE_RESPONSE, SEC_PROMPT


def _config(noise_type="complementary", noise_level=0.5):
    return DiffusionConfig(
        block_size=1,
        noise_lower_bound=noise_level,
        noise_upper_bound=noise_level,
        noise_type=noise_type,
        num_noised_repetitions=2,
        noise_level_shape="uniform",
    )


def _packed_batch(noiser_ids=None, n_rows=1):
    """Rows packing two examples: 2 prompt tokens then primary+secondary sections"""
    input_ids = torch.tensor([[1, 2, 10, 11, 12, 13, 20, 21, 22, 23]] * n_rows)
    section_types = torch.tensor([[
        SEC_PROMPT,
        SEC_PROMPT,
        SEC_NOISE_RESPONSE,
        SEC_NOISE_RESPONSE,
        SEC_NOISE_RESPONSE + 1,
        SEC_NOISE_RESPONSE + 1,
        SEC_NOISE_RESPONSE,
        SEC_NOISE_RESPONSE,
        SEC_NOISE_RESPONSE + 1,
        SEC_NOISE_RESPONSE + 1,
    ]] * n_rows)
    batch = {"input_ids": input_ids, "section_types": section_types}
    if noiser_ids is not None:
        batch["token_label_noiser"] = torch.tensor([noiser_ids] * n_rows)
    noising_mask = section_types >= SEC_NOISE_RESPONSE
    return batch, noising_mask


def test_validate_noise_type_spec():
    for name in NOISER_REGISTRY:
        if name != "mix":
            validate_noise_type_spec(name)
    validate_noise_type_spec("mix[uniform:0.3,complementary:0.7]")
    with pytest.raises(ValueError, match="Unknown noise type"):
        validate_noise_type_spec("fancy")
    with pytest.raises(ValueError, match="explicit fractions"):
        validate_noise_type_spec("mix")
    with pytest.raises(ValueError, match="Malformed mix spec"):
        validate_noise_type_spec("mix[uniform]")
    with pytest.raises(ValueError, match="invalid noise types"):
        validate_noise_type_spec("mix[fancy:0.5,uniform:0.5]")
    with pytest.raises(ValueError, match="invalid noise types"):
        validate_noise_type_spec("mix[mix:1.0]")


def test_build_noise_type_table():
    table = build_noise_type_table(["visual", None, "uniform", "visual", None])
    assert table == ["uniform", "visual"]
    assert build_noise_type_table([None, None]) == []


def test_get_noise_type_table_from_data_config():
    from fodi.data.data_loader import (
        DataLoaderConfig, KwargsMixture, WeightedDataset, get_noise_type_table)
    data_config = DataLoaderConfig(
        kwargs_mixture=[KwargsMixture(1.0, [
            WeightedDataset("psg", noise_type="uniform"),
            WeightedDataset("vg150", noise_type="mix[uniform:0.5,complementary:0.5]"),
            WeightedDataset("tulu4"),
        ], "custom")],
        split="train", seed=0)
    assert get_noise_type_table(data_config) == ["mix[uniform:0.5,complementary:0.5]", "uniform"]
    assert get_noise_type_table(None) == []
    assert get_noise_type_table(DataLoaderConfig(dataset="psg", split="train", seed=0)) == []


def test_get_dataset_noise_types_records_every_dataset():
    from fodi.data.data_loader import (
        DataLoaderConfig, KwargsMixture, WeightedDataset, get_dataset_noise_types)
    data_config = DataLoaderConfig(
        kwargs_mixture=[KwargsMixture(1.0, [
            WeightedDataset("psg", noise_type="uniform"),
            WeightedDataset("vg150"),
        ], "custom")],
        split="train", seed=0)
    assert get_dataset_noise_types(data_config, "complementary") == {
        "psg": "uniform", "vg150": "complementary"}

    assert get_dataset_noise_types(None, "uniform") is None
    assert get_dataset_noise_types(
        DataLoaderConfig(dataset="psg", split="train", seed=0), "uniform") == {"psg": "uniform"}


def test_untagged_batch_matches_default_noiser():
    batch, noising_mask = _packed_batch()
    torch.manual_seed(0)
    expected_noised, expected_level = ComplementaryNoiser(_config())(batch, noising_mask)
    torch.manual_seed(0)
    noised, level = PerDatasetNoiser(_config())(batch, noising_mask)
    assert torch.equal(noised, expected_noised)
    assert torch.equal(level, expected_level)


def test_routes_tokens_by_dataset_tag():
    # First example uses the default (complementary) strategy, second one uniform
    batch, noising_mask = _packed_batch([DEFAULT_NOISER_ID] * 6 + [0] * 4)

    torch.manual_seed(0)
    noised, noise_level = PerDatasetNoiser(_config(), noise_type_table=["uniform"])(
        batch, noising_mask)

    masked = noised == MASK_TOKEN_ID
    # Prompt tokens are never noised
    assert not masked[0, :2].any()
    assert torch.equal(noised[0, :2], batch["input_ids"][0, :2])
    # The default-tagged example keeps the complementary property
    assert torch.equal(masked[0, 2:4], ~masked[0, 4:6])
    # Every token in the noising mask got the fixed noise level, per token
    assert noise_level.shape == noising_mask.shape
    assert torch.all(noise_level[noising_mask] == 0.5)
    assert torch.all(noise_level[~noising_mask] == 0.0)


def test_per_dataset_mix_keeps_default_for_a_fraction():
    # A dataset noised uniformly half the time and with the default complementary
    # noiser otherwise; MixedNoiser assigns strategies per batch row, so with two
    # rows one gets uniform and the other complementary
    batch, noising_mask = _packed_batch([DEFAULT_NOISER_ID] * 2 + [0] * 8, n_rows=2)
    torch.manual_seed(0)
    noised, noise_level = PerDatasetNoiser(
        _config(), noise_type_table=["mix[uniform:0.5,complementary:0.5]"])(
        batch, noising_mask)

    masked = noised == MASK_TOKEN_ID
    assert not masked[:, :2].any()
    # The second row's chunk is complementary: inverse masks between the copies
    assert torch.equal(masked[1, 2:4], ~masked[1, 4:6])
    assert torch.equal(masked[1, 6:8], ~masked[1, 8:10])
    assert torch.all(noise_level[noising_mask] == 0.5)


def test_all_default_tags_keep_complementary_property():
    batch, noising_mask = _packed_batch([DEFAULT_NOISER_ID] * 10)
    torch.manual_seed(0)
    noised, _ = PerDatasetNoiser(_config())(batch, noising_mask)
    masked = noised == MASK_TOKEN_ID
    assert torch.equal(masked[0, 2:4], ~masked[0, 4:6])
    assert torch.equal(masked[0, 6:8], ~masked[0, 8:10])


def test_tag_id_outside_table_raises():
    batch, noising_mask = _packed_batch([1] * 10)
    with pytest.raises(ValueError, match="Invalid noiser id"):
        PerDatasetNoiser(_config(), noise_type_table=["uniform"])(batch, noising_mask)


def test_tags_survive_packing_and_collation():
    from fodi.data.dynamic_packer import pack
    from fodi.preprocessing.multimodal_collator import MMCollator
    from fodi import tokenizer

    def example(tokens, noiser_id):
        n = len(tokens)
        return {
            "input_tokens": np.array(tokens, dtype=np.int32),
            "target_tokens": np.array(tokens, dtype=np.int32),
            "loss_masks": np.full(n, 0.5, dtype=np.float32),
            "section_types": np.full(n, SEC_NOISE_RESPONSE, dtype=np.int32),
            "position_ids": np.arange(n, dtype=np.int32),
            "token_label_noiser": np.full(n, noiser_id, dtype=np.int32),
        }

    uniform_id = 0
    packed = pack(example([10, 11, 12], uniform_id), example([20, 21], DEFAULT_NOISER_ID))
    assert np.array_equal(packed["token_label_noiser"], [uniform_id] * 3 + [DEFAULT_NOISER_ID] * 2)

    collator = MMCollator(
        special_tokens={t: i for i, t in enumerate([
            tokenizer.IM_END_TOKEN, tokenizer.IM_START_TOKEN, tokenizer.IM_COL_TOKEN,
            tokenizer.IMAGE_LOW_RES_TOKEN, tokenizer.IMAGE_PATCH_TOKEN])},
        shapes_to_pad_to={"tokens": None},
    )
    text_keys_before = list(MMCollator.TEXT_KEYS)
    batch = collator([packed, example([30, 31, 32, 33], DEFAULT_NOISER_ID)])
    collator([packed])
    # Collation must not leak batch-specific keys onto the class attribute
    assert list(MMCollator.TEXT_KEYS) == text_keys_before

    assert batch["token_label_noiser"].shape == batch["input_ids"].shape
    # The second (shorter) row pads with the default id
    assert batch["token_label_noiser"][1].tolist() == [DEFAULT_NOISER_ID] * 4 + [-1]

    torch.manual_seed(0)
    noised, noise_level = PerDatasetNoiser(_config("uniform"), noise_type_table=["uniform"])(
        batch, batch["loss_masks"] > 0)
    assert noised.shape == batch["input_ids"].shape
    assert torch.all(noise_level[batch["loss_masks"] > 0] == 0.5)


class _StubDataset:
    def __len__(self):
        return 1

    def get(self, idx, rng):
        return {"input_tokens": np.arange(5)}


def test_deterministic_dataset_tags_noiser_id():
    tagged = DeterministicDataset(_StubDataset(), None, seed=0, noiser_id=2).get(0)
    assert np.array_equal(tagged["token_label_noiser"], np.full(5, 2, dtype=np.int32))

    untagged = DeterministicDataset(_StubDataset(), None, seed=0).get(0)
    assert "token_label_noiser" not in untagged


@dataclasses.dataclass
class _SpyNoiser(Noiser):
    """Stub: records the batch and ctx it saw and counts its calls"""

    def __post_init__(self):
        self.seen_batches = []
        self.seen_ctx = []
        self.calls = 0

    def __call__(self, batch, noising_mask, per_sample_noise_level=True, ctx=None):
        self.seen_batches.append(batch)
        self.seen_ctx.append(ctx)
        self.calls += 1
        return batch["input_ids"], torch.zeros(noising_mask.shape[0], 1)


def test_ctx_reaches_routed_sub_noisers(monkeypatch):
    monkeypatch.setitem(NOISER_REGISTRY, "spy", _SpyNoiser)
    batch, noising_mask = _packed_batch([DEFAULT_NOISER_ID] * 6 + [0] * 4)
    router = PerDatasetNoiser(_config(), noise_type_table=["spy"])

    ctx = NoisingContext(global_step=17)
    torch.manual_seed(0)
    router(batch, noising_mask, ctx=ctx)
    assert router._noisers[0].seen_ctx == [ctx]


def test_ctx_reaches_mix_components(monkeypatch):
    monkeypatch.setitem(NOISER_REGISTRY, "spy", _SpyNoiser)
    batch, noising_mask = _packed_batch(n_rows=2)
    noiser = NOISER_REGISTRY["mix"](_config("mix[spy:0.5,complementary:0.5]"))

    ctx = NoisingContext(global_step=3)
    torch.manual_seed(0)
    noiser(batch, noising_mask, ctx=ctx)
    assert noiser.noisers[0].seen_ctx == [ctx]


def test_mix_components_get_views_of_their_rows(monkeypatch):
    monkeypatch.setitem(NOISER_REGISTRY, "spy", _SpyNoiser)
    batch, noising_mask = _packed_batch(n_rows=4)
    # A tensor whose rows are not examples
    batch["image_grid_thw"] = torch.ones(1, 3, dtype=torch.long)
    noiser = NOISER_REGISTRY["mix"](_config("mix[complementary:0.5,spy:0.5]"))

    torch.manual_seed(0)
    noised, _ = noiser(batch, noising_mask)

    spy_batch, = noiser.noisers[1].seen_batches
    assert spy_batch["input_ids"].shape == (2, 10)
    assert spy_batch["input_ids"].data_ptr() == batch["input_ids"][2:].data_ptr()
    assert torch.equal(noised[2:], batch["input_ids"][2:])
    assert (noised[:2] == noiser.diffusion_config.mask_token_id).any()

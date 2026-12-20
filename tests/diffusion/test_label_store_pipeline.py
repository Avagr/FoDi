"""Label stores through the dataset wrapper, packing, collation and the mixture builder"""
import numpy as np
import pytest
import torch

from fodi.data.data_loader import DataLoaderConfig, KwargsMixture, WeightedDataset
from fodi.data.dataset import DeterministicDataset
from fodi.data.dynamic_packer import pack
from fodi.data.label_sources import get_label_source
from fodi.data.label_store import (
    ColumnSpec, ExampleLabels, LabelStore, LabelStoreSet, LabelStoreWriter, label_store_path)
from fodi.preprocessing.preprocessor_utils import TensorSpec
from fodi.preprocessing.text_preprocessor import SEC_NOISE_RESPONSE


class _StubDataset:
    def __init__(self, n=3):
        self.n = n

    def __len__(self):
        return self.n

    def get(self, idx, rng):
        return {"idx": idx}


def _write_store(path, n, columns=(ColumnSpec("score", "float32"),)):
    with LabelStoreWriter(str(path), list(columns)) as w:
        for i in range(n):
            w.add_example([(f"answer {i}", [1, 2, 3], {c.name: np.full(3, float(i)) for c in columns})])


def test_deterministic_dataset_attaches_example_labels(tmp_path):
    _write_store(tmp_path / "s", 3)
    stores = LabelStoreSet([LabelStore(str(tmp_path / "s"))])
    seen = {}

    def preprocessor(item, rng):
        seen["entry"] = item["token_label_store"]
        return {"input_tokens": np.arange(5)}

    ds = DeterministicDataset(_StubDataset(), preprocessor, seed=0, label_stores=stores)
    ds.get(2)
    assert isinstance(seen["entry"], ExampleLabels)
    assert seen["entry"].lookup("answer 2", [1, 2, 3])["score"].tolist() == [2.0] * 3
    assert "token_label_store" not in DeterministicDataset(_StubDataset(), None, seed=0).get(1)


def _example(tokens, value):
    n = len(tokens)
    return {
        "input_tokens": np.array(tokens, dtype=np.int32),
        "target_tokens": np.array(tokens, dtype=np.int32),
        "loss_masks": np.full(n, 0.5, dtype=np.float32),
        "section_types": np.full(n, SEC_NOISE_RESPONSE, dtype=np.int32),
        "position_ids": np.arange(n, dtype=np.int32),
        "token_label_score": np.full(n, value, dtype=np.float32),
        "token_label_vec": np.full((n, 2), value, dtype=np.int16),
    }


def _collator():
    from fodi import tokenizer
    from fodi.preprocessing.multimodal_collator import MMCollator
    shapes = {"tokens": TensorSpec([8], np.int64)}
    return MMCollator(
        special_tokens={t: i for i, t in enumerate([
            tokenizer.IM_END_TOKEN, tokenizer.IM_START_TOKEN, tokenizer.IM_COL_TOKEN,
            tokenizer.IMAGE_LOW_RES_TOKEN, tokenizer.IMAGE_PATCH_TOKEN])},
        shapes_to_pad_to=shapes, pad="to_max")


def test_columns_survive_packing_and_collation():
    collator = _collator()
    packed = pack(_example([10, 11, 12], 1.0), _example([20, 21], 2.0))
    assert packed["token_label_score"].tolist() == [1.0] * 3 + [2.0] * 2
    assert packed["token_label_vec"].shape == (5, 2)

    batch = collator([packed, pack(_example([30, 31, 32, 33], 3.0))])
    assert batch["token_label_score"].shape == batch["input_ids"].shape == (2, 8)
    assert batch["token_label_score"].dtype == torch.float32
    assert batch["token_label_score"][1].tolist() == [3.0] * 4 + [-1.0] * 4
    assert batch["token_label_vec"].shape == (2, 8, 2)
    assert batch["token_label_vec"].dtype == torch.int16
    assert batch["token_label_vec"][0].tolist() == [[1, 1]] * 3 + [[2, 2]] * 2 + [[-1, -1]] * 3


def test_pack_rejects_missing_label_key():
    incomplete = _example([20, 21], 2.0)
    del incomplete["token_label_vec"]
    with pytest.raises(ValueError, match="token_label_vec"):
        pack(_example([10, 11, 12], 1.0), incomplete)


class _StubPreprocessor:
    tokenizer = None
    formatter = None

    def __call__(self, item, rng):
        return {"input_tokens": np.arange(3)}


def _config(root, sources=("visual_loss",), **kwargs):
    return DataLoaderConfig(
        kwargs_mixture=[KwargsMixture(1.0, [WeightedDataset("ds_a"), WeightedDataset("ds_b")])],
        split="train", seed=0, label_sources=list(sources), label_store_root=str(root), **kwargs)


def test_build_mixture_opens_stores(tmp_path, monkeypatch, caplog):
    sizes = {"ds_a": 3, "ds_b": 4}
    monkeypatch.setattr("fodi.data.data_loader.get_dataset_by_name",
                        lambda name, split: _StubDataset(sizes[name]))
    source = get_label_source("visual_loss")
    _write_store(label_store_path(str(tmp_path), "visual_loss", "ds_a", "train"), 3, source.columns)

    datasets, rates, names = _config(tmp_path)._build_mixture(_StubPreprocessor())
    assert names == ["ds_a", "ds_b"]
    a, b = datasets[0].label_stores, datasets[1].label_stores
    assert not a.stores[0].is_empty and len(a) == 3
    assert b.stores[0].is_empty and len(b) == 4
    assert "No label store for visual_loss/ds_b/train" in caplog.text
    # Both datasets emit the same channels: a real value for ds_a, the fill for ds_b
    for column in ["loss_full", "loss_blur"]:
        assert a.example(1).lookup("answer 1", [1, 2, 3])[column].tolist() == [1.0] * 3
        assert b.example(1).lookup("answer 1", [1, 2, 3])[column].tolist() == [-1.0] * 3

    no_sources = DataLoaderConfig(
        kwargs_mixture=[KwargsMixture(1.0, [WeightedDataset("ds_a")])], split="train", seed=0)
    assert no_sources._build_mixture(_StubPreprocessor())[0][0].label_stores is None


def test_build_mixture_refuses_a_missing_store_under_the_error_policy(tmp_path, monkeypatch):
    monkeypatch.setattr("fodi.data.data_loader.get_dataset_by_name",
                        lambda name, split: _StubDataset(3))
    source = get_label_source("visual_loss")
    _write_store(label_store_path(str(tmp_path), "visual_loss", "ds_a", "train"), 3, source.columns)
    with pytest.raises(FileNotFoundError, match="visual_loss/ds_b/train"):
        _config(tmp_path, label_store_on_miss="error")._build_mixture(_StubPreprocessor())


def test_build_mixture_rejects_size_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr("fodi.data.data_loader.get_dataset_by_name",
                        lambda name, split: _StubDataset(5))
    source = get_label_source("visual_loss")
    _write_store(label_store_path(str(tmp_path), "visual_loss", "ds_a", "train"), 3, source.columns)
    with pytest.raises(ValueError, match="rebuild the store"):
        _config(tmp_path)._build_mixture(_StubPreprocessor())


def test_invalid_miss_policy():
    with pytest.raises(ValueError, match="label_store_on_miss"):
        DataLoaderConfig(split="train", seed=0, label_store_on_miss="ignore")

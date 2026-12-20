import logging
import pickle

import numpy as np
import pytest

from fodi.data.label_store import (
    ColumnSpec, LabelStore, LabelStoreMiss, LabelStoreSet, LabelStoreWriter, digest_text,
    merge_label_stores)

COLS = [ColumnSpec("score", "float32"), ColumnSpec("vec", "int16", (2,), fill=-7)]


def _unit(text, ids, scale=1.0):
    n = len(ids)
    return (text, np.array(ids, dtype=np.int32), {
        "score": np.arange(n, dtype=np.float32) * scale,
        "vec": np.stack([np.arange(n), np.arange(n) * 10], -1).astype(np.int16),
    })


def _write(path, columns=COLS, **kwargs):
    with LabelStoreWriter(str(path), columns, meta={"source": "t"}) as w:
        w.add_example([_unit("a cat", [1, 2, 3]), _unit("a dog", [1, 4])])
        w.add_example([])
        w.add_example([_unit("blue", [9, 9, 9, 9], scale=2.0)])
    return LabelStore(str(path), columns=columns, **kwargs)


def test_roundtrip_and_lookup(tmp_path):
    store = _write(tmp_path / "s")
    assert len(store) == 3 and store.num_units == 3
    entry = store.example(0)
    assert [c.name for c in entry.columns] == ["score", "vec"]
    out = entry.lookup("a dog", [1, 4])
    assert out["score"].dtype == np.float32 and out["score"].tolist() == [0.0, 1.0]
    assert out["vec"].dtype == np.int16 and out["vec"].tolist() == [[0, 0], [1, 10]]
    out = entry.lookup("a cat", [1, 2, 3])
    assert out["score"].tolist() == [0.0, 1.0, 2.0]
    out = store.example(2).lookup("blue", [9, 9, 9, 9])
    assert out["score"].tolist() == [0.0, 2.0, 4.0, 6.0]
    assert store.stats == dict(hits=3, misses=0, drift=0)
    # Fill helpers used by the text preprocessor
    assert entry.fill_row("score") == -1 and entry.fill_row("vec") == [-7, -7]
    assert entry.dtype("vec") == np.int16


def test_miss_policies(tmp_path, caplog):
    store = _write(tmp_path / "s", on_miss="warn")
    with caplog.at_level(logging.WARNING):
        out = store.example(1).lookup("a cat", [1, 2, 3])  # example 1 has no units
    assert out["score"].tolist() == [-1.0] * 3
    assert out["vec"].tolist() == [[-7, -7]] * 3
    assert "no stored unit" in caplog.text
    assert store.stats["misses"] == 1
    # Same text, different tokenization: a drift, still filled
    out = store.example(0).lookup("a cat", [1, 2, 4])
    assert out["score"].tolist() == [-1.0] * 3
    assert store.stats["drift"] == 1

    strict = _write(tmp_path / "e", on_miss="error")
    with pytest.raises(LabelStoreMiss):
        strict.example(1).lookup("a cat", [1, 2, 3])

    caplog.clear()
    quiet = _write(tmp_path / "q", on_miss="fill")
    with caplog.at_level(logging.WARNING):
        quiet.example(1).lookup("a cat", [1, 2, 3])
    assert caplog.text == ""


def test_pickle_drops_memmaps(tmp_path):
    store = _write(tmp_path / "s")
    store.example(0).lookup("a cat", [1, 2, 3])  # opens the arrays
    data = pickle.dumps(store)
    assert len(data) < 4000
    restored = pickle.loads(data)
    assert restored.example(0).lookup("a cat", [1, 2, 3])["score"].tolist() == [0.0, 1.0, 2.0]


def test_provenance_warning_and_same_tokenizers(tmp_path, caplog):
    path = str(tmp_path / "s")
    with LabelStoreWriter(path, COLS, meta={"source": "t", "tokenizer": "Qwen/Qwen3-8B"}) as w:
        w.add_example([_unit("a cat", [1, 2, 3])])
    with caplog.at_level(logging.WARNING):
        LabelStore(path, expected_meta={"tokenizer": "Qwen/Qwen2-7B", "message_format": None})
    assert "built with tokenizer='Qwen/Qwen3-8B'" in caplog.text
    # Molmo2-4B names its tokenizer differently from Molmo2-8B but loads the same one
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        LabelStore(path, expected_meta={"tokenizer": "Qwen/Qwen3-4B-Instruct-2507"})
    assert caplog.text == ""


def test_empty_store(tmp_path, caplog):
    store = LabelStore.empty(COLS, 5, name="none")
    assert len(store) == 5 and store.is_empty
    with caplog.at_level(logging.WARNING):
        out = store.example(4).lookup("x", [1])
    assert out["score"].tolist() == [-1.0] and caplog.text == ""
    assert pickle.loads(pickle.dumps(store)).is_empty


def test_merge_shards_matches_single_store(tmp_path):
    with LabelStoreWriter(str(tmp_path / "shard0"), COLS) as w:
        w.add_example([_unit("a cat", [1, 2, 3]), _unit("a dog", [1, 4])])
        w.add_example([])
    with LabelStoreWriter(str(tmp_path / "shard1"), COLS) as w:
        w.add_example([_unit("blue", [9, 9, 9, 9], scale=2.0)])
    merge_label_stores([str(tmp_path / "shard0"), str(tmp_path / "shard1")], str(tmp_path / "merged"),
                       remove_shards=True)
    assert not (tmp_path / "shard0").exists()
    merged = LabelStore(str(tmp_path / "merged"))
    single = _write(tmp_path / "single")
    assert len(merged) == 3 and merged.num_units == 3
    for idx, text, ids in [(0, "a cat", [1, 2, 3]), (0, "a dog", [1, 4]), (2, "blue", [9, 9, 9, 9])]:
        a = merged.example(idx).lookup(text, ids)
        b = single.example(idx).lookup(text, ids)
        assert a["score"].tolist() == b["score"].tolist()
        assert a["vec"].tolist() == b["vec"].tolist()
    assert merged.stats["misses"] == 0


def test_spec_validation(tmp_path):
    with pytest.raises(ValueError, match="reserved"):
        ColumnSpec("word", "int32")
    with pytest.raises(ValueError, match="dtype"):
        ColumnSpec("mask", "uint8")
    with pytest.raises(ValueError, match="identifier"):
        ColumnSpec("bad name", "int32")

    store_path = tmp_path / "s"
    _write(store_path)
    with pytest.raises(ValueError, match="expected"):
        LabelStore(str(store_path), columns=[ColumnSpec("score", "float16")])
    with pytest.raises(ValueError, match="no column"):
        LabelStore(str(store_path), columns=[ColumnSpec("other", "float32")])
    # A subset of the stored columns can be requested
    assert [c.name for c in LabelStore(str(store_path), columns=[COLS[1]]).columns] == ["vec"]

    writer = LabelStoreWriter(str(tmp_path / "w"), COLS)
    with pytest.raises(ValueError, match="shape"):
        writer.add_example([("x", [1, 2], {"score": np.zeros(3), "vec": np.zeros((2, 2))})])
    with pytest.raises(ValueError, match="cast"):
        writer.add_example([("x", [1, 2], {"score": np.zeros(2), "vec": np.zeros((2, 2), dtype=np.float32)})])
    with pytest.raises(ValueError, match="missing column"):
        writer.add_example([("x", [1, 2], {"score": np.zeros(2)})])
    # Duplicate answer texts within an example collapse into one unit
    writer.add_example([_unit("same", [1]), _unit("same", [1])])
    assert writer.num_units == 1


def test_store_set(tmp_path):
    a = _write(tmp_path / "a")
    other = ColumnSpec("other", "int32", fill=0)
    with LabelStoreWriter(str(tmp_path / "b"), [other]) as w:
        w.add_example([("a cat", [1, 2, 3], {"other": np.array([5, 6, 7])})])
        w.add_example([])
        w.add_example([])
    b = LabelStore(str(tmp_path / "b"))
    with pytest.raises(ValueError, match="unique"):
        LabelStoreSet([a, _write(tmp_path / "dup")])
    store_set = LabelStoreSet([a, b])
    assert [c.name for c in store_set.columns] == ["score", "vec", "other"]
    out = store_set.example(0).lookup("a cat", [1, 2, 3])
    assert out["score"].tolist() == [0.0, 1.0, 2.0] and out["other"].tolist() == [5, 6, 7]
    # A miss in one source only fills that source's columns
    out = store_set.example(0).lookup("a dog", [1, 4])
    assert out["score"].tolist() == [0.0, 1.0] and out["other"].tolist() == [0, 0]
    assert set(store_set.stats()) == {a.name, b.name}
    with pytest.raises(ValueError, match="number of examples"):
        LabelStoreSet([a, LabelStore.empty(COLS, 4)])


def test_digest_text():
    assert digest_text("a cat") == digest_text("a cat")
    assert digest_text("a cat") != digest_text("a cat ")
    assert 0 <= digest_text("x") < 2 ** 64

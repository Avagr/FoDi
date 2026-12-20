import numpy as np
import pytest
from PIL import Image

from fodi.data import academic_multi_image_datasets
from fodi.data.academic_multi_image_datasets import BLINK
from fodi.eval.evaluators import McBenchEval


def make_rows(name, split):
    img = Image.new("RGB", (32, 24))
    sub_task = name.replace("_", " ")
    n_images = 3 if name == "Art_Style" else 1
    row = dict(idx=f"{split}_{name}_1", question="Which?", sub_task=sub_task, choices=["x", "y"],
               answer="(B)", prompt="Which?\nSelect from the following choices.\n(A) x\n(B) y", explanation="")
    for i in range(1, 5):
        row[f"image_{i}"] = img if i <= n_images else None
    return [row]


def patch_hub(monkeypatch):
    loaded = []

    def fake_load_dataset(path, name=None, split=None, keep_in_memory=None, **kwargs):
        assert path == "BLINK-Benchmark/BLINK"
        loaded.append((name, split))
        return make_rows(name, split)
    monkeypatch.setattr(academic_multi_image_datasets.datasets, "load_dataset", fake_load_dataset)
    monkeypatch.setattr(academic_multi_image_datasets.datasets, "concatenate_datasets",
                        lambda parts: [row for part in parts for row in part])
    return loaded


def test_blink_dataset(monkeypatch):
    loaded = patch_hub(monkeypatch)
    ds = BLINK("validation")
    assert [name for name, _ in loaded] == BLINK.NAMES
    assert all(split == "val" for _, split in loaded)
    assert len(ds) == 14

    # The prompt is the benchmark's own "(A) ..." list, so no option templating
    ex = ds.get(0, np.random)
    assert ex["question"] == "Which?\nSelect from the following choices.\n(A) x\n(B) y"
    assert "options" not in ex
    assert ex["answer"] == "B"
    assert ex["style"] == "mantis_instruct_mc"
    assert len(ex["image"]) == 3
    assert ex["metadata"]["sub_task"] == "Art Style"
    assert ex["metadata"]["options"] == ["x", "y"]
    assert ds.get(1, np.random)["style"] == "eval_multiple_choice"


def test_blink_metrics():
    metadatas = [dict(sub_task=name.replace("_", " "), answer="B", options=["x", "y"]) for name in BLINK.NAMES]
    preds = ["(B)"] * 7 + ["(A)"] * 7
    out = McBenchEval("blink")(metadatas, {"predictions_text": preds}, tokenizer=None)
    out = {k: float(v.compute()) for k, v in out.items()}
    assert out["accuracy"] == pytest.approx(1 / 2)
    assert set(BLINK.NAMES) <= set(out)
    assert out["Art_Style"] == pytest.approx(1.0)
    assert out["Spatial_Relation"] == pytest.approx(0.0)
    # the official total is the mean over sub-tasks, not over examples
    metadatas += [dict(sub_task="Art Style", answer="B", options=["x", "y"])] * 2
    preds += ["(B)"] * 2
    out = McBenchEval("blink")(metadatas, {"predictions_text": preds}, tokenizer=None)
    out = {k: float(v.compute()) for k, v in out.items()}
    assert out["accuracy"] == pytest.approx(9 / 16)
    assert McBenchEval("blink").aggregate(out) == dict(overall=pytest.approx(1 / 2))


def test_blink_wiring(monkeypatch):
    from fodi.eval.eval_utils import get_evaluator, get_default_max_tokens, get_evaluation
    from fodi.data.get_dataset import get_dataset_by_name

    assert get_evaluator("blink").mc_bench_eval == "blink"
    assert get_default_max_tokens("blink") == 32
    assert get_evaluation("blink", seq_len=2048, max_examples=None).data.split == "validation"
    patch_hub(monkeypatch)
    assert isinstance(get_dataset_by_name("blink", "validation"), BLINK)

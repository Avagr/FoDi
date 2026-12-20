import numpy as np
import pytest
from PIL import Image

from fodi.data.academic_image_datasets import CVBench
from fodi.eval.evaluators import McBenchEval


def make_rows():
    img = Image.new("RGB", (32, 24))
    return [
        dict(idx=0, type="2D", task="Count", image=img, source="ADE20K",
             question="How many organs are in the image?", choices=["3", "2", "1", "0"],
             answer="(C)", prompt="How many organs are in the image? Select from the following choices.\n(A) 3\n(B) 2\n(C) 1\n(D) 0"),
        dict(idx=1440, type="3D", task="Depth", image=img, source="Omni3D",
             question="Which object is closer to the camera taking this photo, the table (highlighted by a red box) or the television (highlighted by a blue box)?",
             choices=["table", "television"], answer="(A)", prompt="..."),
    ]


def patch_load_dataset(monkeypatch, rows):
    def fake_load_dataset(path, split=None, keep_in_memory=None, **kwargs):
        assert path == CVBench.PATH
        assert split == "test"
        return rows
    monkeypatch.setattr("fodi.data.dataset.datasets.load_dataset", fake_load_dataset)


def test_cv_bench_dataset(monkeypatch):
    patch_load_dataset(monkeypatch, make_rows())
    ds = CVBench("test")
    assert len(ds) == 2

    ex = ds.get(0, np.random)
    assert ex["style"] == "eval_multiple_choice"
    assert ex["question"] == "How many organs are in the image?"
    assert ex["options"] == ["3", "2", "1", "0"]
    assert ex["answer_idx"] == 2
    assert ex["metadata"] == dict(example_id=0, source="ADE20K", task="Count")

    ex = ds.get(1, np.random)
    assert ex["options"] == ["table", "television"]
    assert ex["answer_idx"] == 0
    assert ex["metadata"]["source"] == "Omni3D"
    with pytest.raises(AssertionError):
        CVBench("validation")


def test_cv_bench_metrics():
    def md(source, task, answer_idx, n_options=4):
        return dict(source=source, task=task, answer_idx=answer_idx, option_names="ABCD"[:n_options])

    metadatas = [
        md("ADE20K", "Count", 2), md("ADE20K", "Count", 0),
        md("COCO", "Relation", 1, 2), md("COCO", "Count", 3),
        md("Omni3D", "Depth", 0, 2), md("Omni3D", "Distance", 1, 2),
    ]
    preds = ["C. 1", "B. 2", "B. right", "D. 0", "A. table", "A. pedestrian"]
    out = McBenchEval("cv_bench")(metadatas, {"predictions_text": preds}, tokenizer=None)
    out = {k: float(v.compute()) for k, v in out.items()}
    assert out["accuracy"] == pytest.approx(4 / 6)
    assert out["source_ade20k"] == pytest.approx(1 / 2)
    assert out["source_coco"] == pytest.approx(1.0)
    assert out["source_omni3d"] == pytest.approx(1 / 2)
    assert out["task_count"] == pytest.approx(2 / 3)
    assert out["task_relation"] == pytest.approx(1.0)
    assert out["task_depth"] == pytest.approx(1.0)
    assert out["task_distance"] == pytest.approx(0.0)

    # The official formula averages ADE20K and COCO into the 2D score, then 2D and 3D
    agg = McBenchEval("cv_bench").aggregate(out)
    assert agg["accuracy_2d"] == pytest.approx(3 / 4)
    assert agg["accuracy_3d"] == pytest.approx(1 / 2)
    assert agg["overall"] == pytest.approx((3 / 4 + 1 / 2) / 2)


def test_cv_bench_wiring(monkeypatch):
    from fodi.eval.eval_utils import get_evaluator, get_default_max_tokens, get_evaluation
    from fodi.data.get_dataset import get_dataset_by_name

    assert get_evaluator("cv_bench").mc_bench_eval == "cv_bench"
    assert get_default_max_tokens("cv_bench") == 32
    assert get_evaluation("cv_bench", seq_len=2048, max_examples=None).data.split == "test"
    patch_load_dataset(monkeypatch, make_rows())
    assert isinstance(get_dataset_by_name("cv_bench", "test"), CVBench)

"""scripts/compile_metrics.py on results directories written by hand: how their names are
parsed and which values reach the table"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compile_metrics.py"
CHART_QA = "predictions-ck1000-chart_qa-test-top_k"


@pytest.fixture()
def cm(monkeypatch):
    spec = importlib.util.spec_from_file_location("compile_metrics", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    # The rows of the script are switched on and off by hand
    monkeypatch.setattr(module, "DATASETS", {
        "chart_qa-test": ("chart_qa", "relaxed_correctness"),
        "caption_qa-all": ("caption_qa", "captionqa_score"),
        "charxiv_reasoning-validation": ("charxiv_reas", "charxiv_score"),
    })
    return module


def _write(directory, name, payload):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / name).write_text(json.dumps(payload))


def _write_chart_qa(directory, value):
    _write(directory, "metrics.json", {"metrics": {"relaxed_correctness": value}})


def test_parse_pred_dir(cm):
    # the top_k tag of the runs before 2026-11-09 is top-k remasking with k = 1
    assert cm.parse_pred_dir(CHART_QA) == (1000, "chart_qa-test", "top_1")
    assert cm.parse_pred_dir("predictions-ck1000-chart_qa-test-top_1") == (1000, "chart_qa-test", "top_1")
    assert cm.parse_pred_dir("predictions-ck1000-chart_qa-test-top_2") == (1000, "chart_qa-test", "top_2")
    assert cm.parse_pred_dir("predictions-ck1000-chart_qa-test-top_12-smoke") == (1000, "chart_qa-test", "top_12-smoke")
    assert cm.parse_pred_dir("predictions-ck20-repope-random-threshold") == (
        20, "repope-random", "threshold")
    assert cm.parse_pred_dir(CHART_QA + "-smoke") == (1000, "chart_qa-test", "top_1-smoke")
    assert cm.parse_pred_dir("predictions-ck1000-chart_qa-test-threshold-t0.9") == (
        1000, "chart_qa-test", "threshold-t0.9")
    assert cm.parse_pred_dir("loss-ck1000-chart_qa-validation") is None
    # a checkpoint whose path has no step
    assert cm.parse_pred_dir("predictions-chart_qa-test-top_k") == (None, "chart_qa-test", "top_1")
    # no remasking tag: not written by eval_molmo2.py
    assert cm.parse_pred_dir("predictions-chart_qa-test") is None
    # a subsampled CAPability run is a dataset of its own, with its own column
    assert cm.parse_pred_dir("predictions-ck1000-capability_1in4-test-top_k") == (1000, "capability_1in4-test", "top_1")
    assert cm.dataset_entry("capability_1in4-test") == ("capability_1in4", "capability_score")
    assert cm.dataset_entry("chart_qa-test") == cm.DATASETS["chart_qa-test"]
    assert cm.dataset_entry("capability_1in4-validation") is None


def test_named_evals_get_rows_of_their_own(cm, tmp_path):
    _write_chart_qa(tmp_path / "run" / CHART_QA, 0.5)
    _write_chart_qa(tmp_path / "run" / (CHART_QA + "-smoke"), 0.25)

    header, body = cm.build_table(cm.discover([str(tmp_path)]), precision=1)
    assert header == ["run", "step", "sampling", "chart_qa"]
    assert body == [["run", "1000", "top_1", "50.0"], ["run", "1000", "top_1-smoke", "25.0"]]


def test_results_without_a_step_get_rows(cm, tmp_path, monkeypatch, capsys):
    _write_chart_qa(tmp_path / "run" / CHART_QA, 0.5)
    _write_chart_qa(tmp_path / "run" / "predictions-ck500-chart_qa-test-top_k", 0.4)
    _write_chart_qa(tmp_path / "run" / "predictions-chart_qa-test-top_k", 0.3)
    # a checkpoint whose path has no step
    _write_chart_qa(tmp_path / "base" / "predictions-chart_qa-test-top_1", 0.75)

    header, body = cm.build_table(cm.discover([str(tmp_path)]), precision=1)
    assert header == ["run", "step", "sampling", "chart_qa"]
    assert body == [
        ["base", "-", "top_1", "75.0"],
        ["run", "-", "top_1", "30.0"],
        ["run", "500", "top_1", "40.0"],
        ["run", "1000", "top_1", "50.0"],
    ]

    # --latest keeps the rows of a run that has no steps at all
    monkeypatch.setattr(sys, "argv", [
        "compile_metrics.py", "--roots", str(tmp_path), "--latest", "--format", "csv"])
    cm.main()
    assert capsys.readouterr().out.splitlines()[1:] == [
        "base,-,top_1,75.0",
        "run,1000,top_1,50.0",
    ]


def test_results_found_twice_are_reported(cm, tmp_path, capsys):
    # What a checkpoint path with and without a trailing slash used to leave behind
    _write_chart_qa(tmp_path / "run" / CHART_QA, 0.5)
    _write_chart_qa(tmp_path / "run" / "step1000" / CHART_QA, 0.25)

    assert list(cm.discover([str(tmp_path)])) == [("run", 1000, "top_1")]
    assert "run step 1000 has chart_qa-test (top_1) more than once" in capsys.readouterr().err


def test_a_top_k_and_a_top_1_result_are_one_row(cm, tmp_path, capsys):
    _write_chart_qa(tmp_path / "run" / CHART_QA, 0.5)
    _write_chart_qa(tmp_path / "run" / "predictions-ck1000-chart_qa-test-top_1", 0.5)
    _write_chart_qa(tmp_path / "run" / "predictions-ck1000-chart_qa-test-top_2", 0.4)

    header, body = cm.build_table(cm.discover([str(tmp_path)]), precision=1)
    assert body == [["run", "1000", "top_1", "50.0"], ["run", "1000", "top_2", "40.0"]]
    assert "run step 1000 has chart_qa-test (top_1) more than once" in capsys.readouterr().err


def test_judge_scores_keep_the_scale_of_their_scoring_script(cm, tmp_path, capsys):
    caption_qa = tmp_path / "scored" / "predictions-ck1000-caption_qa-all-top_k"
    _write(caption_qa, "metrics.json", {"metrics": {}})
    _write(caption_qa, "captionqa_scores.json", {"average": {"macro_score": 87.5}})
    charxiv = tmp_path / "scored" / "predictions-ck1000-charxiv_reasoning-validation-top_k"
    _write(charxiv, "metrics.json", {"metrics": {"relaxed_correctness": 0.4}})
    _write(charxiv, "charxiv_scores.json", {"average": {"score": 42.0}})
    # a charxiv eval whose judge has not run yet is skipped without a message
    _write(tmp_path / "not_scored" / "predictions-ck1000-charxiv_reasoning-validation-top_k",
           "metrics.json", {"metrics": {"relaxed_correctness": 0.4}})

    header, body = cm.build_table(cm.discover([str(tmp_path)]), precision=1)
    assert header == ["run", "step", "sampling", "caption_qa/macro_score", "charxiv_reas/score"]
    assert body == [["scored", "1000", "top_1", "87.5", "42.0"]]
    assert "charxiv" not in capsys.readouterr().err

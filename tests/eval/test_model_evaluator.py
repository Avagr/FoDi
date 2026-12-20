"""`ModelEvaluator`: where results are saved and when cached metrics are returned (no model,
data or GPU needed)"""
import dataclasses
import json
import os

import pytest
from omegaconf import OmegaConf as om

from fodi.data.data_loader import DataLoaderConfig
from fodi.diffusion.remaskers import RemaskingConfig
from fodi.eval.inf_evaluator import EvaluatorConfig
from fodi.eval.model_evaluator import DatasetEvaluatorConfig, EvalConfig, ModelEvaluator


def _evaluation(**kwargs):
    settings = dict(
        label="chart_qa", data=DataLoaderConfig(dataset="chart_qa", split="test"),
        generative_evaluator=EvaluatorConfig(), max_examples=-1, max_new_tokens=256,
        remasking=RemaskingConfig(top_k=1, threshold=0.85, eos_id=2, mask_id=19))
    settings.update(kwargs)
    return DatasetEvaluatorConfig(**settings)


def _evaluator(tmp_path, evaluation, load_path="run/step100", **kwargs):
    return ModelEvaluator(EvalConfig(
        evaluations=[evaluation], load_path=os.path.join(tmp_path, load_path),
        save_to_checkpoint_dir=True, **kwargs))


def _write_metrics(evaluator, evaluation, metrics):
    metric_file = evaluator.get_metric_file(evaluation)
    os.makedirs(os.path.dirname(metric_file))
    with open(metric_file, "w") as f:
        json.dump(dict(metrics=metrics, eval_config=om.to_container(om.create(evaluation))), f)


def _fail_to_load(self):
    raise AssertionError("The model must not be loaded")


def test_a_trailing_slash_does_not_move_the_results(tmp_path):
    evaluation = _evaluation()
    expected = os.path.join(tmp_path, "run", "predictions-ck100-chart_qa-test-top_1")
    assert _evaluator(tmp_path, evaluation).get_save_dir(evaluation) == expected
    assert _evaluator(tmp_path, evaluation, "run/step100/").get_save_dir(evaluation) == expected


def test_the_results_carry_the_tokens_per_pass_of_top_k_remasking(tmp_path):
    base = os.path.join(tmp_path, "run")
    two = _evaluation(remasking=RemaskingConfig(top_k=2, threshold=0.85, eos_id=2, mask_id=19))
    assert _evaluator(tmp_path, two).get_save_dir(two) == os.path.join(base, "predictions-ck100-chart_qa-test-top_2")
    threshold = _evaluation(remasking=RemaskingConfig(
        top_k=2, threshold=0.85, eos_id=2, mask_id=19, remasking_type="threshold"))
    assert _evaluator(tmp_path, threshold).get_save_dir(threshold) == os.path.join(
        base, "predictions-ck100-chart_qa-test-threshold")
    with pytest.raises(ValueError, match="top_k must be at least 1"):
        RemaskingConfig(top_k=0, threshold=0.85, eos_id=2, mask_id=19)


def test_the_top_k_results_of_earlier_runs_are_the_k_1_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(ModelEvaluator, "initialize_and_load_model", _fail_to_load)
    base = os.path.join(tmp_path, "run")
    legacy = os.path.join(base, "predictions-ck100-chart_qa-test-top_k")
    os.makedirs(legacy)
    with open(os.path.join(legacy, "metrics.json"), "w") as f:
        json.dump(dict(metrics={"relaxed_correctness": 0.5},
                       eval_config=om.to_container(om.create(_evaluation()))), f)
    evaluation = _evaluation()
    assert _evaluator(tmp_path, evaluation).get_save_dir(evaluation) == legacy
    assert _evaluator(tmp_path, evaluation).run() == {"chart_qa/relaxed_correctness": 0.5}
    # the legacy folder of an eval name, when there is one
    named = _evaluation(eval_name="smoke")
    assert _evaluator(tmp_path, named).get_save_dir(named) == os.path.join(
        base, "predictions-ck100-chart_qa-test-top_1-smoke")
    os.makedirs(os.path.join(base, "predictions-ck100-chart_qa-test-top_k-smoke"))
    assert _evaluator(tmp_path, named).get_save_dir(named) == os.path.join(
        base, "predictions-ck100-chart_qa-test-top_k-smoke")
    # other values of k never share it
    two = _evaluation(remasking=RemaskingConfig(top_k=2, threshold=0.85, eos_id=2, mask_id=19))
    assert _evaluator(tmp_path, two).get_save_dir(two) == os.path.join(base, "predictions-ck100-chart_qa-test-top_2")


@pytest.mark.parametrize("max_examples", [-1, 0, None])
def test_cached_metrics_are_returned_for_the_same_settings(tmp_path, monkeypatch, max_examples):
    monkeypatch.setattr(ModelEvaluator, "initialize_and_load_model", _fail_to_load)
    _write_metrics(_evaluator(tmp_path, _evaluation()), _evaluation(), {"relaxed_correctness": 0.5})

    # Every spelling of "the whole split" is the same evaluation
    evaluation = _evaluation(max_examples=max_examples)
    assert _evaluator(tmp_path, evaluation).run() == {"chart_qa/relaxed_correctness": 0.5}


@pytest.mark.parametrize("changed", [
    dict(max_examples=16),
    dict(max_new_tokens=12),
    dict(remasking=RemaskingConfig(top_k=1, threshold=0.9, eos_id=2, mask_id=19)),
])
def test_cached_metrics_of_other_settings_are_refused(tmp_path, monkeypatch, changed):
    monkeypatch.setattr(ModelEvaluator, "initialize_and_load_model", _fail_to_load)
    smoke_run = _evaluation(**changed)
    _write_metrics(_evaluator(tmp_path, smoke_run), smoke_run, {"relaxed_correctness": 0.5})

    evaluation = _evaluation()
    with pytest.raises(ValueError, match=f"other settings.*{next(iter(changed))}"):
        _evaluator(tmp_path, evaluation).run()
    # An eval name keeps the two apart
    named = dataclasses.replace(evaluation, eval_name="full")
    with pytest.raises(AssertionError, match="must not be loaded"):
        _evaluator(tmp_path, named).run()


def test_overwriting_ignores_the_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(ModelEvaluator, "initialize_and_load_model", _fail_to_load)
    smoke_run = _evaluation(max_examples=16)
    _write_metrics(_evaluator(tmp_path, smoke_run), smoke_run, {"relaxed_correctness": 0.5})
    with pytest.raises(AssertionError, match="must not be loaded"):
        _evaluator(tmp_path, _evaluation(), skip_if_metrics_cached=False).run()


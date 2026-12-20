"""scripts/llm_judge_everything.py: which predictions dirs a checkpoint path resolves to, and
the result files one run writes (fake judge, no API)"""
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import fodi.eval.api_utils as api_utils
from fodi.eval.captionqa_utils import DEFAULT_JUDGE_MODEL, SYSTEM_PROMPT

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "llm_judge_everything.py"


@pytest.fixture()
def script(monkeypatch):
    spec = importlib.util.spec_from_file_location("llm_judge_score", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def _write_predictions(directory, rows):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "predictions.json").write_text(json.dumps(rows))


def test_prediction_dirs_of_a_checkpoint(script, tmp_path):
    # brackets in the run name are glob metacharacters in the parent dir
    run = tmp_path / "results" / "v1_mix[word:0.5]"
    (run / "step1000").mkdir(parents=True)
    for name in ["predictions-ck1000-charxiv_reasoning-validation-top_k",
                 "predictions-ck1000-charxiv_descriptive-validation-top_k",
                 "predictions-ck1000-caption_qa-all-top_k",
                 "predictions-ck1000-caption_qa-all-top_k-smoke",  # an eval name
                 "predictions-ck500-caption_qa-all-top_k",  # another step
                 "predictions-ck1000-capability-test-top_k",
                 "predictions-ck1000-capability_1in4-test-top_k",  # a subsampled run, scored like the task
                 "predictions-ck1000-chart_qa-test-top_k"]:  # not judged
        _write_predictions(run / name, [])
    (run / "predictions-ck1000-caption_qa-all-threshold").mkdir()  # no predictions.json yet
    # written inside the checkpoint dir by a run launched with a trailing slash before ef62bc8
    _write_predictions(run / "step1000" / "predictions-ck1000-caption_qa-all-threshold", [])

    expected = [(str(run / name), task) for name, task in [
        ("predictions-ck1000-caption_qa-all-top_k", "caption_qa"),
        ("predictions-ck1000-caption_qa-all-top_k-smoke", "caption_qa"),
        ("step1000/predictions-ck1000-caption_qa-all-threshold", "caption_qa"),
        ("predictions-ck1000-charxiv_descriptive-validation-top_k", "charxiv_descriptive"),
        ("predictions-ck1000-charxiv_reasoning-validation-top_k", "charxiv_reasoning"),
        ("predictions-ck1000-capability-test-top_k", "capability"),
        ("predictions-ck1000-capability_1in4-test-top_k", "capability"),
    ]]
    assert script.prediction_dirs(str(run / "step1000")) == expected
    assert script.prediction_dirs(str(run / "step1000") + "/") == expected


def test_prediction_dirs_of_a_step_less_checkpoint(script, tmp_path):
    models = tmp_path / "models"
    (models / "Molmo2-4B-SFT").mkdir(parents=True)
    _write_predictions(models / "predictions-charxiv_descriptive-validation-top_k", [])
    # some step's results, not this checkpoint's
    _write_predictions(models / "predictions-ck1000-charxiv_reasoning-validation-top_k", [])
    assert script.prediction_dirs(str(models / "Molmo2-4B-SFT")) == [
        (str(models / "predictions-charxiv_descriptive-validation-top_k"), "charxiv_descriptive")]


def test_a_predictions_dir_is_scored_directly(script, tmp_path):
    pred_dir = tmp_path / "results" / "run" / "predictions-ck1000-charxiv_reasoning-validation-top_1"
    _write_predictions(pred_dir, [])
    expected = [(str(pred_dir), "charxiv_reasoning")]
    assert script.prediction_dirs(str(pred_dir)) == expected
    assert script.prediction_dirs(str(pred_dir / "predictions.json")) == expected

    other = tmp_path / "predictions-ck1000-chart_qa-test-top_k"
    _write_predictions(other, [])
    with pytest.raises(ValueError, match="not a predictions dir of a judged task"):
        script.prediction_dirs(str(other))
    with pytest.raises(FileNotFoundError):
        script.prediction_dirs(str(tmp_path / "missing"))


def fake_openai(calls):
    """A judge that answers every protocol: a letter for CaptionQA, score 1 for CharXiv
    descriptive and 0 for CharXiv reasoning questions"""
    def reply(messages):
        if messages[0]["role"] == "system" and messages[0]["content"] == SYSTEM_PROMPT:
            return "B"
        content = messages[-1]["content"]
        if "score_T1" in content:
            return '{"extract_answer_T1": "x", "score_T1": 1}'
        return '{"extracted_answer": "x", "score": 0}'

    def create(**kwargs):
        calls.append(kwargs)
        content = reply(kwargs["messages"])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return SimpleNamespace(OpenAI=lambda api_key=None: client)


def captionqa_row():
    # shown options with perm [2, 1, 0]: [Cannot answer, Black, Red]; "B" is the answer
    question = dict(question="What color is the cat?", choices=["Red", "Black"], answer="Black",
                    gt_index=1, category=["Attribute - Color"], source="gpt4o",
                    cannot_option=True, perm=[2, 1, 0], n_original_choices=2)
    return dict(example_id="nat_001", domain="natural", prediction="A black cat.",
                questions_json=json.dumps([question]))


def test_main_scores_every_judged_task_of_a_checkpoint(script, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    monkeypatch.delenv("JUDGE_MODEL", raising=False)
    monkeypatch.setenv("LLM_CACHE_DISABLE", "1")
    api_utils.get_llm_cache.cache_clear()
    api_utils.get_openai_client.cache_clear()
    calls = []
    monkeypatch.setattr(api_utils, "openai", fake_openai(calls))

    run = tmp_path / "results" / "run"
    (run / "step1000").mkdir(parents=True)
    caption_qa = run / "predictions-ck1000-caption_qa-all-top_k"
    _write_predictions(caption_qa, [captionqa_row()])
    descriptive = run / "predictions-ck1000-charxiv_descriptive-validation-top_k"
    _write_predictions(descriptive, [dict(
        example_id="3_0", answer="My Title", charxiv_qid=1, prediction="The title is My Title")])
    reasoning = run / "predictions-ck1000-charxiv_reasoning-validation-top_k"
    _write_predictions(reasoning, [dict(
        example_id="3", answer="0.25", charxiv_inst_category=4, raw_question="How much?",
        prediction="0.5\nI think 0.5")])

    argv = ["llm_judge_everything.py", str(run / "step1000"), "--concurrency", "1"]
    monkeypatch.setattr(sys, "argv", argv)
    script.main()

    judgements = json.loads((caption_qa / "captionqa_scores.json").read_text())
    assert judgements["judge_model"] == DEFAULT_JUDGE_MODEL
    assert judgements["predictions_path"] == str(caption_qa / "predictions.json")
    assert judgements["average"]["score"] == 100
    scores = json.loads((descriptive / "charxiv_scores.json").read_text())
    assert scores["average"] == {"score": 100} and scores["examples"][0]["correct"] is True
    assert json.loads((reasoning / "charxiv_scores.json").read_text())["average"] == {"score": 0}

    assert len(calls) == 3 and all(call["model"] == DEFAULT_JUDGE_MODEL for call in calls)
    # the CharXiv judge sees the full response, not a collapsed line
    assert sum("* Response: 0.5\nI think 0.5" in call["messages"][0]["content"]
               for call in calls) == 1

    # a second run skips every scored dir; --overwrite re-scores with the given options
    calls.clear()
    script.main()
    assert calls == []
    monkeypatch.setattr(sys, "argv", argv + ["--overwrite", "--model", "other-judge"])
    script.main()
    assert len(calls) == 3 and all(call["model"] == "other-judge" for call in calls)
    judgements = json.loads((caption_qa / "captionqa_scores.json").read_text())
    assert judgements["judge_model"] == "other-judge"


def test_main_expands_glob_paths(script, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    monkeypatch.setenv("LLM_CACHE_DISABLE", "1")
    api_utils.get_llm_cache.cache_clear()
    api_utils.get_openai_client.cache_clear()
    monkeypatch.setattr(api_utils, "openai", fake_openai([]))

    results = tmp_path / "results"
    # v1_mixw is what the brackets of the first run name would match as a character class
    for run in ["v1_mix[word:0.5]", "v1_mixw", "v2"]:
        (results / run / "step1000").mkdir(parents=True)
        _write_predictions(
            results / run / "predictions-ck1000-charxiv_descriptive-validation-top_k",
            [dict(example_id="3_0", answer="My Title", charxiv_qid=1, prediction="My Title")])

    def scored_runs():
        return sorted(p.parent.parent.name for p in results.glob("*/*/charxiv_scores.json"))

    def run_main(path):
        monkeypatch.setattr(sys, "argv", ["llm_judge_everything.py", str(path)])
        script.main()

    # an existing path is literal even though it holds glob characters
    run_main(results / "v1_mix[word:0.5]" / "step1000")
    assert scored_runs() == ["v1_mix[word:0.5]"]
    run_main(results / "*" / "step1000")
    assert scored_runs() == ["v1_mix[word:0.5]", "v1_mixw", "v2"]
    with pytest.raises(FileNotFoundError, match="step2000"):
        run_main(results / "*" / "step2000")


def test_main_refuses_an_empty_predictions_file(script, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "key")
    pred_dir = tmp_path / "predictions-ck1000-charxiv_reasoning-validation-top_k"
    _write_predictions(pred_dir, [])
    monkeypatch.setattr(sys, "argv", ["llm_judge_everything.py", str(pred_dir)])
    with pytest.raises(ValueError, match="has no rows"):
        script.main()

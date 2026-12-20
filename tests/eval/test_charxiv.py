import numpy as np
import pytest
from PIL import Image

from fodi.data.academic_image_datasets import CharXiv
from fodi.data.dataset_builders.charxiv import DESCRIPTIVE_RESP_INST, build_descriptive_query, \
    build_reasoning_query, get_number_instruction
from fodi.eval import charxiv_utils
from fodi.eval.charxiv_utils import DESCRIPTIVE_GRADING_QMAP, build_descriptive_grading_query, \
    build_reasoning_grading_query, charxiv_score, extract_judge_score, score_predictions


def make_rows():
    img = Image.new("RGB", (48, 32))
    return [
        dict(
            image=img, category="cs", year="20", figure_path="images/3.jpg",
            num_subplots=1, subplot_row=0, subplot_col=0, subplot_loc=None,
            descriptive_q1=1, descriptive_q2=2, descriptive_q3=18, descriptive_q4=19,
            descriptive_a1="My Title", descriptive_a2="Time", descriptive_a3="1 by 1",
            descriptive_a4="1",
            reasoning_q="By how much does the red curve increase from t=0 to t=10?",
            reasoning_q_source=1, reasoning_a="0.25", reasoning_a_type=4,
        ),
        dict(
            image=img, category="math", year="21", figure_path="images/7.jpg",
            num_subplots=6, subplot_row=2, subplot_col=3, subplot_loc=None,
            descriptive_q1=4, descriptive_q2=11, descriptive_q3=13, descriptive_q4=16,
            descriptive_a1="0", descriptive_a2="Yes", descriptive_a3="A, B", descriptive_a4="increases",
            reasoning_q="What is the name of the curve that intersects y=x exactly three times?",
            reasoning_q_source=2, reasoning_a="P56962", reasoning_a_type=1,
        ),
        dict(
            image=img, category="cs", year="22", figure_path="images/12.jpg",
            num_subplots=3, subplot_row=0, subplot_col=0, subplot_loc="the bottom left subplot",
            descriptive_q1=10, descriptive_q2=12, descriptive_q3=14, descriptive_q4=15,
            descriptive_a1="3", descriptive_a2="Not Applicable", descriptive_a3="10", descriptive_a4="20",
            reasoning_q="What is the value of the blue curve at t=50?",
            reasoning_q_source=3, reasoning_a="1500", reasoning_a_type=3,
        ),
    ]


def patch_load_dataset(monkeypatch, rows):
    def fake_load_dataset(path, split=None, keep_in_memory=None, **kwargs):
        assert path == CharXiv.PATH
        assert split in ["validation", "test"]
        return rows
    monkeypatch.setattr("fodi.data.dataset.datasets.load_dataset", fake_load_dataset)


def test_charxiv_descriptive_dataset(monkeypatch):
    patch_load_dataset(monkeypatch, make_rows())
    ds = CharXiv("validation", mode="descriptive")
    assert len(ds) == 12

    ex = ds.get(0, np.random)
    assert ex["style"] == "eval_short_answer"
    assert ex["question"].startswith("For the current plot, what is its title?")
    assert "* Your final answer should be the most relevant title" in ex["question"]
    assert ex["metadata"]["example_id"] == "3_0"
    assert ex["metadata"]["answer"] == "My Title"
    assert ex["metadata"]["charxiv_qid"] == 1

    # Layout questions (qids 18/19) do not get a subplot prefix
    ex = ds.get(2, np.random)
    assert ex["question"] == DESCRIPTIVE_RESP_INST[18]
    assert ex["metadata"]["example_id"] == "3_2"
    assert ex["metadata"]["answer"] == "1 by 1"

    # Grid subplots are located by row/column
    ex = ds.get(4, np.random)
    assert ex["question"].startswith(
        "For the subplot at row 2 and column 3, what is the leftmost labeled tick on the x-axis?")
    assert ex["metadata"]["example_id"] == "7_0"

    # Non-grid subplots are located with the textual description
    ex = ds.get(8, np.random)
    assert ex["question"].startswith("For the bottom left subplot, how many lines are there?")

    for i in range(len(ds)):
        assert "{}" not in ds.get(i, np.random)["question"]


def test_charxiv_reasoning_dataset(monkeypatch):
    patch_load_dataset(monkeypatch, make_rows())
    ds = CharXiv("validation", mode="reasoning")
    assert len(ds) == 3

    # Answer type 4 (exact number) specifies the precision of the ground truth answer
    ex = ds.get(0, np.random)
    assert ex["question"].startswith("By how much does the red curve increase from t=0 to t=10?")
    assert "* Your final answer must be a number with 2 decimal places." in ex["question"]
    assert ex["metadata"]["example_id"] == "3"
    assert ex["metadata"]["answer"] == "0.25"
    assert ex["metadata"]["charxiv_inst_category"] == 4
    assert ex["metadata"]["raw_question"] == ex["question"].split("\n")[0].strip()

    # Answer type 1 (text in chart)
    ex = ds.get(1, np.random)
    assert "* Your final answer must be grounded to some text" in ex["question"]

    for i in range(len(ds)):
        assert "{}" not in ds.get(i, np.random)["question"]


def test_number_instruction():
    assert get_number_instruction("5") == "* Your final answer must be an exact integer."
    assert get_number_instruction("0.21") == "* Your final answer must be a number with 2 decimal places."
    assert get_number_instruction("12.5") == "* Your final answer must be a number with 1 decimal places."


def test_query_builders():
    q = build_descriptive_query(1, 0, 0, None)
    assert q.startswith("For the current plot, what is its title?")
    q = build_reasoning_query("How many?", 2, "three")
    assert q.startswith("How many?")
    assert "* If there are options in the question" in q


def test_grading_queries():
    query = build_descriptive_grading_query(1, "GT Title", "The title is X")
    assert DESCRIPTIVE_GRADING_QMAP[1] in query
    assert "It's acceptable to omit letter prefixes" in query  # the 'title' rubric
    assert "Response 1: The title is X" in query
    assert "Ground Truth 1: GT Title" in query
    assert "extract_answer_T1, score_T1" in query
    assert "<|" not in query

    query = build_reasoning_grading_query("Q?", 2, "GT", "some response")
    assert "* Question: Q?" in query
    assert "* Ground Truth: GT" in query
    assert "* Response: some response" in query
    assert "<|" not in query


def test_extract_judge_score():
    assert extract_judge_score('{"extract_answer_T1": "x", "score_T1": 1}', "score_T1")
    assert not extract_judge_score('{"extract_answer_T1": "x", "score_T1": 0}', "score_T1")
    # Malformed json from the judge falls back to regex extraction
    assert extract_judge_score('{"extract_answer": "x", "score": 1', "score")
    assert not extract_judge_score("no json at all", "score")


def test_charxiv_score(monkeypatch):
    queries = []

    def fake_chat_response(prompt, api_key, **kwargs):
        queries.append(prompt)
        return '{"extract_answer_T1": "x", "score_T1": 1}' if "score_T1" in prompt \
            else '{"extract_answer": "x", "score": 0}'

    monkeypatch.setattr(charxiv_utils, "get_chat_response", fake_chat_response)

    descriptive_md = dict(example_id="3_0", answer="My Title", charxiv_qid=1)
    assert charxiv_score(descriptive_md, "The title is My Title", "fake-key")
    assert "Ground Truth 1: My Title" in queries[-1]

    reasoning_md = dict(
        example_id="3", answer="0.25", charxiv_inst_category=4, raw_question="How much?")
    assert not charxiv_score(reasoning_md, "0.5", "fake-key")
    assert "* Ground Truth: 0.25" in queries[-1]

    assert not charxiv_score(descriptive_md, "", "fake-key")


def test_score_predictions(monkeypatch):
    calls = []

    def fake_chat_response(prompt, api_key, **kwargs):
        calls.append((prompt, kwargs))
        return '{"extract_answer_T1": "x", "score_T1": 1}' if "score_T1" in prompt \
            else '{"extract_answer": "x", "score": 0}'

    monkeypatch.setattr(charxiv_utils, "get_chat_response", fake_chat_response)
    rows = [
        dict(example_id="3_0", answer="My Title", charxiv_qid=1,
             prediction="The title is\nMy Title"),
        dict(example_id="3", answer="0.25", charxiv_inst_category=4, raw_question="How much?",
             prediction="0.5"),
        dict(example_id="7", answer="P56962", charxiv_inst_category=1, raw_question="Which?",
             prediction=""),
    ]
    results = score_predictions(rows, "judge", "fake-key", concurrency=2)
    assert results["n_examples"] == 3
    assert results["average"] == dict(score=pytest.approx(100 / 3))
    assert [ex["correct"] for ex in results["examples"]] == [True, False, False]
    assert results["examples"][0]["example_id"] == "3_0"

    # the judge sees the full response; an empty prediction is scored without a call
    assert len(calls) == 2
    assert all(kwargs["model"] == "judge" for _, kwargs in calls)
    assert any("Response 1: The title is\nMy Title\nGround Truth 1: My Title" in prompt
               for prompt, _ in calls)

    assert score_predictions(rows, "judge", "fake-key", limit=1)["average"] == dict(score=100)
    with pytest.raises(ValueError, match="no prediction rows"):
        score_predictions([], "judge", "fake-key")


def test_charxiv_eval_wiring(monkeypatch):
    from fodi.eval.eval_utils import get_evaluator, get_default_max_tokens
    from fodi.data.get_dataset import get_dataset_by_name

    for name in ["charxiv_descriptive", "charxiv_reasoning"]:
        # the official judge runs offline (scripts/llm_judge_everything.py), only proxies in-loop
        assert get_evaluator(name).vqa_eval == "relaxed_correctness,em"
        assert get_default_max_tokens(name) == 256

    patch_load_dataset(monkeypatch, make_rows())
    ds = get_dataset_by_name("charxiv_descriptive", "validation")
    assert isinstance(ds, CharXiv) and ds.mode == "descriptive"
    ds = get_dataset_by_name("charxiv_reasoning", "test")
    assert isinstance(ds, CharXiv) and ds.mode == "reasoning"

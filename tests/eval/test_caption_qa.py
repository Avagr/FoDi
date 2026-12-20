import json
import random
from types import SimpleNamespace

import pytest
from PIL import Image

import fodi.eval.api_utils as api_utils
from fodi.data.academic_image_datasets import CaptionQa
from fodi.data.get_dataset import get_dataset_by_name
from fodi.eval.captionqa_utils import (
    CANNOT_ANSWER_TEXT, SYSTEM_PROMPT, extract_letter, is_yesno_question, score_predictions,
    score_question, shown_options,
)
from fodi.eval.eval_utils import get_default_max_tokens, get_evaluation, get_evaluator


def _img(color):
    return Image.new("RGB", (4, 4), color)


def _q(question, choices, answer, category=("Cat - Sub",), source="gpt4o"):
    return dict(question=question, choices=list(choices), answer=answer,
                category=list(category), source=source)


SPLIT_ROWS = {
    "natural": [
        dict(id="nat_001", domain="natural", images=[_img("red")], image_paths=["images/1.jpg"],
             questions=[
                 _q("What color is the cat?", ["Red", "Blue", "Green", "Black"], "Black",
                    category=("Attribute - Color",)),
                 _q("Is the scene indoors or outdoors?", ["Indoors", "Outdoors"], "Indoors"),
                 _q("Broken question with one choice", ["Only"], "Only"),
             ]),
        dict(id="nat_002", domain="natural", images=[_img("green")], image_paths=["images/2.jpg"],
             questions=[
                 _q("Which direction does the arrow point?", ["North", "Yesterday"], "North"),
                 _q("What is depicted?", ["A tree", "A car"], "A boat"),
             ]),
    ],
    "document": [
        dict(id="doc_001", domain="document", images=[_img("white")], image_paths=["images/1.jpg"],
             questions=[
                 _q("What is the table's title?", ["Sales", "Costs", "Totals"], "Sales",
                    category=("Text - Title",)),
             ]),
    ],
    "ecommerce": [
        dict(id="ecom_001", domain="ecommerce", images=[_img("blue")], image_paths=["images/1.jpg"],
             questions=[
                 _q("Which brand is shown?", ["Acme", "Zenith"], "Zenith"),
             ]),
    ],
    "embodiedai": [
        dict(id="emb_001", domain="embodiedai",
             images=[_img("black"), _img("gray"), _img("yellow")],
             image_paths=["images/1-1.jpg", "images/1-2.jpg", "images/1-3.jpg"],
             questions=[
                 _q("What object is on the table?", ["Cup", "Plate", "Fork", "Knife"], "Cup",
                    category=("Perception - Object Recognition", "Extra - Tag")),
             ]),
    ],
}

# What the official protocol should decide per question, spelled out by hand so
# the tests do not depend on the implementation under test.
EXPECTED_QUESTIONS = {
    ("nat_001", 0): dict(cannot=True, gt=3),
    ("nat_001", 1): dict(cannot=False, gt=0),   # "Is ..." starter, no Cannot option
    ("nat_001", 2): dict(cannot=True, gt=0, skipped=True),   # single choice
    ("nat_002", 0): dict(cannot=False, gt=0),   # "North"/"Yesterday" substring trap
    ("nat_002", 1): dict(cannot=True, gt=None, skipped=True),  # answer matches no choice
    ("doc_001", 0): dict(cannot=True, gt=0),
    ("ecom_001", 0): dict(cannot=True, gt=1),
    ("emb_001", 0): dict(cannot=True, gt=0),
}

ALL_ORDER = ["natural", "document", "ecommerce", "embodiedai"]


def expected_permutations(skips_consume_randomness=False):
    """Independent replay of the official shared shuffle RNG over the fake rows"""
    rng = random.Random(0)
    perms = {}
    for split in ALL_ORDER:
        for row in SPLIT_ROWS[split]:
            for q_idx, q in enumerate(row["questions"]):
                info = EXPECTED_QUESTIONS[(row["id"], q_idx)]
                if info.get("skipped") and not skips_consume_randomness:
                    continue
                n = len(q["choices"]) + (1 if info["cannot"] else 0)
                perm = list(range(n))
                rng.shuffle(perm)
                if not info.get("skipped"):
                    perms[(row["id"], q_idx)] = perm
    return perms


@pytest.fixture()
def fake_hub(monkeypatch):
    calls = []

    def fake_load_dataset(path, *args, split=None, keep_in_memory=None, **kwargs):
        calls.append(dict(path=path, split=split))
        if split == "all":  # the HF magic keyword concatenates the splits in order
            return [row for s in ALL_ORDER for row in SPLIT_ROWS[s]]
        return list(SPLIT_ROWS[split])

    monkeypatch.setattr("fodi.data.dataset.datasets.load_dataset", fake_load_dataset)
    monkeypatch.setattr(
        "fodi.data.academic_image_datasets.datasets.load_dataset", fake_load_dataset)
    return calls


def test_dataset(fake_hub):
    ds = CaptionQa("all")
    assert len(ds) == 5
    assert fake_hub == [dict(path=CaptionQa.PATH, split="all")]

    ex = ds.get(0, None)
    assert isinstance(ex["image"], Image.Image)
    assert ex["message_list"] == [dict(text="", style="long_caption")]
    metadata = ex["metadata"]
    assert metadata["example_id"] == "nat_001"
    assert metadata["example_index"] == 0
    assert metadata["domain"] == "natural"
    assert metadata["n_images"] == 1
    # everything the offline scorer needs survives SavePredictions' scalar filter
    assert all(isinstance(v, (str, int, float)) for v in metadata.values())

    questions = json.loads(metadata["questions_json"])
    assert len(questions) == 3
    for q_idx, q in enumerate(questions):
        info = EXPECTED_QUESTIONS[("nat_001", q_idx)]
        assert q["cannot_option"] == info["cannot"]
        assert q["gt_index"] == info["gt"]
        assert (q["perm"] is None) == info.get("skipped", False)
    assert questions[0]["choices"] == ["Red", "Blue", "Green", "Black"]
    assert questions[0]["n_original_choices"] == 4
    assert len(questions[0]["perm"]) == 5   # the Cannot option is shuffled too
    assert len(questions[1]["perm"]) == 2
    assert questions[0]["category"] == ["Attribute - Color"]

    # multi-image rows keep the image list and get the official multi-view prefix
    ex = ds.get(4, None)
    assert isinstance(ex["image"], list) and len(ex["image"]) == 3
    assert ex["message_list"] == [dict(
        text="", style="long_caption",
        question="You are viewing 3 related images. Describe every image in detail.")]
    assert ex["metadata"]["n_images"] == 3


def test_rejects_unknown_split(fake_hub):
    with pytest.raises(AssertionError):
        CaptionQa("validation")


def test_permutation_replay(fake_hub):
    expected = expected_permutations()
    assert CaptionQa("all").permutations == expected
    # sanity-check that the expected replay is sensitive to the official skip
    # rule: shuffling the skipped questions too would drift every later perm
    assert expected_permutations(skips_consume_randomness=True) != expected


def test_per_split_perms_match_all_order(fake_hub):
    # single-split instances load the preceding splits to advance the RNG, so
    # their permutations match an official `--split all` run
    all_perms = CaptionQa("all").permutations
    for split in ["document", "embodiedai"]:
        ids = {row["id"] for row in SPLIT_ROWS[split]}
        expected = {k: v for k, v in all_perms.items() if k[0] in ids}
        assert CaptionQa(split).permutations == expected
    # each instance loads its own split first, then exactly the preceding splits
    assert [c["split"] for c in fake_hub] == [
        "all", "document", "natural", "embodiedai", "natural", "document", "ecommerce"]


def test_yesno_heuristic():
    assert is_yesno_question("Are there clouds?", ["Yes", "No"])
    # substring matching: "North" contains "no", "Yesterday" contains "yes"
    assert is_yesno_question("Which direction?", ["North", "Yesterday"])
    # auxiliary-verb starters count even when the choices are not Yes/No
    assert is_yesno_question("Is the scene indoors or outdoors?", ["Indoors", "Outdoors"])
    assert is_yesno_question("  should we?  ", ["Sure", "Never"])
    assert not is_yesno_question("Which way is up?", ["Up", "Down", "Sideways"])
    assert not is_yesno_question("Island or mainland?", ["Island", "Mainland"])


def test_extract_letter():
    assert extract_letter("C", 4) == "C"
    assert extract_letter("Answer: B", 4) == "B"
    assert extract_letter("</think>\nB", 4) == "B"
    assert extract_letter("The answer is (A).", 4) == "A"
    # everything before the first newline is dropped, official quirk included
    assert extract_letter("A\nbecause it fits", 4) is None
    assert extract_letter("E", 4) is None      # out of range for 4 options
    assert extract_letter("E", 5) == "E"
    assert extract_letter("2", 4) == "B"       # 1-indexed digit fallback
    assert extract_letter("", 4) is None
    assert extract_letter("no letter here", 4) is None


def _payload(question="Q?", choices=("a", "b", "c", "d"), gt_index=0, cannot=True, perm=None,
             category=("Cat - Sub",)):
    choices = list(choices)
    return dict(question=question, choices=choices, answer=choices[gt_index],
                gt_index=gt_index, category=list(category), source="gpt4o",
                cannot_option=cannot, perm=perm, n_original_choices=len(choices))


def test_score_question():
    q = _payload(perm=[4, 3, 2, 1, 0])  # shown: [Cannot, d, c, b, a]
    assert shown_options(q) == [CANNOT_ANSWER_TEXT, "d", "c", "b", "a"]

    scored = score_question(q, "E")     # -> original index 0 == gt
    assert scored == dict(parsed_letter="E", orig_index=0,
                          is_correct=True, is_cannot_answer=False, score=1.0)
    scored = score_question(q, "A")     # -> the Cannot option: 1/K + 0.05, K excludes it
    assert scored["is_cannot_answer"] and not scored["is_correct"]
    assert scored["score"] == pytest.approx(1 / 4 + 0.05)
    assert score_question(q, "B")["score"] == 0.0
    assert score_question(q, "gibberish") == dict(
        parsed_letter=None, orig_index=None, is_correct=False, is_cannot_answer=False, score=0.0)

    yesno = _payload(choices=("Yes", "No"), gt_index=0, cannot=False, perm=[1, 0])
    assert shown_options(yesno) == ["No", "Yes"]
    assert score_question(yesno, "B")["is_correct"]
    assert score_question(yesno, "A")["score"] == 0.0
    two_way = _payload(choices=("Sales", "Costs"), gt_index=0, cannot=True, perm=[2, 0, 1])
    assert score_question(two_way, "A")["score"] == pytest.approx(1 / 2 + 0.05)


def test_eval_wiring(fake_hub):
    assert get_default_max_tokens("caption_qa") == 512
    # save-predictions-only evaluator; the QA stage runs offline over the predictions
    assert not get_evaluator("caption_qa").vqa_eval
    evaluation = get_evaluation("caption_qa:all", seq_len=4096, max_examples=None)
    assert evaluation.data.dataset == "caption_qa"
    assert evaluation.data.split == "all"
    assert evaluation.max_new_tokens == 512
    # the default eval split names fall back to the all-domains split
    assert get_dataset_by_name("caption_qa", "validation").split == "all"


@pytest.fixture()
def no_llm_cache(monkeypatch):
    monkeypatch.setenv("LLM_CACHE_DISABLE", "1")
    api_utils.get_llm_cache.cache_clear()
    yield
    api_utils.get_llm_cache.cache_clear()


def test_score_predictions_end_to_end(fake_hub, no_llm_cache):
    ds = CaptionQa("all")
    rows = [dict(ds.get(i, None)["metadata"], prediction=f"A caption of image {i}.",
                 prompt="long_caption:")
            for i in range(len(ds))]

    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        message = SimpleNamespace(content="A")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    results = score_predictions(rows, model="fake-judge", client=client, concurrency=1)

    judgeable = [(row_id, q_idx) for (row_id, q_idx), info in EXPECTED_QUESTIONS.items()
                 if not info.get("skipped")]
    assert results["n_examples"] == 5
    assert results["n_questions"] == len(judgeable) == len(calls)
    assert results["n_skipped_questions"] == 2

    # the judge is called one question at a time with the official prompts
    first = calls[0]
    assert first["model"] == "fake-judge"
    assert first["temperature"] == 0.0
    assert first["max_tokens"] == 4
    assert first["n"] == 1
    assert first["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
    user = first["messages"][1]["content"]
    assert user.startswith("Caption:\nA caption of image 0.\n\nQuestion:\nWhat color is the cat?")
    q0 = json.loads(rows[0]["questions_json"])[0]
    for i, option in enumerate(shown_options(q0)):
        assert f"{'ABCDE'[i]}. {option}" in user
    assert user.endswith("Answer:")

    # answering "A" always picks each question's perm[0] option; verify against
    # a hand-rolled expectation independent of score_question
    expected_scored = {}
    for row in rows:
        for q_idx, q in enumerate(json.loads(row["questions_json"])):
            if q["perm"] is None:
                continue
            options = q["choices"] + ([CANNOT_ANSWER_TEXT] if q["cannot_option"] else [])
            picked = options[q["perm"][0]]
            if picked == CANNOT_ANSWER_TEXT:
                score = 1 / len(q["choices"]) + 0.05
            else:
                score = 1.0 if q["perm"][0] == q["gt_index"] else 0.0
            expected_scored[(row["example_id"], q_idx)] = score
    by_key = {(ex["example_id"], ex["q_idx"]): ex for ex in results["examples"]}
    assert set(by_key) == set(expected_scored)
    for key, score in expected_scored.items():
        assert by_key[key]["score"] == pytest.approx(score)
        assert by_key[key]["judge_response"] == "A"

    assert set(results["domains"]) == set(ALL_ORDER)
    assert results["domains"]["natural"]["n_questions"] == 3
    assert set(results["categories"]) == {
        "Attribute - Color", "Cat - Sub", "Text - Title", "Perception - Object Recognition"}

    # aggregates are *100; macro_score averages the per-domain micro scores
    n = len(expected_scored)
    micro = 100 * sum(expected_scored.values()) / n
    assert results["average"]["score"] == pytest.approx(micro)
    domain_scores = [results["domains"][d]["score"] for d in ALL_ORDER]
    assert results["average"]["macro_score"] == pytest.approx(sum(domain_scores) / 4)
    for domain in ALL_ORDER:
        assert results["average"][f"{domain}_score"] == \
            pytest.approx(results["domains"][domain]["score"])
    assert 0 <= results["average"]["accuracy"] <= 100
    assert 0 <= results["average"]["cannot_answer_rate"] <= 100


def test_score_predictions_limit(fake_hub, no_llm_cache):
    ds = CaptionQa("all")
    rows = [dict(ds.get(i, None)["metadata"], prediction="cap") for i in range(len(ds))]
    create = lambda **kw: SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="A"))])
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    results = score_predictions(rows, model="fake-judge", client=client, concurrency=1, limit=1)
    assert results["n_examples"] == 1
    assert results["n_questions"] == 2   # nat_001: two judgeable, one skipped
    assert results["n_skipped_questions"] == 1
    assert set(results["domains"]) == {"natural"}
    assert results["average"]["macro_score"] == pytest.approx(results["domains"]["natural"]["score"])

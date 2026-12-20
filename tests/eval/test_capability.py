"""CAPability image views: the dataset over the hub's files, the official judge prompts and
scoring, the wiring (hand-written files and a fake judge, no downloads)"""
import importlib.util
import json
from pathlib import Path

import pytest

from fodi.data.academic_image_datasets import CAPability
from fodi.data.get_dataset import get_dataset_by_name, get_dataset_class_by_name
from fodi.eval import capability_utils
from fodi.eval.capability_utils import (
    CLOSING, IMAGE_CAPTION_PROMPT, IMAGE_VIEWS, SYSTEM_PROMPTS, build_judge_prompt, judge_caption,
    parse_annotation, parse_judge_reply, score_predictions, view_metrics,
)
from fodi.eval.eval_utils import get_default_max_tokens, get_evaluation, get_evaluator

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _row(view, ix, annotation, ext="jpg"):
    return dict(file_id=f"{view}_{ix}", file_path=f"data/{view}/{view}_{ix}.{ext}",
                annotation=annotation, task=view, data_type="image")


# The hub's annotation rows: strings, a one-item JSON object for the number and colour views
ROWS = {
    "object_category": [_row("object_category", 0, "ladder")],
    "object_number": [_row("object_number", 0, json.dumps({"red birdcage": 2})),
                      _row("object_number", 1, json.dumps({"UCS logo": 2}), ext="png")],
    "object_color": [_row("object_color", 0, json.dumps({"hair": "golden"}))],
    "spatial_relation": [_row("spatial_relation", 0, "The contrail is to the left of the building")],
    "scene": [_row("scene", 0, "by the lake")],
    "camera_angle": [_row("camera_angle", 0, "level angle", ext="jpeg")],
    "OCR": [_row("OCR", 0, "葛根粉"), _row("OCR", 1, "2024")],
    "style": [_row("style", 0, "realistic", ext="webp")],
    "character_identification": [
        _row("character_identification", 0, 'Hermione Granger in the movie "Harry Potter"')],
}


def write_annotations(root, rows=ROWS):
    (root / "annotations").mkdir(parents=True, exist_ok=True)
    for view, view_rows in rows.items():
        with open(root / "annotations" / f"{view}.jsonl", "w", encoding="utf-8") as f:
            for row in view_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


def test_dataset(monkeypatch, tmp_path):
    write_annotations(tmp_path)
    monkeypatch.setattr(CAPability, "SRC_DIR", str(tmp_path))
    ds = CAPability("test")
    assert len(ds) == 11
    examples = [ds.get(i, None) for i in range(len(ds))]
    # the official view order, every row of a view before the next
    assert [ex["metadata"]["view"] for ex in examples] == \
        [view for view in IMAGE_VIEWS for _ in ROWS[view]]

    ex = examples[1]
    assert ex["image"] == str(tmp_path / "data" / "object_number" / "object_number_0.jpg")
    assert ex["question"] == IMAGE_CAPTION_PROMPT
    assert ex["style"] == "long_caption"
    assert ex["metadata"] == dict(
        example_id="object_number_0", view="object_number", annotation='{"red birdcage": 2}')
    assert examples[2]["image"].endswith("object_number_1.png")
    # a numeric-looking OCR text stays text, and predictions.json keeps only scalar metadata
    assert examples[8]["metadata"]["annotation"] == "2024"
    assert all(isinstance(ex["metadata"]["annotation"], str) for ex in examples)
    with pytest.raises(AssertionError):
        CAPability("validation")


def test_dataset_rejects_a_row_of_another_view(monkeypatch, tmp_path):
    rows = dict(ROWS, scene=[dict(_row("scene", 0, "park"), task="event")])
    write_annotations(tmp_path, rows)
    monkeypatch.setattr(CAPability, "SRC_DIR", str(tmp_path))
    with pytest.raises(ValueError, match="scene_0 is tagged event/image"):
        CAPability("test")


def test_dataset_subsample_keeps_one_in_k_images_of_every_view(monkeypatch, tmp_path):
    rows = {view: [_row(view, i, "x") for i in range(5)] for view in IMAGE_VIEWS}
    write_annotations(tmp_path, rows)
    monkeypatch.setattr(CAPability, "SRC_DIR", str(tmp_path))
    ds = get_dataset_by_name("capability_1in2", "test")
    examples = [ds.get(i, None)["metadata"] for i in range(len(ds))]
    # ceil(5 / 2) per view, in the view order
    assert [ex["view"] for ex in examples] == [view for view in IMAGE_VIEWS for _ in range(3)]
    assert len({ex["example_id"] for ex in examples}) == len(examples)
    # the same draw every time, so every model sees the same images
    again = get_dataset_by_name("capability_1in2", "test")
    assert [again.get(i, None)["metadata"]["example_id"] for i in range(len(again))] == \
        [ex["example_id"] for ex in examples]
    assert len(get_dataset_by_name("capability_1in1", "test")) == 45
    assert len(get_dataset_by_name("capability", "test")) == 45
    with pytest.raises(ValueError, match="subsample"):
        CAPability("test", subsample=0)
    # the task wiring follows the full run's
    assert not get_evaluator("capability_1in2").vqa_eval
    assert get_default_max_tokens("capability_1in2") == 512
    assert get_evaluation("capability_1in2", seq_len=2048, max_examples=None).data.split == "test"


def test_caption_prompt():
    lines = IMAGE_CAPTION_PROMPT.split("\n")
    assert lines[0] == "Please describe the image in detail. Your description should follow these rules:"
    assert [line[:2] for line in lines[1:7]] == ["a)", "b)", "c)", "d)", "e)", "f)"]
    assert len(lines) == 8 and lines[7].endswith("in list form. Your description:")


def test_parse_annotation():
    assert parse_annotation("object_number", '{"red birdcage": 2}') == ("red birdcage", 2)
    assert parse_annotation("object_color", '{"hair": "golden"}') == ("hair", "golden")
    assert parse_annotation("OCR", "2024") == "2024"
    for view, bad in [("object_number", "2"), ("object_number", '{"a": 1, "b": 2}'),
                      ("object_number", '{"a": "two"}'), ("object_number", '{"a": true}'),
                      ("object_color", '{"a": 1}'), ("object_color", "golden")]:
        with pytest.raises(ValueError):
            parse_annotation(view, bad)


def test_object_number_prompt_is_the_official_one():
    system, user = build_judge_prompt(
        "object_number", "Two red birdcages hang from a hook.", '{"red birdcage": 2}')
    assert system == SYSTEM_PROMPTS["object_number"]
    assert user == (
        "Given an image caption and the number of an object with format {object: number} as follows:\n"
        "Image Caption: Two red birdcages hang from a hook.\n"
        "Object Number: {red birdcage: 2}\n"
        "Please analyze the image caption. Determine whether the provided object number is correctly described in the caption, and explain why. You may need to count in the caption to determine how many the provided objects it describes.\n"
        "Give score of 0 if the caption does not mention the specific number of provided object (including the use of words such as 'some' and 'various' in the caption rather than giving specific numbers) or not mention the provided object. Give score of 1 if the caption counts the provided object correctly. Give score only of -1 if the caption counts the wrong number of the provided object.\n"
        "Output a JSON formed as:\n"
        '{"object_number": "copy the provided {object: number} here", "score": "put your score here",  "reason": "give your reason here"}\n'
        "DO NOT PROVIDE ANY OTHER OUTPUT TEXT OR EXPLANATION. Only output the JSON. Do not add Markdown syntax. Output:")


def test_camera_angle_prompt_is_the_official_one():
    system, user = build_judge_prompt("camera_angle", "A low-angle shot of a tower.", "low angle")
    assert system == SYSTEM_PROMPTS["camera_angle"]
    assert user == (
        "Given an image caption, your task is to determine which kind of camera angles is included in the caption.\n"
        "Image Caption: A low-angle shot of a tower.\n"
        "Please analyze the image caption and classify the descriptions of camera angles into the following categories: ['level angle', 'high angle', 'low angle', 'dutch angle']\n"
        "Here are the explanations of each category: level angle: Horizontal shooting of the subject (flat shot)\n"
        "high angle: Shooting from above the subject (overhead shot)\n"
        "low angle: Shooting from below the subject (upward shot)\n"
        "dutch angle: The lens has a certain angle of deflection along the central axis, making the horizon crooked\n"
        "If the caption explicitly mentions one or some of the above camera angle categories, write the result of the categories with a python list format into the 'pred' value of the json string. You should only search the descriptions about the camera angle. If there is no description of the camera angle in the image caption or the description does not belong to any of the above categories, write 'N/A' into the 'pred' value of the json string.\n"
        "Output a JSON formed as:\n"
        '{"pred": "put your predicted category as a python list here", "reason": "give your reason here"}\n'
        "DO NOT PROVIDE ANY OTHER OUTPUT TEXT OR EXPLANATION. Only output the JSON. Do not add Markdown syntax. Output:")


@pytest.mark.parametrize("view, annotation, label, fact", [
    ("object_category", "ladder", "Object", "ladder"),
    ("object_color", '{"hair": "golden"}', "Object Color", "{hair: golden}"),
    ("spatial_relation", "The cat is left of the dog", "Spatial Relationship", "The cat is left of the dog"),
    ("scene", "park", "Scene", "park"),
    ("OCR", "2024", "OCR Text", "2024"),
    ("character_identification", "Havel", "name", "Havel"),
])
def test_fact_prompts(view, annotation, label, fact):
    system, user = build_judge_prompt(view, "A caption.", annotation)
    assert system == SYSTEM_PROMPTS[view]
    lines = user.split("\n")
    assert lines[1] == "Image Caption: A caption."
    assert lines[2] == f"{label}: {fact}"
    assert lines[-3] == "Output a JSON formed as:"
    assert lines[-2].startswith('{"%s": ' % view) and '"score"' in lines[-2]
    assert lines[-1] == CLOSING


def test_style_prompt_and_unknown_view():
    _, user = build_judge_prompt("style", "An oil painting.", "impressionism art")
    assert ("into the following categories: ['realistic', 'animated', 'special effect', "
            "'old-fashioned', 'pixel art', 'sketch art', 'abstract art', 'impressionism art', "
            "'cubism art']\n") in user
    assert "Focus more on the artistic style part in the caption." in user
    with pytest.raises(ValueError, match="unknown CAPability image view 'event'"):
        build_judge_prompt("event", "A caption.", "a man waves")


def test_parse_fact_replies():
    assert parse_judge_reply(
        "object_category", '{"object_category": "ladder", "score": "1", "reason": "named"}', "ladder") == 1
    assert parse_judge_reply("OCR", '{"OCR": "2024", "score": -1, "reason": "misread"}', "2024") == -1
    assert parse_judge_reply(
        "scene", '```json\n{"scene": "park", "score": 0, "reason": ""}\n```', "park") == 0
    assert parse_judge_reply(
        "scene", 'Sure:\n```\n{"scene": "park", "score": "0", "reason": ""}\n```', "park") == 0
    for bad in ['{"score": 2}', '{"score": "yes"}', '{"score": true}', '{"reason": "no score"}',
                '[1]', 'not json', "{'score': 1}"]:
        with pytest.raises(ValueError):
            parse_judge_reply("scene", bad, "park")


def test_parse_classification_replies():
    assert parse_judge_reply("camera_angle", '{"pred": ["low angle"], "reason": ""}', "low angle") == 1
    assert parse_judge_reply("camera_angle", '{"pred": ["low angle"], "reason": ""}', "high angle") == -1
    assert parse_judge_reply("camera_angle", '{"pred": "N/A", "reason": ""}', "high angle") == 0
    assert parse_judge_reply("camera_angle", '{"pred": ["N/A"], "reason": ""}', "high angle") == 0
    # the list as text (what the judge is asked for), a bare name, the explanation copied back
    assert parse_judge_reply(
        "style", '{"pred": "[\'realistic\', \'animated\']", "reason": ""}', "animated") == 1
    assert parse_judge_reply("style", '{"pred": "realistic", "reason": ""}', "animated") == -1
    assert parse_judge_reply(
        "style", '{"pred": ["pixel art: Retro digital art using blocky pixels for a nostalgic, '
                 'low-res look."], "reason": ""}', "pixel art") == 1
    # an empty list is not N/A: -1, as in the official code
    assert parse_judge_reply("camera_angle", '{"pred": [], "reason": ""}', "low angle") == -1
    for bad in ['{"pred": ["sideways"], "reason": ""}', '{"pred": 3}', '{"reason": "no pred"}',
                '{"pred": {"a": 1}}']:
        with pytest.raises(ValueError):
            parse_judge_reply("camera_angle", bad, "low angle")


def test_view_metrics():
    m = view_metrics([1, 1, 0, -1])
    assert (m["n_items"], m["n_hit"], m["n_correct"]) == (4, 3, 2)
    assert m["precision"] == pytest.approx(200 / 3)
    assert m["recall"] == pytest.approx(50)
    assert m["hit_rate"] == pytest.approx(75)
    assert m["f1"] == pytest.approx(2 * (200 / 3) * 50 / (200 / 3 + 50))
    # nothing mentioned: the official code divides by zero
    assert view_metrics([0, 0]) == dict(
        precision=0.0, recall=0.0, hit_rate=0.0, f1=0.0, n_items=2, n_hit=0, n_correct=0)
    assert view_metrics([-1])["precision"] == 0.0
    assert view_metrics([-1])["hit_rate"] == 100


def test_judge_caption_retries_unusable_replies(monkeypatch):
    good = '{"scene": "park", "score": "1", "reason": ""}'
    replies = iter(["nonsense", '{"score": 5}', good])
    calls = []

    def fake_chat_response(prompt, api_key, **kwargs):
        reply = next(replies)
        calls.append((prompt, kwargs, reply))
        return reply

    monkeypatch.setattr(capability_utils, "get_chat_response", fake_chat_response)
    assert judge_caption("scene", "A park.", "park", "key", "judge") == (1, good)
    assert len(calls) == 3
    prompt, kwargs, _ = calls[0]
    assert prompt.startswith("Given an image caption and a scene as follows:\n"
                             "Image Caption: A park.\nScene: park\n")
    assert kwargs["system_prompt"] == SYSTEM_PROMPTS["scene"]
    assert kwargs["model"] == "judge"
    assert kwargs["patience"] == 5
    # unusable replies are kept out of the judge cache
    with pytest.raises(ValueError):
        kwargs["validate"](["nonsense"])
    assert kwargs["validate"]([good])

    monkeypatch.setattr(capability_utils, "get_chat_response", lambda prompt, api_key, **kw: "no json")
    assert judge_caption("scene", "A park.", "park", "key", "judge", max_retries=2) == (None, "no json")
    # an empty caption mentions nothing and is not sent to the judge
    monkeypatch.setattr(capability_utils, "get_chat_response",
                        lambda *args, **kw: pytest.fail("the judge was called"))
    assert judge_caption("scene", "", "park", "key", "judge") == (0, "")


def fake_judge(prompt, api_key, **kwargs):
    """Fact views: 1 when the caption names the fact, -1 when it says 'wrong', else 0; camera
    angle: the angles the caption names"""
    caption = prompt.split("Image Caption: ", 1)[1].split("\n", 1)[0]
    if "camera angles" in prompt.split("\n", 1)[0]:
        angles = [a for a in ["level angle", "high angle", "low angle", "dutch angle"] if a in caption]
        return json.dumps(dict(pred=angles or "N/A", reason=""))
    fact = prompt.split("\n")[2].split(": ", 1)[1]
    if "wrong" in caption:
        score = -1
    elif fact.strip("{}").split(":")[0] in caption:
        score = 1
    else:
        score = 0
    return json.dumps(dict(score=score, reason=""))


def _pred(view, ix, annotation, prediction):
    return dict(example_id=f"{view}_{ix}", view=view, annotation=annotation, prediction=prediction)


def test_score_predictions(monkeypatch):
    monkeypatch.setattr(capability_utils, "get_chat_response", fake_judge)
    rows = [
        _pred("object_category", 0, "ladder", "A ladder leans on a wall."),        # 1
        _pred("object_category", 1, "arch", "A stone wall."),                     # 0
        _pred("object_category", 2, "stain", "A wrong stain."),                   # -1
        _pred("object_category", 3, "lamp", ""),                                  # 0, no call
        _pred("object_number", 0, '{"red birdcage": 2}', "Two red birdcage hang."),  # 1
        _pred("camera_angle", 0, "low angle", "Shot from a low angle."),          # 1
        _pred("camera_angle", 1, "high angle", "A level angle view."),            # -1
        _pred("camera_angle", 2, "dutch angle", "A tower."),                      # 0
    ]
    results = score_predictions(rows, "judge", "key", concurrency=2)
    assert (results["n_examples"], results["n_scored"], results["n_failed"]) == (8, 8, 0)
    assert [ex["score"] for ex in results["examples"]] == [1, 0, -1, 0, 1, 1, -1, 0]
    assert results["examples"][3]["judge_reply"] == ""

    oc = results["views"]["object_category"]
    assert (oc["n_items"], oc["n_hit"], oc["n_correct"], oc["n_failed"]) == (4, 2, 1, 0)
    assert (oc["precision"], oc["recall"], oc["hit_rate"]) == (50, 25, 50)
    assert oc["f1"] == pytest.approx(2 * 50 * 25 / 75)
    assert results["views"]["object_number"]["f1"] == 100
    ca = results["views"]["camera_angle"]
    assert ca["precision"] == 50
    assert ca["recall"] == pytest.approx(100 / 3)
    assert ca["hit_rate"] == pytest.approx(200 / 3)
    assert list(results["views"]) == ["object_category", "object_number", "camera_angle"]

    average = results["average"]
    assert average["f1"] == pytest.approx((oc["f1"] + 100 + ca["f1"]) / 3)
    assert average["precision"] == pytest.approx((50 + 100 + 50) / 3)
    assert average["object_number_f1"] == 100
    assert average["camera_angle_f1"] == pytest.approx(ca["f1"])
    assert set(average) == {"precision", "recall", "hit_rate", "f1",
                            "object_category_f1", "object_number_f1", "camera_angle_f1"}


def test_score_predictions_failures_limit_and_bad_rows(monkeypatch):
    monkeypatch.setattr(
        capability_utils, "get_chat_response",
        lambda prompt, api_key, **kw: "no json" if "Scene: " in prompt else '{"score": 1}')
    rows = [_pred("scene", 0, "park", "A park."), _pred("OCR", 0, "2024", "The sign says 2024.")]
    results = score_predictions(rows, "judge", "key", concurrency=1)
    assert (results["n_scored"], results["n_failed"]) == (1, 1)
    assert results["failures"] == [dict(
        example_id="scene_0", view="scene", annotation="park", prediction="A park.",
        judge_reply="no json")]
    assert list(results["views"]) == ["OCR"]
    assert results["average"] == dict(precision=100, recall=100, hit_rate=100, f1=100, OCR_f1=100)
    # --limit keeps the first rows only; nothing scored means no averages
    limited = score_predictions(rows, "judge", "key", limit=1)
    assert (limited["n_examples"], limited["n_failed"], limited["average"]) == (1, 1, {})

    with pytest.raises(ValueError, match="no prediction rows"):
        score_predictions([], "judge", "key")
    with pytest.raises(ValueError, match="lacks \\['annotation'\\]"):
        score_predictions([dict(example_id="x", view="scene", prediction="p")], "judge", "key")
    with pytest.raises(ValueError, match="has view 'event'"):
        score_predictions([_pred("event", 0, "a man waves", "A man.")], "judge", "key")


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_wiring(monkeypatch, tmp_path):
    assert not get_evaluator("capability").vqa_eval
    assert get_default_max_tokens("capability") == 512
    assert get_evaluation("capability", seq_len=2048, max_examples=None).data.split == "test"
    write_annotations(tmp_path)
    monkeypatch.setattr(CAPability, "SRC_DIR", str(tmp_path))
    assert isinstance(get_dataset_by_name("capability", "test"), CAPability)
    assert get_dataset_class_by_name("capability") is CAPability

    # the judge script scores the task's predictions dirs into the file compile_metrics.py reads
    judge = _load_script("llm_judge_everything")
    metrics = _load_script("compile_metrics")
    out_name, scorer = judge.SCORERS["capability"]
    assert scorer is judge.score_capability
    assert judge.task_of("predictions-ck1000-capability-test-top_k") == "capability"
    assert judge.task_of("predictions-capability_1in4-test") == "capability"  # a subsampled run
    assert metrics.JUDGE_SCORE_FILES["capability_score"] == out_name
    assert metrics.DATASETS["capability-test"] == ("capability", "capability_score")
    assert metrics.dataset_entry("capability_1in4-test") == ("capability_1in4", "capability_score")

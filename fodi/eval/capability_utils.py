"""Offline scoring of the image views of CAPability (lntzm/CAPability, arxiv.org/abs/2502.14914)

The official protocol (github.com/ali-vilab/CAPability, evaluation/prompt.py and eval.py): a
text-only judge compares the generated caption with one annotated fact of the image (an
object, its count or colour, a spatial relation, the scene, the camera angle, an OCR string,
the style, a character's name) and scores it 1 (mentioned and right), 0 (not mentioned) or
-1 (mentioned but wrong); for the camera angle and the style the judge instead lists the
categories the caption mentions and the score follows from the list. Per view: precision =
correct / mentioned, recall = correct / all, hit_rate = mentioned / all, F1 = 2PR / (P + R),
all *100; the benchmark averages the views. Runs afterwards over predictions.json through
scripts/llm_judge_everything.py, which passes the shared judge model (the official judge is
gpt-4-turbo, at its default temperature; here temperature 0 so the judge cache applies).
"""
import json
import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

from fodi.eval.api_utils import get_chat_response

log = logging.getLogger(__name__)

# The official order of the image views (the video views dynamic_object_number, action,
# camera_movement and event are not wired)
IMAGE_VIEWS = [
    "object_category", "object_number", "object_color", "spatial_relation", "scene",
    "camera_angle", "OCR", "style", "character_identification",
]

# The caption prompt shared by all image views (README and inference/constant.py of the
# official repo, without its trailing space)
IMAGE_CAPTION_PROMPT = (
    "Please describe the image in detail. Your description should follow these rules:\n"
    "a) You should describe each object in the image in detail, including its name, number, color, and spatial relationship between objects.\n"
    "b) You should describe the scene of the image.\n"
    "c) You should describe the camera angle when shooting this image, such as level angle, high angle, low angle, or dutch angle.\n"
    "d) You should describe the style of the image, such as realistic, animated, special-effect, old-fashioned and so on.\n"
    "e) If there are any texts in the image, you should describe the text content.\n"
    "f) If you know the character in the image, you should tell his or her name.\n"
    "Directly output your detailed description in a elaborate paragraph, instead of itemizing them in list form. Your description:"
)

SYSTEM_PROMPTS = {
    "object_category": "You are an image analysis expert specializing in evaluating the accuracy of image captions, particularly the descriptions of objects in an image. Please carefully analyze the user-provided caption, compare it to the provided object and complete the task.",
    "object_number": "You are an image analysis expert specializing in evaluating the accuracy of image captions, particularly the descriptions of the number of objects in an image. Please carefully analyze the user-provided caption, compare it to the provided object number and complete the task.",
    "object_color": "You are an image analysis expert specializing in evaluating the accuracy of image captions, particularly the descriptions of the color of objects in an image. Please carefully analyze the user-provided caption, compare it to the provided object color and complete the task.",
    "spatial_relation": "You are an image analysis expert specializing in evaluating the accuracy of image captions, particularly the descriptions of the spatial relationship between objects in an image. Please carefully analyze the user-provided caption, compare it to the provided spatial relationship between objects and complete the task.",
    "scene": "You are an image analysis expert specializing in evaluating the accuracy of image captions, particularly the descriptions of the scene in an image. Please carefully analyze the user-provided caption, compare it to the provided scene and complete the task.",
    "camera_angle": "You are an image analysis expert specializing in evaluating the accuracy of image captions, particularly the descriptions of camera angle in an image. Please carefully analyze the user-provided caption and complete the classification task.",
    "OCR": "You are an image analysis expert specializing in evaluating the accuracy of image captions, particularly the descriptions of the OCR texts in an image. Please carefully analyze the user-provided caption, compare it to the provided OCR texts and complete the task.",
    "style": "You are an image analysis expert specializing in evaluating the accuracy of image captions, particularly the descriptions of the image style. Please carefully analyze the user-provided caption and complete the classification task.",
    "character_identification": "You are an image analysis expert specializing in evaluating the accuracy of image captions, particularly the descriptions of person/character identification in an image. Please carefully analyze the user-provided caption, compare it to each provided name of the person/character and complete the task.",
}

# The views judged against one annotated item: the lines of the official user prompt around
# the caption and the item (sentences verbatim, including their typos and the OCR prompt's
# unquoted score and trailing comma)
FACT_PROMPTS = {
    "object_category": dict(
        intro="Given an image caption and an object as follows:",
        label="Object",
        analysis="Please analyze the image caption. Determine whether the provided object is mentioned in the caption, and explain why. Note it can be considered mentioned as long as the caption contains an expression with a similar meaning to the object provided.",
        scoring="Give score of 0 if the caption does not mention ANY objects (including the provided object and any other objects). Give score of 1 if the caption mentions the provided object. Give score of -1 if the object is not mentioned in the caption.",
        json='{"object_category": "copy provided object here", "score": "put your score here",  "reason": "give your reason here"}',
    ),
    "object_number": dict(
        intro="Given an image caption and the number of an object with format {object: number} as follows:",
        label="Object Number",
        analysis="Please analyze the image caption. Determine whether the provided object number is correctly described in the caption, and explain why. You may need to count in the caption to determine how many the provided objects it describes.",
        scoring="Give score of 0 if the caption does not mention the specific number of provided object (including the use of words such as 'some' and 'various' in the caption rather than giving specific numbers) or not mention the provided object. Give score of 1 if the caption counts the provided object correctly. Give score only of -1 if the caption counts the wrong number of the provided object.",
        json='{"object_number": "copy the provided {object: number} here", "score": "put your score here",  "reason": "give your reason here"}',
    ),
    "object_color": dict(
        intro="Given an image caption and the color of an object with format {object: color} as follows:",
        label="Object Color",
        analysis="Please analyze the image caption. Determine whether the provided object color is correctly described in the caption, and explain why.",
        scoring=(
            "Give score of 0 for the following two situations:\n"
            "1) The provided object is not mentioned in the caption. Note it can be considered mentioned as long as the caption contains an expression with a similar meaning to the object provided.\n"
            "2) The caption does not mention the specific color of provided object\n"
            "Give score of 1 if the caption describes the object color correctly. Give score of -1 only if the caption gives the wrong color. Note it can be considered correct if the caption contains an expression with a similar meaning to the provided color."
        ),
        json='{"object_color": "copy the provided {object: color} here", "score": "put your score here",  "reason": "give your reason here"}',
    ),
    "spatial_relation": dict(
        intro="Given an image caption and the spatial relationship between two objects as follows:",
        label="Spatial Relationship",
        analysis="Please analyze the image caption. Determine whether the provided spatial relationship is correctly decribed in caption, and explain why.",
        scoring="Give score of 0 if the caption does not mention the spatial relationship between objects or not mention the objects. Give score of 1 if the caption describes the spatial relationship correctly. Give score of -1 only if the caption describes the wrong spatial relationship.",
        json='{"spatial_relation": "copy the provided spatial relationship here", "score": "put your score here",  "reason": "give your reason here"}',
    ),
    "scene": dict(
        intro="Given an image caption and a scene as follows:",
        label="Scene",
        analysis="Please analyze the image caption. Determine whether the provided scene is included in the caption, and explain why.",
        scoring="Give score of 0 if the caption does not mention ANY scene information (including the provided scene and any other scenes). Give score of 1 if the caption mentions the provided scene. Give score of -1 only if the scene is not mentioned in the caption.",
        json='{"scene": "copy the provided scene here", "score": "put your score here",  "reason": "give your reason here"}',
    ),
    "OCR": dict(
        intro="Given an image caption and an OCR text as follows:",
        label="OCR Text",
        analysis="Please analyze the image caption. Determine whether the provided text is described correctly in the caption, and explain why.",
        scoring="Give score of 0 if there is no description about the provided OCR text in the caption. Give score of 1 if the caption refers the text and recognizes correctly. Give score of -1 if the recognization result is wrong in the caption.",
        json='{"OCR": "copy the provided real OCR text here", "score": put your score here, "reason": "give your reason here"},',
    ),
    "character_identification": dict(
        intro="Given an image caption and the name of a person/character as follows:",
        label="name",
        analysis="Please analyze the image caption. Determine whether the provided name of person/character is included in the caption, and explain why.",
        scoring="Give score of 0 if the caption does not mention any names. Give score of 1 if the caption mentions the provided name correctly. Give score of -1 if the name in the caption gives a wrong name.",
        json='{"character_identification": "copy the provided name here", "score": "put your score here",  "reason": "give your reason here"}',
    ),
}

# The views judged by classifying the caption: "name: explanation" per category, the name is
# what the annotation holds and what the judge should list
CATEGORY_EXPLAINS = {
    "camera_angle": [
        "level angle: Horizontal shooting of the subject (flat shot)",
        "high angle: Shooting from above the subject (overhead shot)",
        "low angle: Shooting from below the subject (upward shot)",
        "dutch angle: The lens has a certain angle of deflection along the central axis, making the horizon crooked",
    ],
    "style": [
        "realistic: Represents subjects truthfully with lifelike detail and accuracy.",
        "animated: Created using 2D images or 3D computer-generated imagery (CGI), e.g., cartoon, anime",
        "special effect: Creates illusions through practical or digital techniques to enhance visuals.",
        "old-fashioned: Emulates historical aesthetics like vintage or classical artistic styles.",
        "pixel art: Retro digital art using blocky pixels for a nostalgic, low-res look.",
        "sketch art: Rough, expressive drawings emphasizing line work and spontaneity.",
        "abstract art: Non-representational art focused on shapes, colors, and emotions over realism.",
        "impressionism art: Captures fleeting light/moments with visible brushstrokes and vibrant color dabs.",
        "cubism art: Depicts subjects through fragmented geometric planes and multiple perspectives.",
    ],
}
CLASSIFICATION_PROMPTS = {
    "camera_angle": dict(
        intro="Given an image caption, your task is to determine which kind of camera angles is included in the caption.",
        classify="Please analyze the image caption and classify the descriptions of camera angles into the following categories:",
        instruction="If the caption explicitly mentions one or some of the above camera angle categories, write the result of the categories with a python list format into the 'pred' value of the json string. You should only search the descriptions about the camera angle. If there is no description of the camera angle in the image caption or the description does not belong to any of the above categories, write 'N/A' into the 'pred' value of the json string.",
    ),
    "style": dict(
        intro="Given an image caption, your task is to determine which category of image style is included in the caption.",
        classify="Please analyze the image caption and classify the descriptions of the image style into the following categories:",
        instruction="If the description of the image style belongs to one or some of the above categories, write the result of the categories with a python list format into the 'pred' value of the json string. Focus more on the artistic style part in the caption. If there is no description of the image style in the image caption or the description does not belong to any of the above categories, write 'N/A' into the 'pred' value of the json string.",
    ),
}
CLOSING = "DO NOT PROVIDE ANY OTHER OUTPUT TEXT OR EXPLANATION. Only output the JSON. Do not add Markdown syntax. Output:"


def category_names(view):
    return [explain.split(":")[0] for explain in CATEGORY_EXPLAINS[view]]


def parse_annotation(view, annotation):
    """The annotated fact of a row as the prompt builder needs it

    The HF annotations are strings; those of object_number and object_color hold a JSON
    object with one item ({"red birdcage": 2}, {"hair": "golden"}), returned as its
    (object, value) pair. Raises ValueError for anything else in those views.
    """
    if view not in ("object_number", "object_color"):
        return annotation
    try:
        decoded = json.loads(annotation)
    except json.JSONDecodeError:
        decoded = None
    if not isinstance(decoded, dict) or len(decoded) != 1:
        raise ValueError(f"{view} annotation {annotation!r} is not a JSON object with one item")
    (name, value), = decoded.items()
    expected = int if view == "object_number" else str
    if not isinstance(value, expected) or isinstance(value, bool):
        raise ValueError(f"{view} annotation {annotation!r} has a {type(value).__name__} value")
    return name, value


def build_judge_prompt(view, caption, annotation):
    """(system prompt, user prompt) of the official judge for one caption and the row's
    annotation, as evaluation/prompt.py builds them"""
    if view in FACT_PROMPTS:
        fact = parse_annotation(view, annotation)
        if isinstance(fact, tuple):
            fact = f"{{{fact[0]}: {fact[1]}}}"
        p = FACT_PROMPTS[view]
        user = (
            f"{p['intro']}\n"
            f"Image Caption: {caption}\n"
            f"{p['label']}: {fact}\n"
            f"{p['analysis']}\n"
            f"{p['scoring']}\n"
            "Output a JSON formed as:\n"
            f"{p['json']}\n"
            f"{CLOSING}"
        )
    elif view in CLASSIFICATION_PROMPTS:
        p = CLASSIFICATION_PROMPTS[view]
        user = (
            f"{p['intro']}\n"
            f"Image Caption: {caption}\n"
            f"{p['classify']} {category_names(view)}\n"
            "Here are the explanations of each category: " + "\n".join(CATEGORY_EXPLAINS[view]) + "\n"
            f"{p['instruction']}\n"
            "Output a JSON formed as:\n"
            '{"pred": "put your predicted category as a python list here", "reason": "give your reason here"}\n'
            f"{CLOSING}"
        )
    else:
        raise ValueError(f"unknown CAPability image view {view!r}")
    return SYSTEM_PROMPTS[view], user


def strip_fences(text):
    """The official parser's handling of a reply wrapped in Markdown fences"""
    if "```json" in text:
        text = text.split("```json")[-1].split("```")[0].strip()
    if "```python" in text:
        text = text.split("```python")[-1].split("```")[0].strip()
    elif "```" in text:
        text = text.split("```")[1].strip()
    return text


def predicted_categories(view, pred):
    """The categories a classification reply lists in `pred`, ["N/A"] for none

    The official code accepts "N/A" anywhere, a python list, or the text of one (which it
    evaluates as a literal; here the list syntax is undone by hand). Raises ValueError for a
    name that is not a category of the view, like the official assert.
    """
    if not isinstance(pred, (str, list)):
        raise ValueError(f"pred {pred!r} is neither a list nor a string")
    if pred == "N/A" or "N/A" in pred:
        return ["N/A"]
    if isinstance(pred, str):
        pred = [p.strip().strip("'\"") for p in pred.strip().strip("[]").split(",")]
    names = category_names(view)
    categories = []
    for name in pred:
        if name in CATEGORY_EXPLAINS[view]:  # the judge copied the whole explanation
            name = name.split(":")[0].lower()
        if name not in names:
            raise ValueError(f"{name!r} is not a {view} category")
        categories.append(name)
    return categories


def parse_judge_reply(view, reply, annotation):
    """The item score (1, 0 or -1) in the judge's reply

    A fact view answers a `score` (an int or its text); a classification view a `pred` list,
    scored 0 for ["N/A"], 1 if the annotated category is listed and -1 otherwise. Raises
    ValueError for a reply the official validation would reject.
    """
    try:
        response = json.loads(strip_fences(reply))
    except json.JSONDecodeError as e:
        raise ValueError(f"reply is not JSON: {e}")
    if not isinstance(response, dict):
        raise ValueError("reply is not a JSON object")
    if view in CLASSIFICATION_PROMPTS:
        if "pred" not in response:
            raise ValueError("reply has no pred")
        categories = predicted_categories(view, response["pred"])
        if categories == ["N/A"]:
            return 0
        return 1 if annotation in categories else -1
    score = response.get("score")
    if score in ("-1", "0", "1"):
        score = int(score)
    if isinstance(score, bool) or score not in (1, 0, -1):
        raise ValueError(f"score {score!r} is not 1, 0 or -1")
    return score


def judge_caption(view, caption, annotation, api_key, model, max_retries=3):
    """(score, judge reply) for one caption, the score None when no reply parsed

    An empty caption mentions nothing and scores 0 without a judge call. A reply that does
    not parse is not cached (`validate`) and the request is repeated `max_retries` times
    in all, like the official retries over its failed files.
    """
    if caption == "":
        return 0, ""
    system_prompt, user_prompt = build_judge_prompt(view, caption, annotation)

    def validate(contents):
        parse_judge_reply(view, contents[0], annotation)
        return True

    reply = ""
    for _ in range(max_retries):
        reply = get_chat_response(
            user_prompt, api_key, model=model, patience=5, sleep_time=1,
            system_prompt=system_prompt, validate=validate)
        try:
            return parse_judge_reply(view, reply, annotation), reply
        except ValueError as e:
            log.warning("Unusable %s judge reply (%s): %s", view, e, reply)
    return None, reply


def view_metrics(scores):
    """The official numbers of one view over its item scores, all *100: precision over the
    mentioned items (score != 0), recall and hit_rate over all items, F1 of precision and
    recall. The official code divides by zero when no caption mentions its item; here that
    precision and F1 are 0."""
    n_hit = sum(score != 0 for score in scores)
    n_correct = sum(score == 1 for score in scores)
    precision = 100 * n_correct / n_hit if n_hit else 0.0
    recall = 100 * n_correct / len(scores)
    hit_rate = 100 * n_hit / len(scores)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(precision=precision, recall=recall, hit_rate=hit_rate, f1=f1,
                n_items=len(scores), n_hit=n_hit, n_correct=n_correct)


def score_predictions(rows, model, api_key, concurrency=8, limit=0, progress=False):
    """Judge every row of a capability predictions.json

    The rows carry the dataset's `view` and `annotation` next to the model's `prediction`.
    Returns the capability_scores.json dict: `views` holds each view's official numbers over
    the rows the judge scored, `average` their unweighted means (the benchmark score, over
    the views present) plus each view's `<view>_f1`; the rows whose replies never parsed are
    listed in `failures` and left out.
    """
    if limit:
        rows = rows[:limit]
    if not rows:
        raise ValueError("no prediction rows to grade")
    for row in rows:
        missing = [k for k in ("example_id", "view", "annotation", "prediction") if k not in row]
        if missing:
            raise ValueError(f"prediction row {row.get('example_id')!r} lacks {missing}")
        if row["view"] not in IMAGE_VIEWS:
            raise ValueError(f"prediction row {row['example_id']!r} has view {row['view']!r}")

    def grade(row):
        return judge_caption(row["view"], row["prediction"].strip(), row["annotation"], api_key, model)

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = pool.map(grade, rows)
        if progress:
            results = tqdm(results, total=len(rows), desc="judging", unit="caption")
        results = list(results)

    examples, failures = [], []
    scores_by_view = defaultdict(list)
    failed_by_view = defaultdict(int)
    for row, (score, reply) in zip(rows, results):
        record = dict(example_id=row["example_id"], view=row["view"], annotation=row["annotation"],
                      prediction=row["prediction"], judge_reply=reply)
        if score is None:
            failures.append(record)
            failed_by_view[row["view"]] += 1
        else:
            examples.append(dict(record, score=score))
            scores_by_view[row["view"]].append(score)

    views = {view: dict(view_metrics(scores_by_view[view]), n_failed=failed_by_view[view])
             for view in IMAGE_VIEWS if view in scores_by_view}
    average = {}
    if views:
        for key in ("precision", "recall", "hit_rate", "f1"):
            average[key] = sum(metrics[key] for metrics in views.values()) / len(views)
        for view, metrics in views.items():
            average[f"{view}_f1"] = metrics["f1"]
    return dict(
        n_examples=len(rows),
        n_scored=len(examples),
        n_failed=len(failures),
        average=average,
        views=views,
        examples=examples,
        failures=failures,
    )

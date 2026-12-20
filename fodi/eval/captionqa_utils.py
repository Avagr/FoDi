"""Offline QA-stage scoring for the CaptionQA benchmark (Borise/CaptionQA)

Replicates the official protocol (github.com/bronyayang/CaptionQA qa.py,
arxiv.org/abs/2511.21025): a text-only judge LLM answers each multiple-choice
question from the generated caption alone, one question per call; a "Cannot
answer from the caption" option is appended to non-yes/no questions and earns
partial credit 1/K + 0.05 (K = original choice count). The option order shown
to the judge comes from a single random.Random(0) shared across the whole
dataset in all-split order (natural -> document -> ecommerce -> embodiedai), so
each permutation depends on every preceding question; `CaptionQa` replays that
stream at load time and embeds the permutations in the prediction metadata,
which makes prediction files self-contained for scoring.

Shared by the dataset class (fodi/data/academic_image_datasets.py) and the
scoring CLI (scripts/llm_judge_everything.py). Everything protocol-relevant below
(the yes/no heuristic, letter extraction, the scoring formula) mirrors the
official code verbatim; scores would silently drift under "cleaner" variants.
"""

import json
import logging
import random
import re
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

from fodi.eval.api_utils import FATAL_API_ERRORS, backoff_time, cached_chat_completion

log = logging.getLogger(__name__)

LETTER_ALPH = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
CANNOT_ANSWER_TEXT = "Cannot answer from the caption"
DEFAULT_JUDGE_MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"  # fixed judge in the official protocol

SYSTEM_PROMPT = (
    "You are given a caption describing an image, and a question about the image. "
    "Answer with a SINGLE LETTER (A, B, C, ...), no explanation."
)

YESNO_STARTERS = [
    "is ", "are ", "was ", "were ",
    "do ", "does ", "did ",
    "have ", "has ", "had ",
    "can ", "could ",
    "will ", "would ",
    "should ", "shall ",
    "may ", "might ", "must ",
]


def is_yesno_question(question_text, choices):
    """The official heuristic deciding which questions get no Cannot-answer option

    Substring matching is intentional ("north"/"yesterday" count as no/yes), as
    is treating any auxiliary-verb opener as yes/no even when the choices are
    not Yes/No at all ("Is the scene indoors or outdoors?").
    """
    choice_texts = [str(c).strip().lower() for c in choices]
    if any("yes" in c for c in choice_texts) and any("no" in c for c in choice_texts):
        return True
    question_lower = question_text.strip().lower()
    return any(question_lower.startswith(starter) for starter in YESNO_STARTERS)


def gt_index(choices, answer):
    """Index of the first choice exactly matching the answer text, or None"""
    if not choices or not isinstance(answer, str):
        return None
    for i, choice in enumerate(choices):
        if answer.strip() == str(choice).strip():
            return i
    return None


def with_cannot_option(question_text, choices):
    if is_yesno_question(question_text, choices):
        return list(choices)
    return list(choices) + [CANNOT_ANSWER_TEXT]


def replay_option_permutations(id_questions):
    """Replay the official shuffle RNG, mapping (image_id, question_idx) -> permutation

    `id_questions` must be (image_id, questions) pairs in the official all-split
    order. Questions the official code drops before shuffling (fewer than two
    choices, or an answer matching no choice) consume no randomness and get no
    entry. Assumes a complete caption file: missing captions would shift every
    subsequent permutation, but the eval pipeline always captions every image.
    """
    rng = random.Random(0)
    permutations = {}
    for image_id, questions in id_questions:
        for q_idx, question in enumerate(questions):
            choices = question.get("choices") or []
            if len(choices) < 2 or gt_index(choices, question.get("answer")) is None:
                continue
            shown = with_cannot_option(question.get("question", ""), choices)
            perm = list(range(len(shown)))
            rng.shuffle(perm)
            permutations[(image_id, q_idx)] = perm
    return permutations


def shown_options(question):
    """The options as displayed to the judge: Cannot option appended, then permuted

    `question` is one decoded `questions_json` entry (see CaptionQa.get).
    """
    options = list(question["choices"])
    if question["cannot_option"]:
        options = options + [CANNOT_ANSWER_TEXT]
    return [options[i] for i in question["perm"]]


def build_qa_prompt(caption, question_text, shuffled_choices):
    lines = [f"{LETTER_ALPH[i]}. {choice}" for i, choice in enumerate(shuffled_choices)]
    return f"""Caption:
{caption}

Question:
{question_text}

Options:
{chr(10).join(lines)}

Answer:"""


def extract_letter(answer_text, num_options):
    """Extract the answer letter from the judge output (official semantics)

    Note the quirks: text before "</think>" / after "Answer: " is dropped, and a
    reply containing a newline is judged on what comes AFTER the first newline.
    """
    if not answer_text:
        return None
    if "</think>" in answer_text:
        answer_text = answer_text.split("</think>", 1)[1]
    if "Answer: " in answer_text:
        answer_text = answer_text.split("Answer: ", 1)[1]
    if "\n" in answer_text:
        answer_text = answer_text.split("\n", 1)[1]
    m = re.search(r"\b([A-Z])\b", answer_text.upper())
    if m:
        idx = LETTER_ALPH.find(m.group(1))
        if 0 <= idx < max(1, num_options):
            return m.group(1)
    m = re.search(r"\b([1-9][0-9]?)\b", answer_text)
    if m:
        k = int(m.group(1))
        if 1 <= k <= max(1, num_options):
            return LETTER_ALPH[k - 1]
    return None


def score_question(question, judge_response):
    """Score one judged question: 1 correct, 1/K + 0.05 for Cannot-answer, else 0

    An unparseable reply (refusal, out-of-range letter, empty) scores 0 like any
    wrong answer. K excludes the appended Cannot option.
    """
    options = list(question["choices"])
    if question["cannot_option"]:
        options = options + [CANNOT_ANSWER_TEXT]
    perm = question["perm"]
    result = dict(parsed_letter=None, orig_index=None,
                  is_correct=False, is_cannot_answer=False, score=0.0)
    letter = extract_letter(judge_response, len(perm))
    if letter is None:
        return result
    result["parsed_letter"] = letter
    shuffled_idx = LETTER_ALPH.find(letter)
    if not 0 <= shuffled_idx < len(perm):
        return result
    orig_idx = perm[shuffled_idx]
    result["orig_index"] = orig_idx
    if str(options[orig_idx]) == CANNOT_ANSWER_TEXT:
        result["is_cannot_answer"] = True
        result["score"] = (1.0 / question["n_original_choices"]) + 0.05
    elif orig_idx == question["gt_index"]:
        result["is_correct"] = True
        result["score"] = 1.0
    return result


def judge_caption_question(client, model, caption, question_text, shuffled_choices,
                           max_tokens=4, temperature=0.0, patience=5):
    """One judge call through the disk cache: the raw reply; raises if there is none after
    `patience` attempts, and at once for `FATAL_API_ERRORS` (a wrong key, model or endpoint,
    a reply without content), so that a judge outage cannot pass for a wrong answer"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_qa_prompt(caption, question_text, shuffled_choices)},
    ]
    last_error = None
    for attempt in range(patience):
        try:
            contents = cached_chat_completion(
                client, model=model, messages=messages,
                temperature=temperature, max_tokens=max_tokens, n=1)
            if contents and contents[0]:
                return contents[0]
        except FATAL_API_ERRORS:
            raise
        except Exception as e:
            last_error = e
            log.warning("Judge call failed (attempt %d/%d): %s", attempt + 1, patience, e)
        if attempt + 1 < patience:
            time.sleep(backoff_time(attempt))
    raise RuntimeError(f"No response from the judge model {model!r}") from last_error


def iter_judge_jobs(rows, limit=0):
    """Yield one dict per judgeable question from predictions.json rows

    Rows missing the required fields are skipped with a warning; questions the
    official protocol drops (no permutation entry) are skipped silently and
    counted by the caller via `question["perm"] is None`.
    """
    if limit:
        rows = rows[:limit]
    for row in rows:
        if any(k not in row for k in ("prediction", "example_id", "questions_json")):
            log.warning("Skipping row without prediction/example_id/questions_json: %s",
                        {k: row[k] for k in ("example_id", "prompt") if k in row})
            continue
        for q_idx, question in enumerate(json.loads(row["questions_json"])):
            yield dict(
                example_id=row["example_id"],
                domain=row.get("domain", "unknown"),
                caption=row["prediction"],
                q_idx=q_idx,
                question=question,
            )


def _averages(scored):
    n = len(scored)
    return dict(
        n_questions=n,
        score=100 * sum(s["score"] for s in scored) / n,
        accuracy=100 * sum(s["is_correct"] for s in scored) / n,
        cannot_answer_rate=100 * sum(s["is_cannot_answer"] for s in scored) / n,
    )


def score_predictions(rows, model, client, concurrency=8, limit=0,
                      max_tokens=4, temperature=0.0, progress=False):
    """Judge and score every question of a predictions.json row list

    Returns the captionqa_scores.json dict: micro averages overall / per domain /
    per category (first category tag only, like the official summary), the
    macro average over the domains present (= the leaderboard Overall when run
    on an all-split predictions file), and per-question example rows. All
    aggregate values are *100.
    """
    jobs = []
    n_skipped = 0
    for job in iter_judge_jobs(rows, limit=limit):
        if job["question"]["perm"] is None:
            n_skipped += 1
        else:
            jobs.append(job)

    def judge(job):
        return judge_caption_question(
            client, model, job["caption"], job["question"]["question"],
            shown_options(job["question"]), max_tokens=max_tokens, temperature=temperature)

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        responses = pool.map(judge, jobs)
        if progress:
            responses = tqdm(responses, total=len(jobs), desc="judging", unit="q")
        responses = list(responses)

    examples = []
    by_domain = defaultdict(list)
    by_category = defaultdict(list)
    for job, response in zip(jobs, responses):
        question = job["question"]
        scored = score_question(question, response)
        category = question["category"][0] if question["category"] else "unknown"
        examples.append(dict(
            example_id=job["example_id"], q_idx=job["q_idx"], domain=job["domain"],
            category=category, question=question["question"],
            shown_options=shown_options(question), judge_response=response,
            gt_index=question["gt_index"], **scored))
        by_domain[job["domain"]].append(scored)
        by_category[category].append(scored)

    domains = {d: _averages(scored) for d, scored in sorted(by_domain.items())}
    average = _averages([s for scored in by_domain.values() for s in scored]) if examples else {}
    if domains:
        average["macro_score"] = sum(v["score"] for v in domains.values()) / len(domains)
        for domain, values in domains.items():
            average[f"{domain}_score"] = values["score"]
    average.pop("n_questions", None)
    return dict(
        n_examples=len(rows[:limit] if limit else rows),
        n_questions=len(examples),
        n_skipped_questions=n_skipped,
        average=average,
        domains=domains,
        categories={c: _averages(scored) for c, scored in sorted(by_category.items())},
        examples=examples,
    )

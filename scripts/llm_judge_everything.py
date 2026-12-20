"""Run every LLM-as-a-judge scoring stage for a set of checkpoints.

The judged tasks of ``single_image_test`` have no in-run judge metric: ``eval_molmo2.py``
only saves their ``predictions.json`` (in ``predictions-ck<step>-<task>-<split>-<remask>``
dirs next to the checkpoint, plus an ``-<eval_name>`` suffix when one was given). This
script finds those dirs for each checkpoint and writes the judge results next to each
predictions file, where ``scripts/compile_metrics.py`` reads them:

    caption_qa                               captionqa_scores.json  official CaptionQA QA stage
    charxiv_descriptive, charxiv_reasoning   charxiv_scores.json    official CharXiv grading
    capability                               capability_scores.json official CAPability judging, per-view P/R/F1

A predictions dir (or its predictions.json) can be given instead of a checkpoint, and any
path may be a glob pattern (``'results/*/step1000'``) that the script expands itself, so it
also works quoted or from a launcher script. Dirs that already have their result file are
skipped unless ``--overwrite`` is given.

One judge model grades everything: ``--model`` (default
``captionqa_utils.DEFAULT_JUDGE_MODEL``), overridden by the ``JUDGE_MODEL`` env var. Needs an
OpenAI-compatible endpoint: ``OPENAI_API_KEY`` and, for a vLLM / LiteLLM server,
``OPENAI_BASE_URL``. Responses go through the judge disk cache (``api_utils.get_llm_cache``),
so an interrupted run resumes where it stopped.

Examples:
    python scripts/llm_judge_everything.py results/new_v2/step1000 results/new_v2_vis/step1000
    python scripts/llm_judge_everything.py results/new_v2/predictions-ck1000-charxiv_reasoning-validation-top_k
    python scripts/llm_judge_everything.py 'results/new_v2*/step1000'   # every matching run
    python scripts/llm_judge_everything.py results/new_v2/step1000 --limit 5 --concurrency 2   # smoke test
"""

import argparse
import glob
import json
import logging
import os
import re
import sys

from fodi.eval import capability_utils, captionqa_utils, charxiv_utils
from fodi.eval.api_utils import get_judge_model, get_openai_client
from fodi.eval.captionqa_utils import DEFAULT_JUDGE_MODEL

log = logging.getLogger(__name__)


def score_caption_qa(rows, model, api_key, args):
    return captionqa_utils.score_predictions(
        rows, model, get_openai_client(api_key), concurrency=args.concurrency, limit=args.limit,
        progress=True)


def score_charxiv(rows, model, api_key, args):
    return charxiv_utils.score_predictions(
        rows, model, api_key, concurrency=args.concurrency, limit=args.limit, progress=True)


def score_capability(rows, model, api_key, args):
    return capability_utils.score_predictions(
        rows, model, api_key, concurrency=args.concurrency, limit=args.limit, progress=True)


# judged task -> (result file written next to predictions.json, scorer)
SCORERS = {
    "caption_qa": ("captionqa_scores.json", score_caption_qa),
    "charxiv_descriptive": ("charxiv_scores.json", score_charxiv),
    "charxiv_reasoning": ("charxiv_scores.json", score_charxiv),
    "capability": ("capability_scores.json", score_capability),
}


def task_of(pred_dir):
    """The judged task a predictions dir belongs to, None for every other task"""
    name = os.path.basename(os.path.normpath(pred_dir))
    for task in SCORERS:
        # a subsampled run (`capability_1in<k>`, get_dataset.py) is scored like the task
        if re.match(rf"predictions(-ck\d+)?-{re.escape(task)}(_1in\d+)?-", name):
            return task
    return None


def prediction_dirs(path):
    """(predictions dir, task) pairs to score for `path`: the dir itself when it holds a
    predictions.json, otherwise the judged tasks' dirs written next to (or inside) the
    checkpoint dir `path` by eval_molmo2.py --save_to_checkpoint_dir"""
    path = os.path.normpath(path)
    if os.path.basename(path) == "predictions.json":
        path = os.path.dirname(path)
    if os.path.exists(os.path.join(path, "predictions.json")):
        task = task_of(path)
        if task is None:
            raise ValueError(
                f"{path} is not a predictions dir of a judged task ({', '.join(SCORERS)})")
        return [(path, task)]
    if not os.path.isdir(path):
        raise FileNotFoundError(f"{path} is neither a checkpoint nor a predictions dir")

    # Mirrors ModelEvaluator.get_save_dir: the results live next to the checkpoint dir and
    # carry the step from its path, if any. Runs launched with a trailing slash before
    # ef62bc8 saved them inside the checkpoint dir instead, so both places are searched
    step_match = re.match(r".*/(?:step|bk)([0-9]+).*", path)
    prefix = f"predictions-ck{int(step_match.group(1))}-" if step_match else "predictions-"
    found = []
    for task in SCORERS:
        dirs = []
        for base in (os.path.dirname(path), path):
            for suffix in ("", "_1in*"):  # the task and its subsampled runs
                pattern = os.path.join(glob.escape(base), f"{prefix}{task}{suffix}-*")
                dirs += [d for d in sorted(glob.glob(pattern))
                         if os.path.exists(os.path.join(d, "predictions.json"))]
        if not dirs:
            log.warning("%s: no %s%s-*/predictions.json next to or inside the checkpoint dir",
                        path, prefix, task)
        found += [(d, task) for d in dirs]
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+",
                        help="checkpoint dirs (results/<run>/step<N>), predictions dirs / "
                             "predictions.json files of a judged task, or glob patterns of either")
    parser.add_argument("--model", default=None,
                        help=f"Judge model for every task (default {DEFAULT_JUDGE_MODEL}; "
                             f"the JUDGE_MODEL env var overrides both)")
    parser.add_argument("--concurrency", type=int, default=12,
                        help="Parallel judge requests (default 12)")
    parser.add_argument("--limit", type=int, default=0,
                        help="If >0, judge only the first N rows of each predictions file (debug)")
    parser.add_argument("--overwrite", action="store_true",
                        help="Re-score dirs that already have their result file")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    for noisy in ("httpx", "httpcore", "openai"):
        # the OpenAI SDK transport logs every request at INFO ('... "HTTP/1.1 200 OK"')
        logging.getLogger(noisy).setLevel(logging.WARNING)

    paths = []
    for pattern in args.paths:
        # An existing path is taken literally even if it holds glob characters (run names like
        # v1_mix[word:0.5]); a pattern that matches nothing is kept so prediction_dirs reports it
        if os.path.exists(pattern):
            paths.append(pattern)
        else:
            paths += sorted(glob.glob(pattern)) or [pattern]
    todo = []
    for path in paths:
        for pred_dir, task in prediction_dirs(path):
            out_name, _ = SCORERS[task]
            if os.path.exists(os.path.join(pred_dir, out_name)) and not args.overwrite:
                log.info("Skipping %s (%s exists, pass --overwrite to re-score)", pred_dir, out_name)
            else:
                todo.append((pred_dir, task))
    if not todo:
        log.info("Nothing to score")
        return

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        sys.exit("OPENAI_API_KEY is not set (point OPENAI_BASE_URL at the server hosting the "
                 "judge and pass any non-empty key)")
    model = get_judge_model(args.model or DEFAULT_JUDGE_MODEL)

    for pred_dir, task in todo:
        out_name, scorer = SCORERS[task]
        predictions_path = os.path.join(pred_dir, "predictions.json")
        log.info("Scoring %s with judge %s", predictions_path, model)
        with open(predictions_path) as f:
            rows = json.load(f)
        if not rows:
            raise ValueError(f"{predictions_path} has no rows")
        results = scorer(rows, model, api_key, args)
        results["judge_model"] = model
        results["predictions_path"] = predictions_path
        out_path = os.path.join(pred_dir, out_name)
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        log.info("Wrote %s", out_path)
        for k, v in results["average"].items():
            log.info("  %s: %.2f", k, v)


if __name__ == "__main__":
    main()

"""Gather eval metrics from all training runs and compile them into one table.

Walks the results roots (results/ and models/ unless --roots is given) for
`predictions-ck<step>-<dataset>-<sampling>/metrics.json` dirs (the layout produced by
eval_molmo2.py) and prints one row per (run, step, sampling) with the metrics as columns.

Examples:
    python scripts/compile_metrics.py                       # everything found
    python scripts/compile_metrics.py v1_gauss v1_pos1      # runs matching a substring
    python scripts/compile_metrics.py --sampling threshold --steps 1000
    python scripts/compile_metrics.py --out metrics.csv     # export to a csv file
    python scripts/compile_metrics.py --transpose           # datasets as rows
"""

import argparse
import csv
import io
import json
import os
import re
import sys

# dataset -> (short column name, metric key). The keys of JUDGE_SCORE_FILES expand into one
# column per value of the score file.
DATASETS = {
    "ai2_diagram_v2_mix_transparent-test": ("ai2d", "mc_ai2d_opaque"),
    "real_world_qa_no_instruction-test": ("rwqa", "real_world_qa_score"),
    "mmmu_test-validation": ("mmmu", "mmmu_score"),
    "charxiv_descriptive-validation": ("charxiv_desc", "charxiv_score"),
    "charxiv_reasoning-validation": ("charxiv_reas", "charxiv_score"),
    "caption_qa-all": ("caption_qa", "captionqa_score"),
    "cv_bench-test": ("cv_bench", "overall"),
    "blink-validation": ("blink", "overall"),
    "capability-test": ("capability", "capability_score"),
}

# metric key -> the file scripts/llm_judge_everything.py writes next to predictions.json;
# its `average` values are reported as they are (already on their final scale)
JUDGE_SCORE_FILES = {
    "captionqa_score": "captionqa_scores.json",
    "charxiv_score": "charxiv_scores.json",
    "capability_score": "capability_scores.json",
}

DEFAULT_ROOTS = ("results", "models")
PRED_DIR_RE = re.compile(r"^predictions-(?:ck(\d+)-)?(.+)$")
SAMPLING_RE = re.compile(r"^(.+)-(threshold|top_k|top_\d+)(?:-(.+))?$")
"""The remasking tag of eval_molmo2.py (`top_<k>` for top-k remasking; `top_k` in the runs
before 2026-11-09, all with k = 1) and the eval name after it"""


def parse_pred_dir(name):
    """predictions-ck1000-cv_bench-test-threshold -> (1000, 'cv_bench-test', 'threshold').

    Top-k remasking is read as top_<k>, the old top_k tag as top_1:
    predictions-ck1000-cv_bench-test-top_2 -> (1000, 'cv_bench-test', 'top_2'),
    predictions-ck1000-cv_bench-test-top_k -> (1000, 'cv_bench-test', 'top_1').

    An eval name stays with the sampling type, so its results get rows of their own:
    predictions-ck1000-cv_bench-test-top_1-smoke -> (1000, 'cv_bench-test', 'top_1-smoke').

    The step is None for a checkpoint without one. A dir without a remasking tag is not a
    result of eval_molmo2.py: None.
    """
    m = PRED_DIR_RE.match(name)
    if m is None:
        return None
    step = int(m.group(1)) if m.group(1) else None
    rest = m.group(2)
    tagged = SAMPLING_RE.match(rest)
    if tagged is None:
        return None
    dataset, sampling, eval_name = tagged.groups()
    if sampling == "top_k":
        sampling = "top_1"
    return step, dataset, f"{sampling}-{eval_name}" if eval_name else sampling


def dataset_entry(dataset):
    """The (short name, metrics key) of a predictions dir's dataset: its DATASETS entry, or
    its own column for a subsampled CAPability run (`capability_1in<k>`, get_dataset.py)"""
    if dataset in DATASETS:
        return DATASETS[dataset]
    if re.fullmatch(r"capability_1in\d+-test", dataset):
        return dataset[:-len("-test")], "capability_score"
    return None


def run_and_step(model_dir, root):
    """Run name relative to root and the step of its trailing step<N> component, if any."""
    rel = os.path.relpath(model_dir, root)
    head, _, tail = rel.rpartition("/")
    m = re.fullmatch(r"step(\d+)", tail)
    if head and m:
        return head, int(m.group(1))
    return rel, None


def read_values(pred_dir, key):
    """Return {sub_metric_or_'': value} for one predictions dir, or None if unreadable."""
    metrics_path = os.path.join(pred_dir, "metrics.json")
    try:
        with open(metrics_path) as f:
            metrics = json.load(f)
    except (OSError, json.JSONDecodeError) as e:
        print(f"warning: could not read {metrics_path}: {e}", file=sys.stderr)
        return None
    try:
        if key in JUDGE_SCORE_FILES:
            scores_path = os.path.join(pred_dir, JUDGE_SCORE_FILES[key])
            if not os.path.exists(scores_path):
                return None  # judge scoring not run for this eval; skip silently
            with open(scores_path) as f:
                scores = json.load(f)
            return {k: float(v) for k, v in scores["average"].items()}
        return {"": float(metrics["metrics"][key])}
    except (KeyError, TypeError, ValueError) as e:
        print(f"warning: bad metrics in {metrics_path}: {e}", file=sys.stderr)
        return None


def discover(roots):
    """Find every predictions dir under the roots.

    Returns {(run, step, sampling): {dataset: {sub: value}}}.
    """
    rows = {}
    for root in roots:
        for dirpath, dirnames, _ in os.walk(root):
            for d in list(dirnames):
                parsed = parse_pred_dir(d)
                if parsed is None:
                    continue
                dirnames.remove(d)  # don't descend into predictions dirs
                step, dataset, sampling = parsed
                entry = dataset_entry(dataset)
                if entry is None:
                    continue
                _, key = entry
                values = read_values(os.path.join(dirpath, d), key)
                if values is None:
                    continue
                run, path_step = run_and_step(dirpath, root)
                if step is None:
                    step = path_step
                row = rows.setdefault((run, step, sampling), {})
                if dataset in row:
                    # E.g. one copy next to the checkpoint and one inside it
                    print(f"warning: {run} step {step} has {dataset} ({sampling}) more than "
                          f"once, using {os.path.join(dirpath, d)}", file=sys.stderr)
                row[dataset] = values
    return rows


def table_columns(rows):
    """Return the metric columns present in rows as (dataset, sub_metric, title, scale)."""
    present = {ds for r in rows.values() for ds in r}
    columns = []
    datasets = dict(DATASETS)
    datasets.update((ds, dataset_entry(ds)) for ds in sorted(present) if ds not in DATASETS)
    for dataset, (short, key) in datasets.items():
        if dataset not in present:
            continue
        if key in JUDGE_SCORE_FILES:
            # The scoring script writes these on their final scale (already *100)
            subs = [(s, 1) for s in sorted({s for r in rows.values() for s in r.get(dataset, {})})]
        else:
            subs = [("", 100)]
        for sub, scale in subs:
            title = f"{short}/{sub}" if sub else short
            columns.append((dataset, sub, title, scale))
    return columns


def build_table(rows, precision):
    """Return (header, list of row lists) with formatted string cells."""
    columns = table_columns(rows)
    header = ["run", "step", "sampling"] + [c[2] for c in columns]
    body = []
    for (run, step, sampling) in sorted(rows, key=lambda row: (row[0], row[1] or 0, row[2])):
        datasets = rows[(run, step, sampling)]
        cells = [run, "-" if step is None else str(step), sampling or "-"]
        for dataset, sub, _, scale in columns:
            value = datasets.get(dataset, {}).get(sub)
            if value is None:
                cells.append("-")
            else:
                cells.append(f"{value * scale:.{precision}f}")
        body.append(cells)
    return header, body


def render_table(header, body, fmt):
    if fmt in ("csv", "tsv"):
        buf = io.StringIO()
        writer = csv.writer(buf, delimiter="," if fmt == "csv" else "\t")
        writer.writerow(header)
        writer.writerows(body)
        return buf.getvalue()
    widths = [max(len(row[i]) for row in [header] + body) for i in range(len(header))]
    def fmt_row(row):
        cells = [c.ljust(w) if i == 0 else c.rjust(w)
                 for i, (c, w) in enumerate(zip(row, widths))]
        sep = " | " if fmt == "markdown" else "  "
        line = sep.join(cells).rstrip()
        return f"| {line} |" if fmt == "markdown" else line
    lines = [fmt_row(header)]
    if fmt == "markdown":
        lines.append("|" + "|".join("-" * (w + 2) for w in widths) + "|")
    else:
        lines.append("-" * (sum(widths) + 2 * (len(widths) - 1)))
    lines += [fmt_row(row) for row in body]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("filters", nargs="*",
                        help="only include runs whose name contains one of these substrings")
    parser.add_argument("--roots", nargs="+", default=None,
                        help="directories to search (default: the existing ones of "
                             + ", ".join(DEFAULT_ROOTS) + ")")
    parser.add_argument("--sampling", default="all",
                        help="only include this remask/sampling type, e.g. top_1, top_2, threshold "
                             "(default: all found)")
    parser.add_argument("--steps", default=None,
                        help="comma-separated list of steps to include, e.g. 500,750,1000")
    parser.add_argument("--latest", action="store_true",
                        help="only keep the highest step of each run")
    parser.add_argument("--format", choices=["table", "markdown", "csv", "tsv"], default=None,
                        help="output format (default: table, or inferred from --out extension)")
    parser.add_argument("--out", default=None, metavar="FILE",
                        help="write the table to this file instead of stdout "
                             "(.csv/.tsv/.md pick the format unless --format is given)")
    parser.add_argument("--transpose", action="store_true",
                        help="datasets as rows, runs as columns (easier with few runs)")
    parser.add_argument("--precision", type=int, default=1, help="decimal places (default 1)")
    args = parser.parse_args()

    roots = args.roots or [r for r in DEFAULT_ROOTS if os.path.isdir(r)]
    if not roots:
        sys.exit("error: none of " + ", ".join(DEFAULT_ROOTS) + " found here; pass --roots")

    rows = discover(roots)
    if args.filters:
        rows = {k: v for k, v in rows.items() if any(f in k[0] for f in args.filters)}
    if args.sampling != "all":
        rows = {k: v for k, v in rows.items() if k[2] == args.sampling}
    if args.steps:
        steps = {int(s) for s in args.steps.split(",")}
        rows = {k: v for k, v in rows.items() if k[1] in steps}
    if args.latest:
        max_step = {}
        for run, step, _ in rows:
            max_step[run] = max(max_step.get(run, 0), step or 0)
        rows = {k: v for k, v in rows.items() if (k[1] or 0) == max_step[k[0]]}
    if not rows:
        sys.exit("no metrics found (checked: " + ", ".join(roots) + ")")

    header, body = build_table(rows, args.precision)
    if args.transpose:
        table = [list(col) for col in zip(*([header] + body))]
        header, body = table[0], table[1:]

    fmt = args.format
    if fmt is None:
        ext = os.path.splitext(args.out)[1].lower() if args.out else ""
        fmt = {".csv": "csv", ".tsv": "tsv", ".md": "markdown"}.get(ext, "table")
    text = render_table(header, body, fmt)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text)
        print(f"wrote {args.out}", file=sys.stderr)
    else:
        sys.stdout.write(text)


if __name__ == "__main__":
    main()

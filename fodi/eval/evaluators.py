"""Classes the compute metrics given ground truth/prediction pairs"""
import base64
import dataclasses
import io
import json
import logging
import os

from collections import defaultdict, Counter
from html import escape as html_escape
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import torch.distributed as dist
from PIL import Image
from torchmetrics import MeanMetric

from .arness import decoding_order, global_arness, local_arness
from .vqa import relaxed_correctness, select_mc_option, mmmu_score, real_world_qa_score, \
    muir_bench_mc
from ..html_utils import build_html_table, postprocess_prompt
from ..io import write_file
from ..data.academic_multi_image_datasets import BLINK
from ..torch_util import (
    get_global_rank,
    get_world_size,
)
from ..util import flatten_list

log = logging.getLogger(__name__)


def mean_metric(v):
    metric = MeanMetric(nan_strategy="error")
    metric.update(np.mean(v) if len(v)>0 else 0, len(v))
    return metric


@dataclasses.dataclass
class HtmlTable:
    """Returned as special metric for visualizing predictions"""
    rows: List[Dict[str, Any]]

    def get_html(self):
        return build_html_table(self.rows)


def gather_examples_as_html(
    n_examples, voc, metadatas, predictions,
    scores=None,
) -> HtmlTable:
    """Builds a HTML table visualization of the predictions"""

    n = len(predictions["predictions"])
    if n_examples is not None:
        # Divide by world size since we will aggregate visualization across all processes
        n = min(n, n_examples)
        n = (n + get_world_size() - 1) // get_world_size()
    rows = []
    new_tokens = predictions["predictions"]
    prompt_tokens = predictions["prompts"]
    for ix in range(n):
        prompt_text = postprocess_prompt(voc.decode(prompt_tokens[ix][prompt_tokens[ix] >= 0]))
        metadata = metadatas[ix]
        pred_seq = new_tokens[ix]
        pred_txt = voc.decode(pred_seq[pred_seq >= 0])

        image_src = None
        if "image_url" in metadata:
            image_src = metadata['image_url']
        elif "image" in metadata and isinstance(metadata["image"], np.ndarray):
            img = Image.fromarray(metadata["image"])
            image_data = io.BytesIO()
            img.save(image_data, format='JPEG')
            image_data = image_data.getvalue()
            image_src = f'data:image/jpeg;base64,{base64.b64encode(image_data).decode()}'
        elif "image" in metadata:
            with Image.open(metadata["image"]) as img:
                image_data = io.BytesIO()
                img.save(image_data, format='JPEG')
                image_data = image_data.getvalue()
            image_src = f'data:image/jpeg;base64,{base64.b64encode(image_data).decode()}'

        row = dict()
        if image_src is not None:
            row["image"] = f"<img style=\"max-height:500px;max-width:500px;height:auto;width:auto;\" src={image_src}><img>"
        row["prompt"] = html_escape(prompt_text)
        row["prediction"] = html_escape(pred_txt)

        if "answers" in metadata:
            gt = metadata["answers"]
        elif "answer" in metadata:
            gt = metadata["answer"]
        elif "caption" in metadata:
            gt = metadata["caption"]
        else:
            gt = None
        if gt is not None:
            if isinstance(gt, list):
                gt = "<br>".join(html_escape(x) for x in gt)
            else:
                gt = html_escape(gt)
            row["gt"] = gt
        if scores is not None:
            if isinstance(scores[ix], dict):
                for k, v in scores[ix].items():
                    if isinstance(v, str):
                        row[k] = v
                    elif isinstance(v, list):
                        row[k] = "<br>".join(html_escape(x) for x in v)
                    else:
                        row[k] = "" if v is None else f"{v:0.3f}"
            else:
                row["score"] = f"{scores[ix]:0.3f}"

        rows.append(row)
    return HtmlTable(rows)


class Evaluator:
    def __call__(self, metadatas, predictions, tokenizer, step=None):
        raise NotImplementedError()


class SavePredictions(Evaluator):

    @staticmethod
    def get_file_name(step, process_index):
        filename = ""
        if step is not None:
            filename += f"step{step}-"
        if get_world_size() > 1 and process_index is not None:
            filename += f"shard{process_index}"
        filename += "predictions"
        return filename

    def __init__(self, output_dir, json=True, save_tokens=True,
                 log_examples=10, table=100, save_unmask_pass=False):
        self.save_tokens = save_tokens
        self.save_unmask_pass = save_unmask_pass
        self.output_dir = output_dir
        self.log_examples = log_examples
        self.json = json
        self.table = table

    def __call__(self, metadatas, predictions, tokenizer,
                 step=None, scores=None):
        if not os.path.exists(self.output_dir):
            Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        new_tokens = predictions["predictions"]
        prompt_tokens = predictions["prompts"]
        json_data = []
        html_data = []

        n_no_eos = 0
        for tok in new_tokens:
            if not np.any(tok == tokenizer.eos_token_id):
                n_no_eos += 1
        if n_no_eos > 0:
            logging.warning(f"{n_no_eos}/{len(new_tokens)} ({n_no_eos/len(new_tokens):00.4f}) "
                            f"examples have no EOS, your inference tokens might be too short")

        for ex_ix, pred_seq in enumerate(new_tokens):
            text = tokenizer.decode(pred_seq[pred_seq >= 0])
            json_row = dict(prediction=text)
            if self.save_tokens:
                json_row["n_tokens"] = pred_seq.tolist()
            prompt_text = postprocess_prompt(tokenizer.decode(prompt_tokens[ex_ix][prompt_tokens[ex_ix] >= 0]))
            if tokenizer.adds_space:
                sep = " "
            else:
                sep = ""
            json_row["prompt"] = prompt_text
            # Without the passes (not a DiffusionMolmo2) ArnessEval raises
            if self.save_unmask_pass and "unmask_pass" in predictions:
                json_row["unmask_pass"] = predictions["unmask_pass"][ex_ix].tolist()

            metadata = metadatas[ex_ix]
            if ex_ix < self.log_examples:
                log.info("*"*30)
                if "example_id" in metadata:
                    log.info(metadata['example_id'])
                log.info(' '.join((prompt_text + sep + text.replace("\n", "\\n")).split()))
            json_row.update({k: v for k, v in metadata.items() if isinstance(v, (str, float, int))})
            json_data.append(json_row)

        json_file = None
        html_file = None
        metrics = {}

        if self.json:
            log.info("Save prediction JSON")
            if get_world_size() > 1 and self.json:
                if get_global_rank() == 0:
                    all_predictions = [None]*get_world_size()
                    dist.gather_object(json_data, all_predictions)
                    json_data = flatten_list(all_predictions)
                else:
                    dist.gather_object(json_data, None)
            if get_global_rank() == 0:
                write_file(
                    self.output_dir,
                    self.get_file_name(step, None) + ".json",
                    json.dumps(json_data, indent=2),
                    save_overwrite=True
                )
                log.info("done saving json")

        if self.table:
            metrics["prediction_table"] = gather_examples_as_html(self.table, tokenizer, metadatas, predictions)
        return metrics


class ArnessEval(Evaluator):
    """Local and global AR-ness@k of block-diffusion decoding (fodi/eval/arness.py,
    docs/arness.md), each the mean over the examples, from the forward pass that unmasked
    each token (`OLMoGenerateOutput.unmask_pass`)"""

    def __init__(self, ks):
        self.ks = ks

    def __call__(self, metadatas, predictions, tokenizer, step=None):
        passes = predictions.get("unmask_pass", [])
        if len(passes) != len(metadatas):
            raise ValueError("AR-ness needs a model whose generate reports the forward pass "
                             "that unmasked each token (DiffusionMolmo2)")
        orders = [decoding_order(unmask_pass, token_ids, tokenizer.eos_token_id)
                  for unmask_pass, token_ids in zip(passes, predictions["predictions"])]
        metrics = {}
        for k in self.ks:
            metrics[f"local_arness@{k}"] = mean_metric([local_arness(order, k) for order in orders])
            metrics[f"global_arness@{k}"] = mean_metric([global_arness(order, k) for order in orders])
        return metrics


def normalize_prediction(pred: str) -> str:
    """The answer-text preprocessing of `VqaEval`: the text after "Answer:" if there is one,
    otherwise the most frequent line of a multi-line response, with whitespace collapsed"""
    pred = pred.strip()
    if "Answer:" in pred:
        return pred.split("Answer:")[1].strip()
    if "\n" in pred:
        lines = [" ".join(x.strip().split()) for x in pred.split("\n")]
        counts = Counter(lines)
        max_count = max(counts.values())
        return [x for x in lines if counts[x] == max_count][0]
    return " ".join(pred.split())


class VqaEval(Evaluator):

    def __init__(self, score_fn, n_to_log=None):
        self.metric = score_fn
        assert len(set(self.metric)) == len(self.metric)
        self.n_to_log = n_to_log

    def __call__(self, metadatas, predictions, tokenizer, step=None):
        response_text = predictions["predictions_text"]
        prompt_text = predictions["prompts_text"]
        vocab = tokenizer
        score_lists = defaultdict(list)

        processed = []
        for ex_ix, pred in enumerate(response_text):
            metadata = metadatas[ex_ix]
            if "answer" in metadata:
                answers = metadata["answer"]
            elif "answers" in metadata:
                answers = metadata["answers"]
            else:
                answers = None
            if isinstance(answers, str):
                answers = [answers]

            pred = normalize_prediction(pred)
            processed.append((answers, pred))

        for ex_ix, (answers, pred) in enumerate(processed):
            metadata = metadatas[ex_ix]
            for metric in self.metric:
                if metric == "relaxed_correctness":
                    score = max(relaxed_correctness(ans, pred) for ans in answers)
                elif metric == "em":
                    score = pred.lower() in [x.lower() for x in answers]
                elif metric in ["mc_ai2d_transparent", "mc_ai2d_opaque"]: # mc split by transparency
                    has_transparent_box = metadata["has_transparent_box"]
                    abc_label = metadata["abc_label"]
                    # for abc_label, either evaluate on opaque or transparent boxes
                    if abc_label:
                        if metric == "mc_ai2d_transparent" and not has_transparent_box:
                            continue
                        elif metric == "mc_ai2d_opaque" and has_transparent_box:
                            continue
                    options = metadata["option_names"]
                    get_answer_idx = select_mc_option(pred, options)
                    score = get_answer_idx == metadata["answer_idx"]
                elif metric == "mmmu_score":
                    score = mmmu_score(answers, pred, metadata)
                elif metric == "real_world_qa_score":
                    score = real_world_qa_score(metadata["answer"], pred, metadata)
                else:
                    raise NotImplementedError(f"The VQA metric {metric} is not part of this release")
                score_lists[metric].append(score)

        out = {}
        for k, v in score_lists.items():
            out[k] = mean_metric(v)

        if self.n_to_log:
            score_to_log = score_lists[self.metric[0]]
            if len(score_to_log) != len(metadatas):
                score_to_log = None
            out["predictions"] = gather_examples_as_html(
                self.n_to_log, vocab, metadatas, predictions, score_to_log)
        return out


CV_BENCH_SOURCES = ["ADE20K", "COCO", "Omni3D"]
CV_BENCH_TASKS = ["Count", "Relation", "Depth", "Distance"]


class McBenchEval(Evaluator):
    """Multiple-choice perception benchmarks with the breakdowns of their official scorers

    The benchmark is `mode`. The option the model picked is read with `select_mc_option` for
    the repo's multiple-choice template, except that BLINK's own "(A)" prompt is parsed with
    `muir_bench_mc`. Next to the plain `accuracy` of every example:

    - `blink`: the accuracy of each of the 14 sub-tasks; `overall` is their mean, the official
      total
    - `cv_bench`: the accuracy per image source (`source_*`) and task (`task_*`);
      `accuracy_2d` is the mean of ADE20K and COCO, `accuracy_3d` that of Omni3D and `overall`
      the mean of the two, the official formula

    `overall` is the headline number of each benchmark, added by `InfEvaluator` from
    `aggregate` once the per-key metrics are synced. Every key is reported on every rank.
    """
    MODES = ["blink", "cv_bench"]

    def __init__(self, mode: str, n_to_log=None):
        assert mode in self.MODES, mode
        self.mode = mode
        self.n_to_log = n_to_log

    def is_correct(self, pred, metadata) -> bool:
        if self.mode == "blink":
            return muir_bench_mc(metadata["answer"], pred, metadata["options"])
        return select_mc_option(pred, metadata["option_names"]) == metadata["answer_idx"]

    def __call__(self, metadatas, predictions, tokenizer, step=None):
        scores = [
            self.is_correct(normalize_prediction(pred), metadata)
            for pred, metadata in zip(predictions["predictions_text"], metadatas)
        ]
        out = dict(accuracy=mean_metric(scores))
        if self.mode == "blink":
            per_key = {name: [] for name in BLINK.NAMES}
            for score, metadata in zip(scores, metadatas):
                per_key[metadata["sub_task"].replace(" ", "_")].append(score)
            out.update({k: mean_metric(v) for k, v in per_key.items()})
        elif self.mode == "cv_bench":
            per_key = {f"source_{s.lower()}": [] for s in CV_BENCH_SOURCES}
            per_key.update({f"task_{t.lower()}": [] for t in CV_BENCH_TASKS})
            for score, metadata in zip(scores, metadatas):
                per_key[f"source_{metadata['source'].lower()}"].append(score)
                per_key[f"task_{metadata['task'].lower()}"].append(score)
            out.update({k: mean_metric(v) for k, v in per_key.items()})
        if self.n_to_log:
            out["predictions"] = gather_examples_as_html(
                self.n_to_log, tokenizer, metadatas, predictions, scores)
        return out

    def aggregate(self, metrics):
        """The benchmark's headline number `overall` (and the official intermediate averages),
        computed from the synced per-key values"""
        if self.mode == "blink":
            return dict(overall=float(np.mean([metrics[name] for name in BLINK.NAMES])))
        accuracy_2d = (metrics["source_ade20k"] + metrics["source_coco"]) / 2
        accuracy_3d = metrics["source_omni3d"]
        return dict(accuracy_2d=accuracy_2d, accuracy_3d=accuracy_3d,
                    overall=(accuracy_2d + accuracy_3d) / 2)

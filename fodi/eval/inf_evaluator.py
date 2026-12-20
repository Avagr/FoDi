"""Class to evaluate models based on their generation outputs"""
import dataclasses
import itertools
import logging
from collections import defaultdict
from typing import List, Any, Optional

import torch
import torch.distributed as dist
import torchmetrics
import wandb
from tqdm import tqdm

from .evaluators import HtmlTable, VqaEval, SavePredictions, McBenchEval, ArnessEval
from ..config import BaseConfig
from ..data.data_loader import DataLoaderConfig
from ..diffusion.remaskers import RemaskingConfig, TopKRemasker, ThresholdRemasker
from ..nn.beam_search import SamplingConfig
from ..torch_util import (
    get_global_rank,
    get_world_size,
    move_to_device, barrier,
)
from ..util import flatten_list

log = logging.getLogger(__name__)


@dataclasses.dataclass
class InfEvaluator:
    """
    Evaluates the text outputs from a model on a task
    """
    metrics: List

    def __call__(self, predictions, example_metadata, tokenizer, device, step=None, **kwargs):
        inf_metrics = {}
        log.info("Computing metrics...")
        for metric in self.metrics:
            results = metric(example_metadata, predictions, step=step, tokenizer=tokenizer, **kwargs)
            for k in results:
                if k in inf_metrics:
                    log.warning(f"Metric {k} had multiple values")
            inf_metrics.update(results)

        log.info("Aggregating metrics...")
        resolved_metrics = {}
        # sort so metrics are iterated on in the same order on all devices
        for k in sorted(inf_metrics):
            v = inf_metrics[k]
            if isinstance(v, float):
                # Trust the Evaluator writer to provide aggregated metrics
                resolved_metrics[k] = v
            elif isinstance(v, torchmetrics.Metric):
                resolved_metrics[k] = v.to(device).compute().item()
            elif isinstance(v, HtmlTable):
                # Special case, we aggregate table rows from all devices to ensure we can always
                # have enough rows to show even if each device only eval-ed a few examples
                if get_global_rank() == 0:
                    all_predictions = [None] * get_world_size()
                    dist.gather_object(v, all_predictions)
                    all_rows = flatten_list([x.rows for x in all_predictions])
                    resolved_metrics[k] = wandb.Html(HtmlTable(all_rows).get_html())
                else:
                    dist.gather_object(v, None)
            elif isinstance(v, List):
                if get_global_rank() == 0:
                    all_predictions = [None] * get_world_size()
                    dist.gather_object(v, all_predictions)
                    resolved_metrics[k] = []
                    for pred in all_predictions:
                        resolved_metrics[k] += pred
                else:
                    dist.gather_object(v, None)
            else:
                raise ValueError(
                    f"Metric {v} not understood, must be aggregated between devices and of type float|List|HtmlTable|torchmetrics.Metric")

        # Some metrics need to some kind of more complex aggregation that cannot be done on the
        # individual worker, we hack those special cases in here
        for metric in self.metrics:
            if isinstance(metric, McBenchEval):
                # The headline number averages the synced per-category values
                resolved_metrics.update(metric.aggregate(resolved_metrics))
        return resolved_metrics


@dataclasses.dataclass
class EvaluatorConfig(BaseConfig):
    """Config for `Evaluator` objects that compute metrics"""

    n_to_log: int = 10
    """Num examples to log to console"""

    num_wandb_examples: int = 0
    """Num examples to log to Wandb as a HTML table"""

    save_predictions: Optional[str] = "_default"  # saves with default name to checkpoint dir
    """Where to save predictions files"""

    save_tokens: bool = False
    """If save predictions, should the tokens be saved"""

    arness_ks: List[int] = dataclasses.field(default_factory=list)
    """`DiffusionMolmo2` decoded one token per pass: report the local and global AR-ness@k of
    the decoding order for these k (`ArnessEval`, docs/arness.md) and, if save predictions,
    save the forward pass that unmasked each token with its prediction"""

    vqa_eval: str = ''
    """name(s) of VQA-style eval to run, can be a comma seperated list"""

    mc_bench_eval: str = ''
    """Multiple-choice perception benchmark with its official breakdowns (`McBenchEval`): blink
    or cv_bench"""

    def build(self, default_save_dir=None) -> InfEvaluator:
        evaluators = []
        save_predictions = self.save_predictions
        if save_predictions == "_default":
            if default_save_dir is None:
                logging.info("save_predictions is \"default\" but no default "
                             "save dir set so predictions will not be saved")
            save_predictions = default_save_dir
        if save_predictions:
            evaluators.append(SavePredictions(
                save_predictions,
                log_examples=self.n_to_log,
                save_tokens=self.save_tokens,
                save_unmask_pass=bool(self.arness_ks),
            ))
        if self.arness_ks:
            evaluators.append(ArnessEval(self.arness_ks))

        if self.vqa_eval:
            evaluators.append(VqaEval(self.vqa_eval.split(","), self.num_wandb_examples))
        if self.mc_bench_eval:
            evaluators.append(McBenchEval(self.mc_bench_eval, self.num_wandb_examples))
        return InfEvaluator(evaluators)


@dataclasses.dataclass
class InfDatasetEvaluator:
    """Evaluates a model on a dataset"""
    label: str
    dataloader: Any
    evaluator: InfEvaluator
    n_steps: int
    max_new_tokens: int = 448
    console_log_interval: Optional[int] = None
    console_log_all_ranks: bool = False
    sampling_parameters: Optional[SamplingConfig] = None
    remasking_parameters: Optional[RemaskingConfig] = None

    def run(self, model, device, autocast_precision, is_distributed, pbar=False):
        eval_dataloader = self.dataloader
        eval_it = iter(eval_dataloader)
        n_steps = self.n_steps
        if n_steps is not None and 0 <= n_steps < len(self.dataloader):
            eval_it = itertools.islice(eval_it, 0, n_steps)
            total_steps = n_steps
        else:
            total_steps = len(eval_dataloader)

        constraints = []
        from fodi.models.model import BlockDiffusionModel
        if self.sampling_parameters is None and self.remasking_parameters is None:
            sampler = None
        elif self.remasking_parameters is not None and isinstance(model, BlockDiffusionModel):
            match self.remasking_parameters.remasking_type:
                case "top_k":
                    sampler = TopKRemasker(
                        k=self.remasking_parameters.top_k,
                        eos_id=self.remasking_parameters.eos_id,
                        mask_id=self.remasking_parameters.mask_id
                    )
                case "threshold":
                    sampler = ThresholdRemasker(
                        threshold=self.remasking_parameters.threshold,
                        eos_id=self.remasking_parameters.eos_id,
                        mask_id=self.remasking_parameters.mask_id,
                        k=self.remasking_parameters.top_k,
                    )
                case _:
                    raise ValueError(f"Unsupported remasking type: {self.remasking_parameters.remasking_type}")
        else:
            if self.sampling_parameters != SamplingConfig():
                raise NotImplementedError(
                    f"{self.sampling_parameters}: only greedy decoding is part of this release")
            sampler = None
        all_metadata = []
        predictions = defaultdict(list)
        tok = model.config.build_tokenizer()
        pbar = pbar and get_global_rank() == 0
        for eval_step, batch in enumerate(tqdm(eval_it, total=total_steps, ncols=100, disable=not pbar)):
            batch_metadata = batch.pop("metadata")
            batch_inference = move_to_device(batch, device)
            with torch.inference_mode():
                with torch.autocast("cuda", enabled=True, dtype=autocast_precision):
                    olmo_gen_output = model.generate(
                        batch=batch_inference,
                        max_steps=self.max_new_tokens,
                        sampler=sampler,
                        constraints=constraints,
                        is_distributed=is_distributed,
                    )
            if isinstance(olmo_gen_output.token_ids, torch.Tensor):
                input_tokens = olmo_gen_output.token_ids[:, 0].detach().cpu().numpy()
            else:
                input_tokens = olmo_gen_output.token_ids
            prompt_tokens = batch_inference["input_ids"].detach().cpu().numpy()
            prediction_text = [tok.decode(x[x >= 0]) for x in input_tokens]
            pred = {
                "predictions": input_tokens,  # beam size of 1
                "prompts": prompt_tokens,
                "predictions_text": prediction_text,
                "prompts_text": [tok.decode(x[x >= 0]) for x in prompt_tokens],
            }
            if olmo_gen_output.unmask_pass is not None:
                pred["unmask_pass"] = olmo_gen_output.unmask_pass

            valid_ixs = [i for i, md in enumerate(batch_metadata) if md.get("valid", True)]
            all_metadata += [batch_metadata[i] for i in valid_ixs]
            for k, v in pred.items():
                for ix in valid_ixs:
                    predictions[k].append(v[ix])

            # Log to console.
            if self.console_log_interval and not pbar:
                if eval_step + 1 == n_steps or (eval_step + 1) % self.console_log_interval == 0:
                    if self.console_log_all_ranks:
                        log.info(
                            f"[rank={get_global_rank()} eval_step={eval_step + 1}/{total_steps}]",
                            extra={"all_ranks": True},
                        )
                    else:
                        log.info(f"[eval_step={eval_step + 1}/{total_steps}]")

        barrier()
        tokenizer = model.config.build_tokenizer()
        metrics = self.evaluator(predictions, all_metadata, tokenizer, device)
        return metrics


@dataclasses.dataclass
class InfDatasetEvaluatorConfig(BaseConfig):
    """Configuration for an inference evaluator"""

    label: Optional[str] = None
    """Label to use when logging"""

    data: DataLoaderConfig = dataclasses.field(default_factory=DataLoaderConfig)
    """Data to evaluate on"""

    evaluator: EvaluatorConfig = dataclasses.field(default_factory=EvaluatorConfig)
    """Evaluator to compute metrics from the generated outputs"""

    max_new_tokens: int = 448
    """Max number of tokens to generate"""

    device_batch_size: int = 4
    """Batch size"""

    sampling: SamplingConfig = dataclasses.field(default_factory=SamplingConfig)
    remasking: Optional[RemaskingConfig] = None

    subset_num_batches: Optional[int] = None
    """Number of matches to run on, if None use the entire dataset"""

    max_examples: Optional[int] = None
    """Max number of examples to run on, overrides `subset_num_batches`"""

    console_log_interval: Optional[int] = None
    """How often to log progress to console"""

    console_log_all_ranks: bool = False
    """Log eval progress to console from every rank instead of only rank 0"""

    include_image: bool = False
    """Include image in the metadata"""

    def build_dataset_evaluator(
            self,
            model_config,
            default_save_dir,
            device,
    ) -> InfDatasetEvaluator:
        global_batch_size = self.device_batch_size * get_world_size()
        if self.max_examples and self.max_examples > 0:
            max_steps = max(self.max_examples // global_batch_size, 1)
        elif self.subset_num_batches:
            max_steps = self.subset_num_batches
        else:
            max_steps = None

        eval_loader = self.data.build_eval_dataloader(
            model_config=model_config,
            batch_size=self.device_batch_size,
            for_inference=True,
            pad_batches=True,
            max_steps_for_padding=max_steps,
            include_image=self.include_image,
        )
        return InfDatasetEvaluator(
            label=self.label,
            dataloader=eval_loader,
            evaluator=self.evaluator.build(default_save_dir),
            n_steps=max_steps,
            max_new_tokens=self.max_new_tokens,
            console_log_interval=self.console_log_interval,
            console_log_all_ranks=self.console_log_all_ranks,
            sampling_parameters=self.sampling,
            remasking_parameters=self.remasking,
        )

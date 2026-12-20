"""Run this script with 'torchrun'."""
import dataclasses
import json
import logging
import re
from datetime import datetime
from os.path import dirname, join
from typing import Optional, List, Dict

import omegaconf
import torch
import wandb
from omegaconf import OmegaConf as om

from fodi.config import BaseConfig
from fodi.data.data_loader import DataLoaderConfig
from fodi.diffusion.remaskers import RemaskingConfig
from fodi.eval.inf_evaluator import InfDatasetEvaluator, EvaluatorConfig, \
    InfDatasetEvaluatorConfig
from fodi.eval.loss_evaluator import _is_hist
from fodi.io import file_exists, is_dir, write_file, read_file
from fodi.models.model import ModelBase
from fodi.models.model_config import BaseModelConfig
from fodi.nn.beam_search import SamplingConfig
from fodi.torch_util import (
    barrier,
    get_global_rank,
    get_local_rank,
    peak_gpu_memory,
    seed_all, )
from fodi.train.checkpointer import load_model_state
from fodi.util import (
    resource_path, log_metrics_to_console,
)

log = logging.getLogger(__name__)


@dataclasses.dataclass
class DatasetEvaluatorConfig(BaseConfig):
    """Configuration for an offline generative dataset evaluation"""

    label: str = omegaconf.MISSING

    data: DataLoaderConfig = dataclasses.field(default_factory=DataLoaderConfig)
    """Data to evaluate on"""

    device_batch_size: Optional[int] = None
    """Batch size"""

    subset_num_batches: Optional[int] = None
    """Number of matches to run on, if None use the entire dataset"""

    max_examples: Optional[int] = None
    """Max number of examples to run on, overrides `subset_num_batches`"""

    max_new_tokens: Optional[int] = 448
    """Max number of tokens to generate"""

    sampling: SamplingConfig  = dataclasses.field(default_factory=SamplingConfig)
    remasking: Optional[RemaskingConfig] = None

    generative_evaluator: Optional[EvaluatorConfig] = None
    """Specifies how to compute metrics and save the predictions"""

    eval_name: Optional[str] = None

    def build_evaluator(
            self, 
            model_config, 
            device, 
            default_save_dir, 
            console_log_interval, 
            include_image=False,
        ):
        if self.generative_evaluator is None:
            raise NotImplementedError("Loss evaluations are not part of this release")
        cfg = InfDatasetEvaluatorConfig(
            self.label, self.data, self.generative_evaluator,
            max_new_tokens=self.max_new_tokens,
            device_batch_size=self.device_batch_size,
            subset_num_batches=self.subset_num_batches,
            max_examples=self.max_examples,
            console_log_interval=console_log_interval,
            include_image=include_image,
            sampling=self.sampling,
            remasking=self.remasking,
        )
        return cfg.build_dataset_evaluator(
            model_config=model_config,
            device=device,
            default_save_dir=default_save_dir
        )


@dataclasses.dataclass
class EvalConfig(BaseConfig):
    """Configuration for offline generative dataset evaluations"""

    evaluations: List[DatasetEvaluatorConfig] = dataclasses.field(default_factory=list)
    """Inference Evaluation configurations."""

    load_path: str = ""
    """The directory to load the model from"""

    model: Optional[BaseModelConfig] = None
    """Model config to use, load the one in the `load_path`` if None"""
    console_log_interval: int = 10
    """How often to log what step we are on to console"""

    precision: Optional[str] = "fp32"
    """Autocase precision"""

    pbar: bool = True
    """Whether to show a tqdm progress bar"""

    seed: int = 6198
    """Random seed to torch/numpy, typically will not effect results"""

    save_to_checkpoint_dir: Optional[bool] = False
    """Use the checkpoint directory as `self.save_dir`"""

    eval_name: Optional[str] = None
    """Name to post-fix the evaluation outputs with"""

    skip_if_metrics_cached: bool = True
    """Skip a the metric file already exists in the save location, otherwise override it"""

    save_dir: Optional[str] = None
    """Where to save prediction, metrics, and visualizations"""

    include_image: bool = False
    """Include the image in the evaluation outputs"""

    load_bf16: bool = False
    """Load the model in bfloat16 if possible, this is usually safe for eval"""

    @property
    def autocast_precision(self) -> torch.dtype:
        if self.precision == "amp_bf16":
            return torch.bfloat16
        elif self.precision == "amp_fp16":
            return torch.float16
        elif self.precision == "fp32":
            return torch.float32
        else:
            raise ValueError(f"Unexpected precision type '{self.precision}'")

    def build(self) -> 'ModelEvaluator':
        return ModelEvaluator(self)


RESULT_FIELDS = ("max_examples", "subset_num_batches", "max_new_tokens", "sampling", "remasking", "guidance")
"""Fields of a `DatasetEvaluatorConfig` that change its metrics and are not part of the
name of the results directory. `guidance` (image-guided decoding) is not a field of this
release: metrics computed without it have `null` stored, which equals the missing field here"""


def check_cached_metrics(cached: Dict, evaluation: DatasetEvaluatorConfig, metric_file: str):
    """Raise if the cached metrics were computed with other settings than `evaluation`'s"""
    def result_settings(config):
        settings = {k: config.get(k) for k in RESULT_FIELDS}
        if settings["max_examples"] is not None and settings["max_examples"] <= 0:
            settings["max_examples"] = None  # both mean the whole split
        return settings

    stored = result_settings(cached["eval_config"])
    current = result_settings(om.to_container(om.create(evaluation)))
    changed = {k: (stored[k], current[k]) for k in RESULT_FIELDS if stored[k] != current[k]}
    if changed:
        raise ValueError(
            f"{metric_file} was computed with other settings, (cached, requested): {changed}. "
            f"Recompute it with skip_if_metrics_cached=false or keep both with an eval_name")


@dataclasses.dataclass
class ModelEvaluator:
    """Evaluates a model on multiple datasets"""
    config: 'EvalConfig'

    def get_save_dir(self, cfg: 'DatasetEvaluatorConfig') -> Optional[str]:
        """Get directory to save the eval results"""
        if not self.config.save_dir and not self.config.save_to_checkpoint_dir:
            return None

        if self.config.save_to_checkpoint_dir:
            # Without the strip, "run/step100/" would save inside the checkpoint and
            # "run/step100" next to it, each with a cache the other never sees
            base = dirname(self.config.load_path.rstrip("/"))
        else:
            base = self.config.save_dir

        # If the load path has a step indicator, use it in the save dir name
        step_match = re.match(".*/(?:step|bk)([0-9]+).*",  self.config.load_path)
        if step_match is not None:
            step = int(step_match.group(1))
        else:
            step = None
        mixture_or_task_name = cfg.data.dataset
        if '=' in mixture_or_task_name: # remove filename, usually followed by '='
            mixture_or_task_name = mixture_or_task_name.split('=')[0]
        split = cfg.data.split
        name = f"predictions"
        if step is not None:
            name = f"{name}-ck{step}-{mixture_or_task_name}-{split}"
        else:
            name = f"{name}-{mixture_or_task_name}-{split}"
        suffix = ""
        if cfg.eval_name:
            suffix += "-" + cfg.eval_name
        elif self.config.eval_name:
            suffix += "-" + self.config.eval_name
        if cfg.remasking is None:
            return join(base, name + suffix)
        if cfg.remasking.tag() == "top_1":
            # The runs before 2026-11-09 named every top-k result top_k, all with k = 1:
            # their results are the k = 1 cache and a rerun writes over them
            legacy = join(base, f"{name}-top_k{suffix}")
            if is_dir(legacy):
                return legacy
        return join(base, f"{name}-{cfg.remasking.tag()}{suffix}")

    def get_metric_file(self, cfg: 'DatasetEvaluatorConfig'):
        save_dir = self.get_save_dir(cfg)
        if save_dir:
            return join(self.get_save_dir(cfg), "metrics.json")
        else:
            return None

    def initialize_and_load_model(self) -> ModelBase:
        cfg = self.config
        torch.cuda.set_device(f"cuda:{get_local_rank()}")
        device = torch.device("cuda")

        if self.config.model:
            model_cfg = self.config.model
        else:
            model_cfg_path = resource_path(cfg.load_path, "config.yaml")
            model_cfg = BaseModelConfig.load(model_cfg_path, key="model", validate_paths=False)
        with torch.device("meta"):
            model: ModelBase = model_cfg.build_model(
                diffusion_config=model_cfg.mm_preprocessor.diffusion_config
            )
            if model_cfg.mm_preprocessor.diffusion_config is not None:
                logging.info(f"Using diffusion config:")
                logging.info(model_cfg.mm_preprocessor.diffusion_config)

        model.to_empty(device=device)
        load_model_state(cfg.load_path, model)
        model.eval()
        if self.config.load_bf16:
            model.to(torch.bfloat16)
            logging.info("Converted model to bfloat16")
        torch.cuda.empty_cache()

        # Just in case the model is doing randomization even during eval
        seed_all(cfg.seed)

        dtype = model.embedding_dtype()
        log.info(f"Model weight dtype: {dtype}")
        log.info(f"Total number of parameters: {model.num_params():,d}")
        log.info(f"Number of non-embedding parameters: {model.num_params(include_embedding=False):,d}")
        log.info(f"Peak GPU Memory (MB) before FSDP: {int(peak_gpu_memory() or 0)}")
        barrier()
        return model, device

    def run(self):
        config = self.config
        assert len(config.evaluations) > 0

        # Load any metrics that were cached
        cfg_to_metrics = {}
        for cfg in config.evaluations:
            if self.config.skip_if_metrics_cached:
                metric_file = self.get_metric_file(cfg)
                if metric_file and file_exists(metric_file):
                    logging.info(f"Loading pre-computed metrics for {cfg.label} from {metric_file}")
                    cached = json.loads(read_file(metric_file))
                    check_cached_metrics(cached, cfg, metric_file)
                    if get_global_rank() == 0:
                        cfg_to_metrics[cfg.label] = cached["metrics"]
                    else:
                        # Still set with a empty dict to mark that this eval can can be skipped
                        cfg_to_metrics[cfg.label] = {}

        # Possibly return early if everything was cached
        if all(x.label in cfg_to_metrics for x in config.evaluations):
            logging.info("All metrics cached, checkpoint will not be loaded")
            all_metrics = {}
            for name, metrics in cfg_to_metrics.items():
                all_metrics.update({f"{name}/{k}": v for k, v in metrics.items()})
            to_print = {k: v for k, v in all_metrics.items() if isinstance(v, (int, float, str))}
            log_metrics_to_console("all-metrics", to_print)
            return all_metrics

        # Initialize the model
        model, device = self.initialize_and_load_model()

        all_metrics = {}
        for eval_ix, evaluation in enumerate(config.evaluations):
            if evaluation.label in cfg_to_metrics:
                continue

            if len(config.evaluations) == 1:
                logging.info(f"Starting inference {evaluation.label}")
            else:
                logging.info(f"Starting inference {evaluation.label} ({eval_ix+1}/{len(config.evaluations)})")

            metrics_file = self.get_metric_file(evaluation)
            if metrics_file and file_exists(metrics_file):
                if self.config.skip_if_metrics_cached:
                    raise ValueError(f"{metrics_file} exists but skip_if_metrics_cached is True")
                logging.warning(f"{metrics_file} already exists! File will be overwritten")

            save_dir = self.get_save_dir(evaluation)
            evaluator: InfDatasetEvaluator = evaluation.build_evaluator(
                model.config, device, save_dir, self.config.console_log_interval,
                self.config.include_image)
            metrics = evaluator.run(
                model, device,
                autocast_precision=self.config.autocast_precision,
                is_distributed=False,
                pbar=self.config.pbar,
            )

            # Post-process the metrics by saving the wandb.Html outputs to disk
            if save_dir and get_global_rank() == 0:
                for k, v in list(metrics.items()):
                    if _is_hist(k):
                        # FIXME Ideally we would save the histogram as a PNG
                        del metrics[k]
                        continue
                    if isinstance(v, wandb.Html):
                        filename = f"{evaluation.label}-{k}.html"
                        write_file(save_dir, filename, v.html, True)
                        metrics[k] = join(save_dir, filename)

            to_print = {k: v for k, v in metrics.items() if isinstance(v, (int, float, str))}
            if metrics_file and get_global_rank() == 0:
                to_save = dict(
                    metrics=metrics,
                    date=datetime.now().strftime("%m/%d/%Y, %H:%M"),
                    eval_config=om.to_container(om.create(evaluation)),
                    model_config=om.to_container(om.create(model.config)),
                )
                write_file(save_dir, "metrics.json", json.dumps(to_save, indent=2), True)
            log_metrics_to_console(evaluation.label, to_print)
            cfg_to_metrics[evaluation.label] = metrics
            torch.cuda.empty_cache()

        all_metrics = {}
        for name, metrics in cfg_to_metrics.items():
            all_metrics.update({f"{name}/{k}": v for k, v in metrics.items()})

        if len(config.evaluations) > 1:   # print aggregated metrics if doing multiple evaluations
            to_print = {k: v for k, v in all_metrics.items() if isinstance(v, (int, float, str))}
            log_metrics_to_console("all-metrics", to_print)
        return all_metrics

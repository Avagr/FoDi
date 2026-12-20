from __future__ import annotations

import gc
import json
import logging
import math
import random
import time
from collections import deque, defaultdict
from dataclasses import dataclass, field
from datetime import timedelta
from os.path import join
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import wandb
from torch.utils.data import DataLoader
from torch.utils.data import IterableDataset

from .trainer_config import (
    SpeedMonitorConfig, CheckpointType,
    TrainConfig, BatchDivisor,
)
from fodi.data.iterable_dataset_mixture import IterableDatasetMixture, WorkerState, \
    IterableDataMixtureCheckpoint, get_dataset_sample_counts
from fodi.eval.loss_evaluator import LossMetrics
from fodi.exceptions import OLMoConfigurationError
from fodi.models.model import ModelBase
from fodi.train.optim import Optimizer, Scheduler, SchedulerUnits
from fodi.torch_util import (
    barrier,
    gc_cuda,
    get_fs_local_rank,
    get_global_rank,
    get_world_size,
    move_to_device,
    peak_gpu_memory,
    synchronize_flag,
    clip_grad_norm, )
from fodi.io import PathOrStr, clear_directory, normalize_path, write_file
from fodi.train.checkpointer import Checkpointer
from ..data.dynamic_packer import EXAMPLE_SUBSEGMENT_INCREMENT
from ..util import flatten_lists, format_timedelta


log = logging.getLogger(__name__)


@dataclass
class BatchStatsMonitor:
    """Tracks batch-statics to log to wandb"""

    max_window_size: int = 20
    sync_nodes: bool = True
    _batch_stats: Deque[Dict[str, float]] = field(default_factory=lambda: deque([]))

    def log_batch(self, batch, additional_metrics):
        input_ids = batch["input_ids"]
        non_masked = (input_ids >= 0).to(dtype=torch.float32)
        stats = {
            "batch/non_masked_tokens": non_masked.sum(-1).mean(),
            "batch/per_non_masked_tokens": non_masked.mean(),
            "batch/examples_truncated": non_masked[:, -1].mean(),
        }

        for k, v in additional_metrics.items():
            stats[f"batch/{k}"] = v

        if "images" in batch:
            stats["batch/per_non_masked_images"] = 1.0 - torch.all(batch["images"] == -1, -1).float().mean()
        if "loss_masks" in batch:
            mask = (batch["loss_masks"] > 0).to(dtype=torch.float32)
            stats["batch/loss_tokens"] = mask.sum(-1).mean()
            stats["batch/per_loss_tokens"] = mask.mean()
        if "subsegment_ids" in batch:
            subsegment_ids = batch["subsegment_ids"]
            n_packed = (subsegment_ids.max(-1).values // EXAMPLE_SUBSEGMENT_INCREMENT).float().mean() + 1
            stats["batch/n_packed"] = n_packed
            n_segments = 0
            for ex_subsegment_ids in subsegment_ids:
                values = torch.unique(ex_subsegment_ids)
                # Count unique non-padding and non-image subsegments
                n_segments += ((values != -1) & (values % EXAMPLE_SUBSEGMENT_INCREMENT != 10000)).sum()
            stats["batch/n_segments"] = n_segments / len(subsegment_ids)
        else:
            stats["batch/n_packed"] = torch.ones((), device=input_ids.device)
            stats["batch/n_segments"] = torch.ones((), device=input_ids.device)

        self._batch_stats.append(stats)
        if len(self._batch_stats) > self.max_window_size:
            self._batch_stats.popleft()

    def reset(self) -> None:
        self._batch_stats.clear()

    def check(self, device):
        stats = defaultdict(list)
        for batch in self._batch_stats:
            for k, v in batch.items():
                stats[k].append(v)

        out = {}
        for k, v in stats.items():
            v = torch.stack(v).mean()
            if self.sync_nodes:
                v = v.to(device)
                dist.all_reduce(v)
                v.div_(get_world_size())
            out[k] = v.item()
        return out


@dataclass
class SpeedMonitor:
    """Logs speen information for wandb"""

    cfg: SpeedMonitorConfig
    global_total_tokens: int = 0
    stats: Deque[Tuple[float, int, int]] = field(default_factory=lambda: deque([]))

    def batch_start(self, global_total_tokens: int, device_batch_num_tokens: int, device_batch_num_loss_tokens: int, record: bool = True) -> None:
        self.global_total_tokens = global_total_tokens
        if record:
            if len(self.stats) >= self.cfg.window_size:
                self.stats.popleft()
            self.stats.append((
                time.monotonic(),
                device_batch_num_tokens,
                device_batch_num_loss_tokens
            ))

    def reset(self) -> None:
        self.stats.clear()

    def check(self) -> Dict[str, float]:
        metrics: Dict[str, float] = {"throughput/total_tokens": self.global_total_tokens}
        if self.stats:
            interval_seconds = time.monotonic() - self.stats[0][0]
            interval_batches = len(self.stats)
            interval_tokens = sum(x[1] for x in self.stats)
            interval_loss_tokens = sum(x[2] for x in self.stats)
            metrics["throughput/device/loss_tokens_per_second"] = interval_loss_tokens / interval_seconds
            metrics["throughput/device/tokens_per_second"] = interval_tokens / interval_seconds
            metrics["throughput/device/batches_per_second"] = interval_batches / interval_seconds
        return metrics


@dataclass
class LRMonitor:
    """Logs learning rate information for wandb"""
    optim: torch.optim.Optimizer

    def check(self) -> Dict[str, float]:
        group_lrs = {}
        for group in self.optim.param_groups:
            if group['group_name'] in group_lrs:
                assert group_lrs[group['group_name']] == group['lr']
            else:
                group_lrs[group['group_name']] = group['lr']
        return {f"optim/{name}_lr": lr for name, lr in group_lrs.items()}


def cross_entropy_loss(
    logits, labels, ignore_index: int = -100, reduction: str = "mean", compute_z_loss: bool = False, z_loss_scale: float = 1e-4,
):
    loss = F.cross_entropy(logits, labels, ignore_index=ignore_index, reduction=reduction)

    if not compute_z_loss:
        return loss, None

    z_squared = logits.logsumexp(-1).pow(2)
    if reduction == "mean":
        z_squared = (z_squared * (labels != ignore_index)).mean()
    elif reduction == "sum":
        z_squared = (z_squared * (labels != ignore_index)).sum()

    z_loss = z_loss_scale * z_squared

    return loss, z_loss


@dataclass
class Trainer:
    cfg: TrainConfig
    model: ModelBase
    fsdp_model: ModelBase
    optim: Optimizer
    scheduler: Scheduler
    train_loader: DataLoader
    device: torch.device
    checkpointer: Checkpointer
    epoch: Optional[int] = None
    global_step: int = 0

    global_train_examples_seen_this_epoch: int = 0
    """Tracks the global number of training examples seen in the current epoch for the purpose of restoring
    the data loader position on restarts."""

    global_train_tokens_seen: int = 0
    """Tracks the global total number of tokens trained on."""

    checkpoints: List[Path] = field(default_factory=list)
    min_train_loss: float = float("inf")
    cur_train_loss: float = float("inf")
    loss_fn: Callable[..., torch.Tensor] = field(default_factory=lambda: cross_entropy_loss)  # type: ignore
    last_sharded_checkpoint_step: Optional[int] = None
    _train_metrics: Any = None
    _batch_metrics: List = field(default_factory=list)
    _start_time: float = 0.0
    _start_step: Optional[int] = None
    _train_start_time: Optional[float] = None
    _gc_init_state: bool = True
    _cancelled: bool = False
    _cancel_reason: Optional[str] = None
    _data_worker_states: Optional[Dict[int, WorkerState]] = field(default_factory=dict)

    def __post_init__(self):
        # Make sure we're using a shared filesystem.
        if get_fs_local_rank() != get_global_rank():
            raise OLMoConfigurationError(
                "Checkpointing to a local directory requires a shared filesystem. "
                "If you do have a shared filesystem please set the env var 'OLMO_SHARED_FS=1' "
                "or set 'FS_LOCAL_RANK' to the global rank for each process."
            )

        self._train_metrics = LossMetrics(self.device)

    @property
    def dataset(self) -> IterableDataset:
        return self.train_loader

    @property
    def max_steps(self) -> int:
        if isinstance(self.cfg.max_duration, int):
            return self.cfg.max_duration
        elif isinstance(self.cfg.max_duration, str):
            if self.cfg.max_duration.endswith(("T", "ep")):
                raise NotImplementedError(
                    f"max_duration={self.cfg.max_duration}: token and epoch units are not part of this release")
            # convert to float *first* to handle scientific notation
            return int(float(self.cfg.max_duration))
        else:
            raise TypeError(f"expected int or str for 'max_duration', found {type(self.cfg.max_duration)}")

    @property
    def scheduler_current(self) -> int:
        if self.cfg.scheduler.units == SchedulerUnits.steps:
            return self.global_step
        else:
            raise NotImplementedError(self.cfg.scheduler.units)

    @property
    def scheduler_max(self) -> int:
        if self.cfg.scheduler.units == SchedulerUnits.steps:
            return self.max_steps
        else:
            raise NotImplementedError(self.cfg.scheduler.units)

    def trainer_state_dict(self) -> Dict[str, Any]:
        if self.cfg.data.packing and self.cfg.data.packing.track_packing_state:
            # Get a checkpoint that will preserve the packing state
            # We broadcast the dataloader checkpoint to all processes since it is
            # light-weight and that will ensure things will work if we resume from
            # a different world size
            worker_states = list(self._data_worker_states.values())
            if get_world_size() > 1:
                states = [None] * get_world_size()
                dist.all_gather_object(states, worker_states)
                worker_states = flatten_lists(states)
            num_workers = self.cfg.data.num_workers or 1
            data_checkpoint = IterableDataMixtureCheckpoint(
                worker_states, get_world_size(), num_workers, next_worker_id=self.global_step % num_workers)
        else:
            data_checkpoint = None

        return {
            "epoch": self.epoch,
            "global_step": self.global_step,
            "global_train_examples_seen_this_epoch": self.global_train_examples_seen_this_epoch,
            "global_train_tokens_seen": self.global_train_tokens_seen,
            "world_size": get_world_size(),
            "num_workers": self.cfg.data.num_workers,
            "checkpoints": self.checkpoints,
            "data_checkpoint": data_checkpoint,
            "rng": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.random.get_rng_state(),
                "cuda": torch.cuda.get_rng_state(),
            },
        }

    def load_trainer_state_dict(self, state_dict: Dict[str, Any]) -> None:
        # Checkpoint paths.
        normalized_save_folder = normalize_path(self.cfg.save_folder)

        def _is_ours(filename):
            return normalize_path(filename).startswith(normalized_save_folder)

        self.checkpoints = [
            path for path in state_dict["checkpoints"] if _is_ours(path)]

        # Dataset / dataloader position.
        checkpoint_epoch = state_dict.get("epoch", 0)
        self.global_step = state_dict["global_step"]
        self.global_train_examples_seen_this_epoch = state_dict["global_train_examples_seen_this_epoch"]
        self.global_train_tokens_seen = state_dict["global_train_tokens_seen"]

        if not self.cfg.restore_dataloader:
            self.epoch = 0
            self.global_train_tokens_seen = 0
            self.global_train_examples_seen_this_epoch = 0
        elif self.epoch is None:
            self.epoch = checkpoint_epoch
        elif checkpoint_epoch != self.epoch:
            log.info(f"Starting new epoch (epoch = {self.epoch})")
            self.global_train_examples_seen_this_epoch = 0

        if state_dict.get("data_checkpoint"):
            assert isinstance(self.dataset.dataset, IterableDatasetMixture)
            log.info("Data loader restoring from checkpoint...")
            checkpoint = state_dict["data_checkpoint"]
            self.dataset.dataset.resume_from = checkpoint
            if (
                checkpoint.world_size != get_world_size() or
                checkpoint.num_workers != (self.cfg.data.num_workers or 1)
            ):
                log.warning("Num workers/world size has changed, the order of "
                            "future examples will be changed")

        elif self.global_train_examples_seen_this_epoch > 0:
            assert isinstance(self.dataset.dataset, IterableDatasetMixture)
            log.info(f"Data loader will start at instance index {self.global_train_examples_seen_this_epoch:,d}")
            self.dataset.dataset.resume_from_index = self.global_train_examples_seen_this_epoch

        # RNG states.
        if "rng" in state_dict and state_dict.get("world_size", get_world_size()) == get_world_size():
            log.info("Restoring RNG states...")
            rng_state = state_dict["rng"]
            self.restore_rng_state(rng_state)
        else:
            log.warning(
                "Trainer will not restore RNG states since the RNG states in the checkpoint are missing or invalid. "
                "This typically happens when restoring from an unsharded checkpoint or a checkpoint that was saved "
                "with a different world size. If that's the case you can safely ignore this warning."
            )

    def restore_rng_state(self, rng_state: Dict[str, Any]) -> None:
        random.setstate(rng_state["python"])
        np.random.set_state(rng_state["numpy"])
        torch.set_rng_state(rng_state["torch"])
        torch.cuda.set_rng_state(rng_state["cuda"])

    def save_checkpoint(self, checkpoint_type: CheckpointType, optim=True) -> Tuple[PathOrStr, Optional[PathOrStr]]:
        if checkpoint_type == CheckpointType.sharded:
            suffix = ""
            current_checkpoints = self.checkpoints
            num_checkpoints_to_keep = self.cfg.save_num_checkpoints_to_keep
        else:
            raise NotImplementedError(checkpoint_type)

        self.last_sharded_checkpoint_step = self.global_step

        # Zero-gradients to avoid gathering them.
        self.optim.zero_grad(set_to_none=True)

        checkpoint_dir = join(self.cfg.save_folder, f"step{self.global_step}{suffix}")
        current_checkpoints.append(checkpoint_dir)

        # torch.distributed.checkpointing can experience weird transients errors, where one
        # process will hit "800 operation not permitted"
        # barrier/synchronize/gc to try and fix the issue
        gc_cuda()
        barrier()
        torch.cuda.synchronize(self.device)

        self.checkpointer.save(
            checkpoint_dir,
            self.fsdp_model,
            self.optim if optim else None,
            self.trainer_state_dict(),
            config=self.cfg,
        )

        self.save_dataset_sample_counts()

        self.remove_checkpoints(current_checkpoints, num_checkpoints_to_keep)
        barrier()
        gc_cuda()
        return checkpoint_dir

    def save_dataset_sample_counts(self):
        """Write per-dataset counts of training samples consumed so far to the save folder

        Must be called from all ranks. The counts track the data workers' sampling stream, so
        they can run ahead of the samples actually trained on by up to the examples still
        buffered in the packers and prefetch queues.
        """
        if not (self.cfg.data.packing and self.cfg.data.packing.track_packing_state):
            return
        worker_states = list(self._data_worker_states.values())
        if get_world_size() > 1:
            states = [None] * get_world_size()
            dist.all_gather_object(states, worker_states)
            worker_states = flatten_lists(states)
        if get_global_rank() != 0:
            return
        counts = get_dataset_sample_counts(worker_states)
        if counts is None:
            return
        names = getattr(self.dataset.dataset, "dataset_names", None)
        if not names or len(names) != len(counts):
            names = [f"dataset_{ix}" for ix in range(len(counts))]
        contents = json.dumps(dict(
            global_step=self.global_step,
            total_samples=int(sum(counts)),
            samples_per_dataset={name: int(n) for name, n in zip(names, counts)},
        ), indent=2)
        write_file(self.cfg.save_folder, "dataset_sample_counts.json", contents, save_overwrite=True)

    def restore_checkpoint(
        self,
        load_path: PathOrStr,
        local_cache: Optional[PathOrStr] = None,
        load_optimizer_state: bool = True,
        load_trainer_state: bool = True,
        allow_missing_keys: bool = False
    ):
        trainer_state = self.checkpointer.load(
            load_path, self.fsdp_model, self.optim,
            load_optimizer_state=load_optimizer_state,
            load_trainer_state=load_trainer_state,
            # allow_missing_keys=allow_missing_keys
        )
        if load_trainer_state:
            self.load_trainer_state_dict(trainer_state)
            if self.global_step >= self.cfg.stop_at:
                raise ValueError(f"Checkpointed it at {self.global_step}, but stop_at is {self.cfg.stop_at}")
            if self.global_step >= self.max_steps:
                raise ValueError(f"Checkpointed it at {self.global_step}, but max steps is {self.max_steps}")
        gc_cuda()
        barrier()

    def _remove_sharded_checkpoint(self, idx: int, checkpoints: List[Path]):
        oldest_checkpoint = checkpoints.pop(idx)
        barrier()
        if get_fs_local_rank() == 0:
            clear_directory(oldest_checkpoint)
        barrier()

    def remove_checkpoints(self, current_checkpoints, num_checkpoints_to_keep):
        if num_checkpoints_to_keep > 0:
            while len(current_checkpoints) > num_checkpoints_to_keep:
                self._remove_sharded_checkpoint(0, current_checkpoints)

    def move_to_device(self, batch, device):
        return move_to_device(batch, device)

    def model_forward(
        self, batch: Dict[str, Any], compute_z_loss: bool = False
    ) -> Tuple:
        # shape: (batch_size, seq_len, vocab_size)
        loss_masks = batch["loss_masks"]
        labels = batch["labels"]
        response_mask = (loss_masks > 0)

        keys_to_exclude = ["loss_masks", "labels"]

        with torch.autocast("cuda", dtype=self.cfg.autocast_precision):
            model_out = self.fsdp_model(
                **{k: v for k, v in batch.items() if k not in keys_to_exclude},
                response_mask=response_mask,
                response_logits_only=self.cfg.response_logits_only
            )
            logits = model_out.logits
            # get the sharded loss masks from forward pass of the model instead
            loss_masks = model_out.loss_masks if model_out.loss_masks is not None else loss_masks
            loss_masks = (loss_masks * (loss_masks > 0)).view(-1)
            # get the sharded labels
            labels = model_out.labels if model_out.labels is not None else labels
            labels = labels.long().view(-1)
            response_mask = model_out.response_mask if model_out.response_mask is not None else response_mask

            # An fp32 copy for numerical stability
            logits_for_loss = logits.view(-1, logits.size(-1)).to(torch.float32)
            if self.cfg.response_logits_only:
                loss_masks = loss_masks[response_mask.view(-1)]
                labels = labels[response_mask.view(-1)]
            else:
                labels.masked_fill_(~(loss_masks > 0), -100)
            ce_loss, z_loss = self.loss_fn(
                logits_for_loss,
                labels,
                ignore_index=-100,
                reduction="none",
                compute_z_loss=compute_z_loss,
                z_loss_scale=self.cfg.softmax_auxiliary_loss_scale,
            )

        loss_masks = loss_masks.to(dtype=ce_loss.dtype)
        ce_loss = torch.dot(ce_loss, loss_masks)
        z_loss = torch.dot(z_loss, loss_masks) if z_loss is not None else None

        return ce_loss, z_loss, model_out

    def train_batch(self, batch: Dict[str, Any], compute_metrics) -> Tuple[torch.Tensor, Optional[Dict]]:
        # Split into micro-batches.
        micro_batches = self.split_batch(batch)
        loss_masks = batch["loss_masks"] * (batch["loss_masks"] > 0)
        if self.cfg.batch_divisor == BatchDivisor.global_batch:
            batch_size_in_tokens = loss_masks.sum()
            dist.all_reduce(batch_size_in_tokens)
            batch_size_in_tokens.div_(get_world_size())
        else:
            raise ValueError()
        del batch  # in case this helps reduce memory
        assert batch_size_in_tokens > 0

        total_loss = torch.tensor(0.0, device=self.device)
        for m_b, micro_batch in enumerate(micro_batches):
            ce_loss, z_loss, model_out = self.model_forward(
                micro_batch, compute_z_loss=self.cfg.softmax_auxiliary_loss)
            if compute_metrics:
                self._train_metrics.update(micro_batch, model_out, ce_loss, z_loss)

            # In case this helps with memory utilization.
            del micro_batch

            ce_loss = ce_loss.sum() / batch_size_in_tokens

            # Get loss to optimize for.
            if self.cfg.softmax_auxiliary_loss:
                z_loss = z_loss.sum() / batch_size_in_tokens
                loss = ce_loss + z_loss
            else:
                loss = ce_loss

            del model_out

            # Run backward pass.
            loss.backward()
            total_loss += loss.detach()

        return total_loss

    def train_step(self, batch: Dict[str, Any], compute_metrics: bool = True) -> Dict[str, float]:
        metrics: Dict[str, float] = {}

        # Zero-gradients.
        self.optim.zero_grad(set_to_none=True)

        # Move tensors to the right device.
        batch = self.move_to_device(batch, self.device)

        # Run forward-backward pass
        if compute_metrics:
            self._train_metrics.reset()
        loss = self.train_batch(batch, compute_metrics)

        if torch.isnan(loss) or torch.isinf(loss):
            raise RuntimeError(f"NaN or Inf loss detected: {loss.item()}")

        if compute_metrics:
            metrics = {f"train/{k}": v for k, v in self._train_metrics.compute().items()}
        else:
            metrics = {}

        should_log_optim_metrics_this_step = self.should_log_optim_metrics_this_step()
        if should_log_optim_metrics_this_step:
            # No current implementation of per-parameter metrics because I am not sure the
            # old very complex one makes sense anymore
            raise NotImplementedError()

        # Clip gradient norms, norms are clipped per group name
        # Note group name might have multiple optimizer param groups
        param_norm_groups = defaultdict(list)
        for group in self.optim.param_groups:
            param_norm_groups[group["group_name"]].append(group)
        optim_metrics = {}
        grad_norms = []

        max_grad_norm = self.scheduler.get_max_grad_norm(
            self.cfg.max_grad_norm, self.scheduler_current, self.scheduler_max)
        if max_grad_norm is not None:
            for group_name, groups in param_norm_groups.items():
                params = flatten_lists(group["params"] for group in groups)
                grad_norm = clip_grad_norm(params, max_grad_norm=max_grad_norm)
                grad_norms.append(grad_norm)
                optim_metrics[f"{group_name}_grad_norm"] = grad_norm

        # Adjust the learning rate.
        initial_lr_dict = {
            "connector": self.cfg.optimizer.connector_learning_rate,
            "vit": self.cfg.optimizer.vit_learning_rate,
            "llm": self.cfg.optimizer.llm_learning_rate,
        }
        for group in self.optim.param_groups:
            group["lr"] = self.scheduler.get_lr(
                initial_lr_dict[group["group_name"]],
                self.scheduler_current,
                self.scheduler_max,
                group["group_name"],
            )

        # Optimizer step.
        self.optim.step()

        # Collect metrics and check for NaN loss.
        # NOTE: this involves a bunch of host-device syncs so we wait until the last moment to do this.
        for key, value in optim_metrics.items():
            metrics[f"optim/{key}"] = value.item()
        self.cur_train_loss = loss.item()
        self.min_train_loss = min(self.min_train_loss, self.cur_train_loss)
        return metrics

    def split_batch(self, batch: Dict[str, Any]) -> List[Dict[str, Any]]:
        microbatch_size = self.cfg.device_train_microbatch_size
        batch_size = batch["input_ids"].shape[0]
        if batch_size <= microbatch_size:
            return [batch]
        else:
            micro_batches = {}
            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    micro_batches[key] = value.split(microbatch_size, dim=0)
                elif isinstance(value, list):
                    micro_batches[key] = [
                        value[microbatch_size * i : microbatch_size * i + microbatch_size]
                        for i in range(math.ceil(batch_size / microbatch_size))
                    ]
                else:
                    raise ValueError(f"unexpected item in batch: '{key}={value}'")
            return [
                {key: value[i] for key, value in micro_batches.items()}  # type: ignore
                for i in range(len(micro_batches["input_ids"]))
            ]

    def system_metrics(self) -> Dict[str, float]:
        metrics = {}
        if self.global_step < 3 or self.global_step % 10 == 0:
            peak_gpu_mb = peak_gpu_memory()
            if peak_gpu_mb is not None:
                metrics["System/Peak GPU Memory (MB)"] = peak_gpu_mb
        return metrics

    def log_metrics_to_console(self, prefix: str, metrics: Dict[str, float]):
        def format_float(value: float) -> str:
            if value < 0.0001:
                return str(value)  # scientific notation
            elif value > 1000:
                return f"{int(value):,d}"
            elif value > 100:
                return f"{value:.1f}"
            elif value > 10:
                return f"{value:.2f}"
            elif value > 1:
                return f"{value:.3f}"
            else:
                return f"{value:.4f}"

        log.info(
            f"{prefix}\n"
            + "\n".join(
                [
                    f"    {name}={format_float(value)}"
                    for name, value in metrics.items()
                    # there's too many optimizer metrics
                    # also skip non-float wandb.Metrics from inference evaluators
                    if (
                    isinstance(value, (int, float)) and (
                    name == "optim/total_grad_norm"
                    or (not name.startswith("optim/") and not name.startswith("batch/"))
                ))
                ]
            )
        )

    def should_log_optim_metrics_this_step(self) -> bool:
        if self.cfg.wandb is None:
            # We only log optimizer-specific metrics to W&B, since there are usually too many metrics
            # to log to the console.
            return False
        optim_log_interval = self.cfg.optimizer.metrics_log_interval
        if optim_log_interval is None:
            optim_log_interval = self.cfg.wandb.log_interval
        elif optim_log_interval <= 0:
            return False
        else:
            optim_log_interval = max(optim_log_interval, self.cfg.wandb.log_interval)
        return self.global_step % optim_log_interval == 0

    def should_log_this_step(self) -> bool:
        if self.global_step % self.cfg.console_log_interval == 0:
            return True
        elif self.cfg.wandb is not None and self.global_step % self.cfg.wandb.log_interval == 0:
            return True
        else:
            return False

    def check_if_cancelled(self) -> Tuple[bool, int]:
        should_cancel = self._cancelled
        cancel_reason = self._cancel_reason
        extra_steps = self.cfg.extra_steps_after_cancel
        if get_global_rank() == 0 and not should_cancel:
            if self.cfg.time_limit is not None and time.time() - self._start_time >= self.cfg.time_limit:
                # First check if we've reached the training time limit.
                should_cancel = True
                cancel_reason = "time limit reached"

        run_canceled = synchronize_flag(should_cancel, self.device)
        if run_canceled:
            if cancel_reason is None:
                if extra_steps > 0:
                    log.warning(f"Run canceled, stopping in {extra_steps} more steps...")
                else:
                    log.warning("Run canceled")
            else:
                if extra_steps > 0:
                    log.warning(f"Run canceled due to {cancel_reason}, stopping in {extra_steps} more steps...")
                else:
                    log.warning(f"Run canceled due to {cancel_reason}")
        return run_canceled, extra_steps

    def get_eta(self) -> str:
        if self._train_start_time is None:
            return "???"
        if self.cfg.stop_at:
            steps_left = self.cfg.stop_at - self.global_step
        else:
            steps_left = self.max_steps - self.global_step
        time_passed = (time.monotonic() - self._train_start_time)
        steps_per_second = time_passed / (self.global_step - self._start_step)
        seconds_left = steps_per_second * steps_left
        # Round off to minutes to make it the string easier to parse
        minutes_left = 1 + seconds_left // 60
        return format_timedelta(timedelta(minutes=minutes_left))

    def fit(self):
        self._start_time = time.time()
        self._gc_init_state = gc.isenabled()  # cache if garbage collection is enabled, reset on close.

        # Disable automatic garbage collection, FSDP doesn't work well with it.
        if self.cfg.gen1_gc_interval is not None:
            gc.disable()

        # Set model to 'train' mode.
        self.fsdp_model.train()

        # Initialize monitors.
        speed_monitor = SpeedMonitor(self.cfg.speed_monitor)
        lr_monitor = LRMonitor(self.optim)
        batch_monitor = BatchStatsMonitor()

        # Log system metrics at the start of training.
        sys_metrics = self.system_metrics()
        if sys_metrics:
            self.log_metrics_to_console("Pre-train system metrics", sys_metrics)
            if wandb.run is not None:
                wandb.log(sys_metrics, step=0)

        # Train.
        first_batch: bool = True
        cancel_initiated: bool = False
        stop_at: Optional[int] = self.cfg.stop_at
        save_checkpoints: bool = True
        self._start_step = self.global_step
        for batch in self.train_loader:
            # Bookkeeping.
            batch_size, seq_len = batch["input_ids"].shape
            global_batch_size = batch_size * get_world_size()  # assumes batch size equal across ranks
            self.global_step += 1
            self.global_train_examples_seen_this_epoch += global_batch_size
            self.global_train_tokens_seen += global_batch_size * seq_len

            speed_monitor.batch_start(
                self.global_train_tokens_seen,
                batch_size * seq_len,  # num tokens in batch for this device
                (batch["loss_masks"] > 0).sum(),  # approximate num loss tokens in batch for this device
                # We start monitoring speed after the first batch since the first
                # batch might be an outlier due to compiling and other initialization overhead.
                record=not first_batch,
                )

            if self.cfg.data.packing and self.cfg.data.packing.track_packing_state:
                # Update the data worker states for dataloader checkpointing
                for state in batch.pop("data_worker_state"):
                    if state.worker_global_id not in self._data_worker_states:
                        self._data_worker_states[state.worker_global_id] = state
                    else:
                        cur_version = self._data_worker_states[state.worker_global_id].version
                        if cur_version < state.version:
                            self._data_worker_states[state.worker_global_id] = state

            should_log_this_step = self.should_log_this_step()

            if self._train_start_time is None:
                # Start timing after the first step so we don't count warm-up
                self._train_start_time = time.monotonic()
            # Run train step on batch.
            metrics = self.train_step(batch, compute_metrics=should_log_this_step)

            # Plain (non-diffusion) trainers never append batch metrics
            batch_monitor.log_batch(batch, self._batch_metrics[-1] if self._batch_metrics else {})
            self._batch_metrics.clear()

            # Maybe collect other metrics.
            if should_log_this_step:
                metrics.update(speed_monitor.check())
                metrics.update(self.system_metrics())
                metrics.update(batch_monitor.check(self.device))
                metrics.update(lr_monitor.check())

            # Log metrics to console.
            if self.global_step % self.cfg.console_log_interval == 0:
                header = f"[step={self.global_step}/{self.max_steps}, eta={self.get_eta()}]"
                if get_global_rank() == 0:
                    self.log_metrics_to_console(header, metrics)
                else:
                    log.info(header)

            # Log metrics to W&B.
            if (
                wandb.run is not None
                and self.cfg.wandb is not None
                and self.global_step % self.cfg.wandb.log_interval == 0
            ):
                wandb.log(metrics, step=self.global_step)

            # Check if/when run should be canceled.
            if not cancel_initiated and self.global_step % self.cfg.canceled_check_interval == 0:
                cancel_initiated, extra_steps = self.check_if_cancelled()
                if cancel_initiated:
                    stop_at = (
                        self.global_step + extra_steps
                        if stop_at is None
                        else min(self.global_step + extra_steps, stop_at)
                    )

            # Maybe save sharded checkpoint.
            done_training = stop_at is not None and self.global_step >= stop_at
            if save_checkpoints and (
                cancel_initiated
                or (
                    self.global_step % self.cfg.save_interval == 0
                    and self.cfg.save_num_checkpoints_to_keep != 0
                )
            ):
                log.info("Saving checkpoint...")
                checkpoint_path = self.save_checkpoint(
                    CheckpointType.sharded,
                    optim=(not done_training or self.cfg.save_final_optim)
                )
                log.info(f"Checkpoint saved to {checkpoint_path}")

                # Reset speed monitor so that we don't count the time taken to save checkpoints.
                speed_monitor.reset()

                # If the run was just canceled this will be the final checkpoint.
                if cancel_initiated:
                    save_checkpoints = False

            # End of batch.
            first_batch = False

            if stop_at is not None and self.global_step >= stop_at:
                break

            # Run generation 1 garbage collection.
            if self.cfg.gen1_gc_interval is not None and self.global_step % self.cfg.gen1_gc_interval == 0:
                gc.collect(1)

        # Save final checkpoint.
        if save_checkpoints:
            if (
                self.cfg.save_num_checkpoints_to_keep != 0
                and self.last_sharded_checkpoint_step != self.global_step
            ):
                log.info("Saving final checkpoint...")
                checkpoint_path = self.save_checkpoint(
                    CheckpointType.sharded, optim=self.cfg.save_final_optim)
                log.info(f"Checkpoint saved to {checkpoint_path}")

    def close(self, exit_code: int = 0) -> None:
        if wandb.run is not None:
            if exit_code != 0:
                log.info(f"Finishing wandb with exit code {exit_code}")
            wandb.finish(exit_code=exit_code, quiet=True)
        gc_cuda()
        if self._gc_init_state:
            gc.enable()
        else:
            gc.disable()

    def __enter__(self) -> Trainer:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        del exc_val, exc_tb
        self.close(0 if exc_type is None else 1)

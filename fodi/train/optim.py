import logging
from abc import ABCMeta, abstractmethod
from dataclasses import dataclass
from math import cos, pi
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.optim import Optimizer

from fodi.config import BaseConfig, StrEnum

__all__ = [
    "Scheduler",
    "CosWithWarmup",
]

log = logging.getLogger(__name__)


class OptimizerType(StrEnum):
    adamw = "adamw"


def _clean_param_name(name: str) -> str:
    return name.replace("_fsdp_wrapped_module.", "")


@dataclass
class OptimizerConfig(BaseConfig):
    name: OptimizerType = OptimizerType.adamw

    learning_rate: float = 1.0e-4
    weight_decay: float = 0.0
    betas: Tuple[float, float] = (0.9, 0.95)
    eps: float = 1.0e-5
    """
    Default optimizer settings, used if the settings below are None
    """

    connector_learning_rate: Optional[float] = 1.0e-4
    vit_learning_rate: Optional[float] = 1.0e-4
    llm_learning_rate: Optional[float] = 1.0e-4
    """
    Separate learning_rate values for the connector, vision backbone, and llm transformer.
    """

    connector_weight_decay: Optional[float] = 0.0
    vit_weight_decay: Optional[float] = 0.0
    llm_weight_decay: Optional[float] = 0.0
    """
    Separate weight decay values for the connector, vision backbone, and llm transformer.
    """

    connector_betas: Tuple[float, float] = (0.9, 0.95)
    vit_betas: Tuple[float, float] = (0.9, 0.95)
    llm_betas: Tuple[float, float] = (0.9, 0.95)
    """
    Separate betas values for the connector, vision backbone, and llm transformer.
    """

    connector_eps: Optional[float] = 1.0e-6
    vit_eps: Optional[float] = 1.0e-6
    llm_eps: Optional[float] = 1.0e-6
    """
    Separate weight decay values for the connector, vision backbone, and llm transformer.
    """

    metrics_log_interval: Optional[int] = -1
    """
    The interval with which to collect and log detailed parameter-specific metrics.
    This only applies when logging to W&B, since these metrics won't be logged to the console.
    If not set, defaults to the wandb `log_interval`
    """

    def __post_init__(self):
        self.betas = tuple(self.betas)  # type: ignore[assignment]
        self.connector_betas = tuple(self.connector_betas)  # type: ignore[assignment]
        self.vit_betas = tuple(self.vit_betas)  # type: ignore[assignment]
        self.llm_betas = tuple(self.llm_betas)  # type: ignore[assignment]

    def get_param_groups(self, model: nn.Module) -> List[Dict[str, Any]]:
        """
        Separate parameters into connector/vit/llm weight decay and non weight decay groups.
        """
        group_configs = [
            {
                "group_name": "llm",
                "params": [p for p in model.get_llm_parameters() if p.requires_grad],
                "lr": self.llm_learning_rate,
                "weight_decay": self.llm_weight_decay,
                "betas": self.llm_betas,
                "eps": self.llm_eps,
            },
            {
                "group_name": "connector",
                "params": [p for p in model.get_connector_parameters() if p.requires_grad],
                "lr": self.connector_learning_rate,
                "weight_decay": self.connector_weight_decay,
                "betas": self.connector_betas,
                "eps": self.connector_eps,
            },
            {
                "group_name": "vit",
                "params": [p for p in model.get_vit_parameters() if p.requires_grad],
                "lr": self.vit_learning_rate,
                "weight_decay": self.vit_weight_decay,
                "betas": self.vit_betas,
                "eps": self.vit_eps,
            },
        ]

        # Sanity check to make sure the `get_parameters` functions are doing the right thing
        param_names = {p: np for np, p in model.named_parameters() if p.requires_grad}
        params_found = set()
        for group_cfg in group_configs:
            if any(x in params_found for x in group_cfg["params"]):
                raise RuntimeError("A parameter appeared in multiple groups!")
            params_found.update(group_cfg["params"])
        for model_param, name in param_names.items():
            if model_param not in params_found:
                raise RuntimeError(f"model param {name} was not in any group")

        # Note its important to avoid creating empty optimizer groups since that will
        # trip up torch's distributed checkpointer
        param_groups = []
        for param_group in group_configs:
            params = param_group["params"]
            params.sort(key=lambda x: _clean_param_name(param_names[x]))
            if param_group["weight_decay"] != 0:
                raise NotImplementedError(
                    f"Weight decay ({param_group['group_name']}) is not part of this release")
            if len(params) > 0:
                param_groups.append(param_group)
        return param_groups

    def build_optimizer(self, model: nn.Module) -> Optimizer:
        param_groups = self.get_param_groups(model)

        log.info(f"Constructing optimizer with {len(param_groups)} param groups")
        if self.name == OptimizerType.adamw:
            return torch.optim.AdamW(
                param_groups,
                lr=self.learning_rate,
                betas=self.betas,
                weight_decay=self.weight_decay,
                eps=self.eps,
            )
        else:
            raise NotImplementedError


class SchedulerType(StrEnum):
    multimodal = "multimodal"


class SchedulerUnits(StrEnum):
    steps = "steps"


@dataclass
class Scheduler(metaclass=ABCMeta):
    # NOTE: these fields are not given default values because otherwise dataclasses complains
    # about how the scheduler subclasses are defined.
    grad_clip_warmup_steps: Optional[int]
    grad_clip_warmup_factor: Optional[float]
    warmup_min_lr: Optional[float]

    @abstractmethod
    def get_lr(self, initial_lr: float, step: int, max_steps: int, group_name: str = None) -> float:
        raise NotImplementedError

    def _get_max_grad_norm_coeff(
            self, initial_value: Optional[float], step: int, max_steps: int
    ) -> Optional[float]:
        del max_steps  # might need this in the future, but for now I just wanted to match the API of `get_lr()`.
        if initial_value is None:
            return None
        elif (
                self.grad_clip_warmup_steps is None
                or self.grad_clip_warmup_factor is None
                or step > self.grad_clip_warmup_steps
        ):
            return initial_value
        else:
            return self.grad_clip_warmup_factor * initial_value

    def get_max_grad_norm(
            self, initial_max_grad_norm: Optional[float], step: int, max_steps: int
    ) -> Optional[float]:
        return self._get_max_grad_norm_coeff(initial_max_grad_norm, step, max_steps)

    def _linear_warmup(self, initial_lr: float, step: int, warmup_steps: int = 2000) -> float:
        warmup_min_lr = self.warmup_min_lr if self.warmup_min_lr is not None else initial_lr * 0.10
        assert 0 <= warmup_min_lr < initial_lr
        return warmup_min_lr + (initial_lr - warmup_min_lr) * min(step, warmup_steps) / warmup_steps


@dataclass
class CosWithWarmup(Scheduler):
    warmup_steps: int
    alpha_f: float = 0.1
    t_max: Optional[int] = None

    def get_lr(self, initial_lr: float, step: int, max_steps: int) -> float:
        max_steps = max_steps if self.t_max is None else self.t_max
        eta_min = initial_lr * self.alpha_f
        if step < self.warmup_steps:
            return self._linear_warmup(initial_lr, step, self.warmup_steps)
        elif step >= max_steps:
            return eta_min
        else:
            step = step - self.warmup_steps
            max_steps = max_steps - self.warmup_steps
            return eta_min + (initial_lr - eta_min) * (1 + cos(pi * step / max_steps)) / 2


@dataclass
class MultimodalScheduler(Scheduler):
    connector_scheduler: Scheduler
    vit_scheduler: Scheduler
    llm_scheduler: Scheduler

    def get_lr(self, initial_lr: float, step: int, max_steps: int, group_name: str) -> float:
        if group_name.startswith("connector"):
            return self.connector_scheduler.get_lr(initial_lr, step, max_steps)
        elif group_name.startswith("vit"):
            return self.vit_scheduler.get_lr(initial_lr, step, max_steps)
        elif group_name.startswith("llm"):
            return self.llm_scheduler.get_lr(initial_lr, step, max_steps)
        else:
            raise ValueError(f"Unknown group name: {group_name}")


@dataclass
class SchedulerConfig(BaseConfig):
    name: SchedulerType = SchedulerType.multimodal
    units: SchedulerUnits = SchedulerUnits.steps
    t_max: Optional[Union[int, float]] = None
    alpha_f: float = 0.1

    connector_t_warmup: Union[int, float] = 200
    vit_t_warmup: Union[int, float] = 200
    llm_t_warmup: Union[int, float] = 200
    """
    Per-parameter group warmups
    """

    grad_clip_warmup_steps: Optional[Union[int, float]] = None
    """
    The warmup period for which the max grad norm (or norm ratio) will be set to its
    warmup value of `max_grad_norm * grad_clip_warmup_factor`.
    """

    grad_clip_warmup_factor: Optional[float] = None
    """
    The ratio of the max allowed gradient norm (or norm ratio) for clipping during the warmup period
    vs after the warmup period.
    """

    warmup_min_lr: Optional[float] = None
    """
    The starting LR during the warmup period. If not set this defaults to 10% of
    the target LR.
    """

    def build(self) -> MultimodalScheduler:
        connector_sched = CosWithWarmup(
            grad_clip_warmup_steps=None
            if self.grad_clip_warmup_steps is None
            else int(self.grad_clip_warmup_steps),
            grad_clip_warmup_factor=self.grad_clip_warmup_factor,
            warmup_steps=int(self.connector_t_warmup),
            alpha_f=self.alpha_f,
            t_max=None if self.t_max is None else int(self.t_max),
            warmup_min_lr=self.warmup_min_lr,
        )
        vit_sched = CosWithWarmup(
            grad_clip_warmup_steps=None
            if self.grad_clip_warmup_steps is None
            else int(self.grad_clip_warmup_steps),
            grad_clip_warmup_factor=self.grad_clip_warmup_factor,
            warmup_steps=int(self.vit_t_warmup),
            alpha_f=self.alpha_f,
            t_max=None if self.t_max is None else int(self.t_max),
            warmup_min_lr=self.warmup_min_lr,
        )
        llm_sched = CosWithWarmup(
            grad_clip_warmup_steps=None
            if self.grad_clip_warmup_steps is None
            else int(self.grad_clip_warmup_steps),
            grad_clip_warmup_factor=self.grad_clip_warmup_factor,
            warmup_steps=int(self.llm_t_warmup),
            alpha_f=self.alpha_f,
            t_max=None if self.t_max is None else int(self.t_max),
            warmup_min_lr=self.warmup_min_lr,
        )

        return MultimodalScheduler(
            grad_clip_warmup_steps=None if self.grad_clip_warmup_steps is None else int(self.grad_clip_warmup_steps),
            grad_clip_warmup_factor=self.grad_clip_warmup_factor,
            warmup_min_lr=self.warmup_min_lr,
            connector_scheduler=connector_sched,
            vit_scheduler=vit_sched,
            llm_scheduler=llm_sched,
        )

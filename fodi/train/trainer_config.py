from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import (
    Dict,
    List,
    Optional,
    TypeVar,
    Union, cast
)

import omegaconf
from omegaconf import OmegaConf as om
import torch
from omegaconf.errors import OmegaConfBaseException
from torch.distributed.fsdp import MixedPrecisionPolicy

from fodi.config import BaseConfig, StrEnum
from fodi.data.data_loader import DataLoaderConfig
from fodi.exceptions import OLMoConfigurationError
from fodi.io import PathOrStr, read_file
from fodi.models.model_config import BaseModelConfig, get_model_types
from fodi.train.checkpointer import CheckpointerConfig
from fodi.train.optim import OptimizerConfig, SchedulerConfig


C = TypeVar("C", bound="BaseConfig")


log = logging.getLogger("trainer")


@dataclass
class WandbConfig(BaseConfig):
    """Configures wandb logging"""
    project: Optional[str] = None
    entity: Optional[str] = None
    group: Optional[str] = None
    name: Optional[str] = None
    tags: Optional[List[str]] = field(default_factory=lambda: ["watching"])
    rank_zero_only: bool = True
    log_interval: int = 1
    allow_resume: bool = False
    finish_on_sigterm: bool = False


@dataclass
class SpeedMonitorConfig(BaseConfig):
    """Configures throughput monitoring"""
    window_size: int = 100


@dataclass
class CompilerConfig(BaseConfig):
    mode: Optional[str] = "default"
    """
    The mode to compile the model in. At the moment this can be "default",
    "reduce-overhead" (useful for smaller models/batches), or "max-autotune"
    (the fastest for larger models, but takes a long time to compile).
    """

    fullgraph: bool = False
    """
    Whether it is OK to break model into several subgraphs when compiling.
    Note that this is not compatible with FSDP.
    """

    dynamic: bool = False

    backend: str = "inductor"
    """
    The backend to use.
    """

    def compile_args(self):
        return self.asdict()


class FSDPPrecision(StrEnum):
    pure = "pure"
    """
    Equivalent to :class:`torch.distributed.fsdp.MixedPrecision` with ``param_dtype``, ``reduce_dtype``,
    and ``buffer_dtype`` all set to the autocast precision data type.
    """

    mixed = "mixed"
    """
    Equivalent to :class:`torch.distributed.fsdp.MixedPrecision` with ``param_dtype``, and ``buffer_dtype``
    set to the autocast precision data type, while ``reduce_dtype`` is set to fp32.
    """

    float = "float"


class CheckpointType(StrEnum):
    sharded = "sharded"


@dataclass
class FSDPConfig(BaseConfig):
    """Configures FSDP"""
    fsdp2: bool = True

    precision: FSDPPrecision = FSDPPrecision.pure

    def get_fsd2_args(self, autocast_precision) -> Dict:
        if self.precision == FSDPPrecision.pure:
            mp = MixedPrecisionPolicy(
                param_dtype=autocast_precision,
                reduce_dtype=autocast_precision,
            )
        elif self.precision == FSDPPrecision.mixed:
            mp = MixedPrecisionPolicy(
                param_dtype=autocast_precision,
                reduce_dtype=torch.float32,
            )
        elif self.precision == FSDPPrecision.float:
            mp = MixedPrecisionPolicy(
                param_dtype=torch.float32,
                reduce_dtype=torch.float32,
            )
        else:
            raise NotImplementedError(f"{self.precision}")
        return dict(mp_policy=mp)


class BatchDivisor(StrEnum):
    global_batch = "global_batch"


@dataclass
class RuntimeData(BaseConfig):
    """Runtime environment data, usually collected automatically"""
    args: str
    hostname: str
    date: str
    world_size: int
    resuming_from: Optional[str]
    wandb_id: Optional[str]
    wandb_url: Optional[str]
    slurm_job_id: Optional[str] = None
    """`SLURM_JOB_ID` of the job that started the run (`slurm_job_info` in `run_trainer.py`);
    None outside SLURM. Also stamped into the W&B run config."""


@dataclass
class TrainConfig(BaseConfig):
    """
    Configuration for a training run
    """

    run_name: Optional[str] = None
    """
    Run name, used when logging 
    """

    model: BaseModelConfig = omegaconf.MISSING
    """
    Model to train
    """

    seed: int = 6198
    """
    Used to seed all initial RNG states.
    """

    epoch: Optional[int] = None
    """
    Increment this when starting a new epoch.
    """

    dry_run: bool = False
    """
    If ``True``, don't actually train.
    """

    ft_llm: bool = True
    """
    Tune the LLM parameters
    """

    ft_vit: bool = True
    """
    Tune the image encoder parameters
    """

    ft_connector: bool = True
    """
    Tune the V/L connector parameters
    """

    ft_embedding: str = "lm_head"
    """
    What parts of the embeddings to fine-tune
    """

    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    """
    Optimizer configuration.
    """

    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    """
    Learning rate scheduler configuration.
    """

    data: DataLoaderConfig = field(default_factory=DataLoaderConfig)
    """
    Training data configuration.
    """

    restore_dataloader: bool = True
    """
    When resuming, restore the data loader to where it left off.
    If you restarting in order to train on a different dataset, set this to ``False``.
    """

    save_folder: str = "./"
    """
    The directory to save checkpoints to.
    """

    checkpointer_config: CheckpointerConfig = field(default_factory=CheckpointerConfig)
    """Checkpointing configuration."""

    canceled_check_interval: int = 50
    """
    How often (in batches) to check if the run has been canceled or reached its time limit.
    """

    save_interval: int = 1000
    """
    How often (in terms of steps) to save sharded training state checkpoints.
    """

    save_final_optim: bool = True
    """
    Save the final optimizer state
    """

    save_num_checkpoints_to_keep: int = -1
    """
    How many sharded checkpoints to keep, -1 for none
    """

    save_overwrite: bool = False
    """
    If ``True``, overwrite existing files
    """

    initial_model_checkpoint: Optional[str] = None
    """
    Path to a checkpoint to use to initialize the model from
    """

    allow_resume: bool = False
    """
    Try to resume training if a checkpoint already exists in the checkpoint directory
    """

    max_duration: Union[int, str] = 10000
    """
    How long to train for.

    The unit is steps.
    """

    global_train_batch_size: int = 512
    """
    The effective global batch size.
    """

    device_train_microbatch_size: int = 16
    """
    The number of instances passed to the model in a single forward-backward pass. You should set
    this as large as you can based on available GPU memory.
    """

    max_grad_norm: Optional[float] = None
    """
    Clip gradient norms to this value if set.
    """

    batch_divisor: Optional[BatchDivisor] = BatchDivisor.global_batch
    """
    How loss is normalized in distributed settings
    """

    precision: Optional[str] = None
    """
    Precision to train with (e.g. "amp_bf16", "amp_fp16", or "fp32").
    """

    wandb: Optional[WandbConfig] = None
    """
    Weights & Biases configuration.
    """

    speed_monitor: SpeedMonitorConfig = field(default_factory=SpeedMonitorConfig)
    """
    Speed monitor configuration.
    """

    console_log_interval: int = 1
    """
    How often to log to the console.
    """

    gen1_gc_interval: Optional[int] = 1
    """
    How often (in steps) to run generation 1 garbage collection.
    Set to ``None`` to use automatic garbage collection (i.e. we don't mess with it).
    """

    compile: Optional[CompilerConfig] = None
    """
    Settings for compiling the model with ``torch.compile()``.
    """

    activation_checkpointing: bool = True
    """
    Enable activation checkpointing
    """

    fsdp: FSDPConfig = field(default_factory=FSDPConfig)
    """
    Fully sharded data parallel settings.
    """

    softmax_auxiliary_loss: bool = False
    """
    If ``True``, we add the auxiliary loss function from PaLM that encourages the softmax
    normalizing term to be close to 0 (z-loss).
    """

    softmax_auxiliary_loss_scale: float = 1e-4
    """
    The scale of the auxiliary loss function (z-loss).
    """

    response_logits_only: bool = True
    """
    Only computes logits for tokens that have a non-zero weight
    """

    time_limit: Optional[float] = None
    """
    The maximum amount of time to train for before saving a checkpoint and ending early.
    """

    extra_steps_after_cancel: int = 0
    """
    Under certain conditions when a run is canceled we train for a few extra steps after saving
    the final checkpoint so that when the run is restarted from the latest checkpoint we have some
    overlap in metrics.
    """

    stop_at: Optional[int] = None
    """
    Stop at a specific step.
    """

    runtime_data: Optional[RuntimeData] = None
    """
    Data about the current run, filled in automatically 
    """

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

    @classmethod
    def load(
        cls,
        path: PathOrStr,
        overrides: Optional[List[str]] = None,
        key: Optional[str] = None,
        validate_paths: bool = True,
    ) -> C:
        """Load from a YAML file."""
        schema = om.structured(cls)
        try:
            raw = om.create(read_file(path))
            if key is not None:
                raw = raw[key]  # type: ignore

            # Make sure the schema has the correct model class
            model_name = raw.model.get("model_name")
            model_types = get_model_types()
            if model_name not in model_types:
                raise NotImplementedError(f"Model type {model_name} is not part of this release")
            model_cls = model_types[model_name]
            schema.model = om.structured(model_cls)

            raw.model = model_cls.update_legacy_settings(raw.model)

            conf = om.merge(schema, raw)
            if overrides:
                conf = om.merge(conf, om.from_dotlist(overrides))
            return cast(TrainConfig, om.to_object(conf))
        except OmegaConfBaseException as e:
            raise OLMoConfigurationError(e)

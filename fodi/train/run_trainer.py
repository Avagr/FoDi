"""Run this script with 'torchrun'."""

import logging
import os
import signal
import socket
import sys
import time
from datetime import datetime
from os.path import join
from pathlib import Path
from typing import Dict, Optional

import torch
import wandb
from omegaconf import OmegaConf

from fodi.config import DiffusionConfig
from fodi.data.data_loader import get_dataset_noise_types
from fodi.exceptions import OLMoConfigurationError
from fodi.io import file_exists, write_file
from fodi.train.checkpointer import Checkpointer, load_model_state_unsharded, is_unsharded_checkoint
from fodi.torch_util import (
    barrier,
    get_global_rank,
    get_local_rank,
    get_world_size,
    peak_gpu_memory,
    seed_all,
)
from fodi.diffusion.utils import DiffusionTrainer
from fodi.train.trainer import Trainer
from fodi.train.trainer_config import TrainConfig, RuntimeData, WandbConfig
from fodi.util import log_extra_field

log = logging.getLogger("train")


def slurm_job_info() -> Dict[str, str]:
    """Identifiers of the SLURM job this process runs under; empty outside SLURM.

    `slurm_job_id` is what sbatch substitutes for `%j` in `--output`/`--error` patterns and
    what `sacct`/`scontrol`/`scancel` take, so it links a run back to its job and log files.
    For a job-array task it is the task's own job id; the array's master id and task index
    are recorded alongside it. Recorded in the W&B run config and in `RuntimeData`.
    """
    info = {}
    for key, var in [
        ("slurm_job_id", "SLURM_JOB_ID"),
        ("slurm_array_job_id", "SLURM_ARRAY_JOB_ID"),
        ("slurm_array_task_id", "SLURM_ARRAY_TASK_ID"),
    ]:
        value = os.environ.get(var)
        if value:
            info[key] = value
    return info


def init_wandb_run(
    wandb_cfg: WandbConfig,
    *,
    wandb_dir: str,
    config: dict,
    resume_run_id: Optional[str] = None,
) -> None:
    """Start (or resume) the W&B run for this process.

    With `resume_run_id`, the run is continued under that id with `resume="allow"`. The run
    then restarts at the step after the last one W&B has for it, and `wandb.log(..., step=s)`
    calls with a lower `s` are dropped: metrics between the checkpoint step and the end of
    the previous attempt keep their old values until the resumed run passes them.
    """
    def start(**resume_args) -> None:
        wandb.init(
            dir=wandb_dir,
            project=wandb_cfg.project,
            entity=wandb_cfg.entity,
            group=wandb_cfg.group,
            name=wandb_cfg.name,
            tags=wandb_cfg.tags,
            config=config,
            settings=wandb.Settings(init_timeout=180),
            **resume_args,
        )

    if resume_run_id is None:
        start()
        return
    start(id=resume_run_id, resume="allow")


def run_trainer(cfg: TrainConfig, diffusion_cfg: DiffusionConfig = None) -> None:
    if cfg.run_name is not None:
        log_extra_field("run_name", cfg.run_name)

    if diffusion_cfg is not None:
        # Record the effective per-dataset noising strategies on the diffusion config
        # before anything saves or compares configs, so every saved copy (save-folder
        # and per-checkpoint config.yaml, wandb) captures them — including the model
        # section that eval and conversion tools load on its own
        dataset_noise_types = get_dataset_noise_types(cfg.data, diffusion_cfg.noise_type)
        diffusion_cfg.dataset_noise_types = dataset_noise_types
        model_diffusion_cfg = getattr(
            getattr(cfg.model, "mm_preprocessor", None), "diffusion_config", None)
        if model_diffusion_cfg is not None and model_diffusion_cfg is not diffusion_cfg:
            model_diffusion_cfg.dataset_noise_types = dataset_noise_types

    # Additional environment setup
    torch.cuda.set_device(f"cuda:{get_local_rank()}")
    device = torch.device("cuda")
    seed_all(cfg.seed)
    barrier()

    # Display the configuration.
    if get_global_rank() == 0:
        log.info("Configuration:")
        log.info(cfg)

    # Figure out what checkpoint we are starting from, if any
    start_from = None
    reset_opt, reset_train = False, False
    is_resuming = False
    if cfg.allow_resume:
        # Check if there is a checkpoint for us to resume from in our save folder
        try:
            lastest_checkpoint = Checkpointer.latest_checkpoint(cfg.save_folder)
        except FileNotFoundError:
            lastest_checkpoint = None
        if lastest_checkpoint:
            log.info(f"Resuming from {lastest_checkpoint}")
            saved_config: TrainConfig = TrainConfig.load(join(cfg.save_folder, "config.yaml"))
            if get_global_rank() == 0:
                if saved_config.model != cfg.model:
                    log.warning("Model config does not match the one resuming from")
                if saved_config.optimizer != cfg.optimizer:
                    log.warning("Optimizer config does not match the one resuming from")
                if saved_config.data != cfg.data:
                    log.warning("Data config does not match the one resuming from")
            start_from = str(lastest_checkpoint)
            reset_opt, reset_train = False, False
            is_resuming = True
        else:
            log.info("Not resuming since no latest checkpoint found")

    if start_from is None and cfg.initial_model_checkpoint is not None:
        start_from = cfg.initial_model_checkpoint
        reset_train, reset_opt = True, True
    start_from_unsharded = start_from and is_unsharded_checkoint(start_from)
    if start_from_unsharded:
        assert reset_opt and reset_train, "Unshared checkpoints do not support optim/train state loading"

    # Fail fast if we would be overwriting another save directory
    if not cfg.dry_run and not is_resuming and not cfg.save_overwrite:
        save_path = join(cfg.save_folder, "config.yaml")
        if file_exists(save_path):
            raise OLMoConfigurationError(f"{save_path} already exists, use --save_overwrite to overwrite")

    barrier()

    # Init the model
    model_cfg = cfg.model
    with torch.device("meta"):
        olmo_model = model_cfg.build_model(diffusion_config=diffusion_cfg)

    # Freeze parameters depending on what we are tuning
    if not cfg.ft_connector:
        log.info("Freezing connector")
        for param in olmo_model.get_connector_parameters():
            param.requires_grad = False
    if not cfg.ft_vit:
        log.info("Freezing vision backbone")
        for param in olmo_model.get_vit_parameters():
            param.requires_grad = False
    if not cfg.ft_llm:
        log.info("Freezing LLM")
        for param in olmo_model.get_llm_parameters():
            param.requires_grad = False
    elif cfg.ft_embedding != "all":
        if cfg.ft_embedding != "lm_head":
            raise NotImplementedError(f"ft_embedding={cfg.ft_embedding} is not part of this release")
        log.info("Freezing LLM: wte")
        olmo_model.transformer.wte.embedding.requires_grad = False

    # Do some other model setup
    if cfg.activation_checkpointing:
        olmo_model.apply_activation_checkpointing()
    # Stops the compiler get confused due to cache modifications
    olmo_model.warmup_cache(device)

    if cfg.compile:
        # Every checkpoint-wrapped module (LLM blocks, ViT blocks, connector) shares one Dynamo
        # cache; past this many input variants a new batch shape or dtype runs the module
        # eagerly (docs/flex_attention.md §4), which with flex attention materializes the full
        # scores matrix
        torch._dynamo.config.recompile_limit = 128
        olmo_model.apply_compile(**cfg.compile.compile_args())

    # Shard the model, and initialize if we are not loading a checkpoint
    if not cfg.fsdp.fsdp2:
        raise NotImplementedError("FSDP1 (fsdp.fsdp2=false) is not part of this release")
    log.info("Wrapping model with FSDP2...")
    olmo_model.apply_fsdp2(**cfg.fsdp.get_fsd2_args(cfg.autocast_precision))
    olmo_model.to_empty(device=device)
    if start_from is None:
        olmo_model.reset_parameters()
    fsdp_model = olmo_model

    torch.cuda.empty_cache()

    log.info(f"Total number of parameters: {olmo_model.num_params():,d}")
    log.info(f"Number of non-embedding parameters: {olmo_model.num_params(include_embedding=False):,d}")
    log.info(f"Peak GPU Memory (MB) after FSDP: {int(peak_gpu_memory() or 0)}")
    log.info("Model:")
    log.info(fsdp_model)

    # Construct optimizer/scheduler/checkpointer
    optim = cfg.optimizer.build_optimizer(fsdp_model)
    scheduler = cfg.scheduler.build()
    checkpointer = cfg.checkpointer_config.build(cfg.save_overwrite)

    # Construct data loader
    train_loader = cfg.data.build_train_dataloader(
        model_config=cfg.model, 
        global_batch_size=cfg.global_train_batch_size, 
    )

    # Maybe start W&B run.
    if cfg.wandb is not None and (get_global_rank() == 0 or not cfg.wandb.rank_zero_only):
        wandb_dir = Path(cfg.save_folder) / "wandb"
        wandb_dir.mkdir(parents=True, exist_ok=True)
        wandb_cfg = cfg.asdict(exclude=["wandb"])
        wandb_cfg.update(slurm_job_info())

        if is_resuming:
            wandb_cfg["resuming_from"] = start_from
        resume_run_id = None
        if is_resuming and cfg.wandb.allow_resume:
            if saved_config.runtime_data is not None:
                resume_run_id = saved_config.runtime_data.wandb_id
            if resume_run_id is None:
                log.warning("Resuming, but the saved config does not have a wandb id, "
                            "starting a new wandb run instead of resuming one")
        init_wandb_run(
            cfg.wandb,
            wandb_dir=str(wandb_dir),
            config=wandb_cfg,
            resume_run_id=resume_run_id,
        )

        if cfg.wandb.finish_on_sigterm:
            # Try to make sure wandb will always finish cleanly if we get preempted
            # This is a bit of hack, but its useful since we can't use wandb.resume if wandb
            # did not finish cleanly

            def _signal_handler(signum, frame):
                # The dataloader workers might die and send us SIGCHLD which can interrupt this
                # method, so we ignore SIGCHLD here to avoid this
                # We are exiting anyway so its probably fine?
                signal.signal(signal.SIGCHLD, signal.SIG_IGN)
                log.warning(f"Getting {signum}, finish wandb then exiting")
                if wandb.run:
                    try:
                        wandb.finish(1)
                    except Exception as e:
                        log.warning(f"Unable to finish wandb {e}")
                exit(1)
            signal.signal(signal.SIGTERM, _signal_handler)

    # Fill in some runtime data so it will be recorded when we save the config
    cfg.runtime_data = RuntimeData(
        hostname=socket.gethostname(),
        date=datetime.now().strftime("%m/%d/%Y, %H:%M"),
        world_size=get_world_size(),
        slurm_job_id=slurm_job_info().get("slurm_job_id"),
        wandb_url=wandb.run.get_url() if wandb.run else None,
        wandb_id=wandb.run.id if wandb.run else None,
        args=" ".join(sys.argv),
        resuming_from=start_from if is_resuming else None,
    )

    # Save the config in a top-level file, note if we are resuming
    # the current config will still be saved next to new checkpoints
    if not cfg.dry_run and not is_resuming:
        if get_global_rank() == 0:
            write_file(cfg.save_folder, "config.yaml",
                       OmegaConf.to_yaml(cfg, resolve=True), cfg.save_overwrite)
    barrier()

    if diffusion_cfg is None:
        trainer_cls, trainer_kwargs = Trainer, {}
    else:
        trainer_cls = DiffusionTrainer
        trainer_kwargs = {"diffusion_config": diffusion_cfg}
    with trainer_cls(
        cfg=cfg,
        epoch=cfg.epoch,
        model=olmo_model,
        fsdp_model=fsdp_model,
        checkpointer=checkpointer,
        optim=optim,
        scheduler=scheduler,
        train_loader=train_loader,
        device=device,
        **trainer_kwargs,
    ) as trainer:

        if start_from:
            # Load the starting checkpoint if there is one
            t0 = time.perf_counter()
            if start_from_unsharded:
                log.info(f"Loading unshared model from {start_from}")
                load_model_state_unsharded(start_from, fsdp_model)
            else:
                if reset_train and reset_opt:
                    log.info(f"Loading model from {start_from}")
                elif not reset_opt and not reset_train:
                    log.info(f"Resuming from checkpoint {start_from}")
                else:
                    log.info(f"Restoring checkpoint {start_from}, but resetting "
                             f"{'Trainer' if reset_train else 'Optimizer'}")
                trainer.restore_checkpoint(
                    start_from,
                    load_optimizer_state=not reset_opt,
                    load_trainer_state=not reset_train,
                )
            log.info(f"Checkpoint successfully loaded in {time.perf_counter()-t0:0.1f} seconds")
            barrier()

        for name, param in fsdp_model.named_parameters():
            if not torch.all(torch.isfinite(param)):
                raise ValueError(name)

        # Ready to start training
        if not cfg.dry_run:
            log.info("Starting training...")
            trainer.fit()
            log.info("Training complete")
        else:
            log.info("Dry run complete")

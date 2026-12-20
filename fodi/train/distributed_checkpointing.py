"""
From https://github.com/allenai/OLMo-core/blob/main/src/olmo_core/distributed/checkpoint/__init__.py

A high-level distributed checkpointing module for saving and loading local checkpoints.

Features
--------

- Save with one distributed topology, seamlessly load with a different one. For example,
  with FSDP/FSDP2 you can save/load checkpoints with different world sizes or sharding strategies.

Overview
--------

Use :func:`save_model_and_optim_state()` to write a checkpoint with your model and optimizer's state,
then use :func:`load_model_and_optim_state()` to load the checkpoint in-place.

API Reference
-------------
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dist_cp
import torch.distributed.checkpoint.state_dict as dist_cp_sd
import torch.nn as nn
from torch.distributed.checkpoint.default_planner import DefaultSavePlanner

from fodi.io import PathOrStr, normalize_path, clear_directory, dir_is_empty
from fodi.torch_util import barrier, get_fs_local_rank, gc_cuda
from fodi.train.remote_filesystem import RemoteFileSystemWriter, RemoteFileSystemReader
from fodi.util import wait_for

log = logging.getLogger(__name__)


@torch.no_grad()
def save_model_and_optim_state(
    dir: PathOrStr,
    model: nn.Module,
    optim: Optional[torch.optim.Optimizer] = None,
    *,
    process_group: Optional[dist.ProcessGroup] = None,
    save_overwrite: bool = False,
    thread_count: Optional[int] = None,
) -> None:
    """
    Save model and optimizer state dictionaries. The model state can be a sharded model, in which
    case this method will correctly handle the optimizer state to ensure it can be loaded again with
    a different distributed topology through :func:`load_model_and_optim_state()`.

    .. seealso::
        - :func:`load_model_and_optim_state()`

    .. tip::
        With :class:`~torch.distributed.fsdp.FullyShardedDataParallel` models it's not necessary
        to set the state dict type before calling this (or :func:`load_model_and_optim_state()`) via
        :meth:`~torch.distributed.fsdp.FullyShardedDataParallel.state_dict_type()` or other methods.
        This function handles that internally.

    :param dir: Path to save to.
    :param model: The model to save state from.
    :param optim: The optimizer to save state from.
    :param process_group: The process group to use for distributed collectives.
    :param save_overwrite: Overwrite existing files.
    :param thread_count: Set this to override the number of threads used while writing data.

    :raises FileExistsError: If the checkpoint dir exists and is non-empty unless ``save_overwrite=True``.
    """
    dir = _prepare_env_for_save(dir, process_group=process_group, save_overwrite=save_overwrite)
    state_dict = _prepare_state_dict(model, optim=optim, process_group=process_group)
    planner = DefaultSavePlanner(dedup_save_to_lowest_rank=True)
    dist_cp.state_dict_saver.save(
        state_dict,
        storage_writer=RemoteFileSystemWriter(
            dir,
            thread_count=thread_count,
            process_group=process_group,
        ),
        process_group=process_group,
        planner=planner,
    )


@torch.no_grad()
def load_model_and_optim_state(
    dir: PathOrStr,
    model: nn.Module,
    optim: Optional[torch.optim.Optimizer] = None,
    *,
    process_group: Optional[dist.ProcessGroup] = None,
    thread_count: Optional[int] = None,
):
    """
    Load model and optimizer state in-place from a checkpoint saved via :func:`save_model_and_optim_state()`.
    This method is agnostic to the distributed topology in that it can load checkpoints saved with a different
    distributed topology (e.g. FSDP/FSDP2, DDP).

    .. seealso::
        - :func:`save_model_and_optim_state()`

    .. tip::
        With :class:`~torch.distributed.fsdp.FullyShardedDataParallel` models it's not necessary
        to set the state dict type before calling this (or :func:`save_model_and_optim_state()`) via
        :meth:`~torch.distributed.fsdp.FullyShardedDataParallel.state_dict_type()` or other methods.
        This function handles that internally.

    .. warning::
        Due to the way :mod:`torch.distributed.checkpoint` works, if you have keys in the checkpoint
        dict that are not present in the current state of the model or optimizer, those keys won't
        be loaded.

        For example, if you added a custom field to one of your optimizer's param groups
        before saving the checkpoint, but don't have that field in the param group of the optimizer
        you're loading into, it won't be added.

        This can cause unexpected behavior if you're not careful. In this case the best thing to do
        is to ensure all keys are in present param groups when you initialize the optimizer, before saving
        or loading a checkpoint.

    :param dir: Path to the checkpoint saved via :func:`save_model_and_optim_state()`.
    :param model: The model to load the state into.
    :param optim: The optimizer to load the state into.
    :param process_group: The process group to use for distributed collectives.
    :param thread_count: Set the number of threads used for certain operations.
    """
    dir = normalize_path(dir)
    state_dict = _prepare_state_dict(model, optim, process_group=process_group)
    reader = RemoteFileSystemReader(dir, thread_count=thread_count)
    metadata = reader.read_metadata()

    # A key the checkpoint lacks is left out of the request, so the strict load below names it
    model_key_list = list(state_dict['model'].keys())
    for model_key in model_key_list:
        if f"model.{model_key}" not in metadata.state_dict_metadata:
            state_dict['model'].pop(model_key)

    if optim is not None:
        # A checkpoint can legitimately lack optimizer state for some or all of the parameters
        # we want state for: final checkpoints are saved without any when `save_final_optim`
        # is off, and a checkpoint saved while training a different subset of parameters (e.g.
        # connector-only vs LLM-only tuning) only has state for the parameters that were being
        # trained at the time. torch DCP fails on the missing keys, so check up front and fall
        # back to keeping the optimizer's fresh state instead.
        missing_optim_keys = [
            f"{fqn}.{sub_key}"
            for fqn, param_state in state_dict["optim"].get("state", {}).items()
            for sub_key in param_state
            if f"optim.state.{fqn}.{sub_key}" not in metadata.state_dict_metadata
        ]
        if missing_optim_keys:
            if any(key.startswith("optim.") for key in metadata.state_dict_metadata):
                log.warning(
                    f"Checkpoint '{dir}' is missing optimizer state for {len(missing_optim_keys)} "
                    f"entries of currently-trainable parameters (e.g. '{missing_optim_keys[0]}'), "
                    f"likely because it was saved while training a different set of parameters. "
                    f"Not loading any optimizer state, the optimizer will start fresh.")
            else:
                log.warning(
                    f"Checkpoint '{dir}' does not contain optimizer state, likely because it was "
                    f"saved as a final checkpoint with save_final_optim=False. "
                    f"Not loading any optimizer state, the optimizer will start fresh.")
            del state_dict["optim"]
            optim = None

    dist_cp.load(
        state_dict,
        checkpoint_id=dir,
        storage_reader=reader,
        process_group=process_group,
    )

    dist_cp_sd.set_model_state_dict(
        model, state_dict["model"], options=dist_cp_sd.StateDictOptions(strict=True)
    )
    gc_cuda()

    if optim is not None:
        dist_cp_sd.set_optimizer_state_dict(
            model, optim, state_dict["optim"], options=dist_cp_sd.StateDictOptions(strict=True)
        )
        gc_cuda()


def _prepare_env_for_save(
    dir: PathOrStr,
    process_group: Optional[dist.ProcessGroup] = None,
    save_overwrite: bool = False,
) -> str:
    dir = normalize_path(dir)

    # Prepare checkpoint folder.
    if save_overwrite:
        if get_fs_local_rank() == 0:
            clear_directory(dir)
    elif not dir_is_empty(dir):
        raise FileExistsError(dir)

    barrier()

    if get_fs_local_rank() == 0:
        Path(dir).mkdir(exist_ok=True, parents=True)
    # Ensure the dir exists for all ranks before continuing. This might take a second if we're
    # saving to an NFS drive or something like that.
    wait_for(Path(dir).exists, description=f"Waiting on '{dir}' to be created...")
    barrier()

    return dir


def _prepare_state_dict(
    model: nn.Module,
    optim: Optional[torch.optim.Optimizer] = None,
    process_group: Optional[dist.ProcessGroup] = None,
) -> Dict[str, Any]:
    del process_group  # I feel like these torch functions should take a process group argument.
    sd_options = dist_cp_sd.StateDictOptions(full_state_dict=False, cpu_offload=False)
    state_dict: Dict[str, Any] = {
        "model": dist_cp_sd.get_model_state_dict(model, options=sd_options)
    }
    if optim is not None:
        state_dict["optim"] = dist_cp_sd.get_optimizer_state_dict(model, optim, options=sd_options)

    return state_dict

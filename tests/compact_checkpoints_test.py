"""scripts/compact_checkpoints.py on small real checkpoints written by `Checkpointer.save` on
CPU (by one process, and by two FSDP2 ranks over gloo): what it removes, that the result still
loads through the eval path, and its safety rails (resume guard, on-disk verification, recovery
from interrupted runs)"""
import importlib.util
import pickle
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint.state_dict as dist_cp_sd
from omegaconf import OmegaConf
from torch import nn
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard

from fodi.train.checkpointer import Checkpointer, load_model_state
from fodi.util import select_checkpoint

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "compact_checkpoints.py"


@pytest.fixture(scope="module")
def cc():
    spec = importlib.util.spec_from_file_location("compact_checkpoints", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(8, 16)
        self.norm = nn.LayerNorm(16)
        self.out = nn.Linear(16, 4, bias=False)
        self.register_buffer("counts", torch.arange(3))

    def forward(self, x):
        return self.out(self.norm(self.proj(x)))


def _trained(seed=0):
    torch.manual_seed(seed)
    model = TinyModel()
    optim = torch.optim.AdamW(model.parameters(), lr=1e-2)
    model(torch.randn(2, 8)).sum().backward()
    optim.step()
    return model, optim


def _save(run: Path, step: int, max_duration=4, seed=0):
    model, optim = _trained(seed)
    ckpt = run / f"step{step}"
    # Two writer threads: entries are spread over two `.distcp` files
    Checkpointer(save_thread_count=2).save(
        ckpt, model, optim, {"global_step": step},
        config=OmegaConf.create({"max_duration": max_duration}))
    return ckpt, model


def _metadata(ckpt: Path):
    with (ckpt / "model_and_optim" / ".metadata").open("rb") as f:
        return pickle.load(f)


def _snapshot(root: Path):
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}


def _assert_compacted(cc, ckpt: Path, model: TinyModel):
    md = _metadata(ckpt)
    assert md.state_dict_metadata.keys() == {f"model.{k}" for k in model.state_dict()}
    assert not any(index.fqn.startswith("optim.") for index in md.storage_data)
    assert not (ckpt / "train").exists()
    assert not (ckpt / cc.TMP_DIR).exists() and not (ckpt / cc.ORIG_DIR).exists()
    assert (ckpt / "config.yaml").exists()

    # The eval path: `load_model_state` on the sharded checkpoint
    fresh, _ = _trained(seed=1)
    load_model_state(str(ckpt), fresh)
    for key, value in model.state_dict().items():
        assert torch.equal(fresh.state_dict()[key], value), key


def test_compacts_and_loads_through_eval_path(cc, tmp_path):
    run = tmp_path / "results" / "run"
    ckpt, model = _save(run, 4)
    (ckpt / "eval_metrics.json").write_text("{}")  # left by `--save_to_checkpoint_dir`
    assert any(fqn.startswith("optim.") for fqn in _metadata(ckpt).state_dict_metadata)
    assert len(list((ckpt / "model_and_optim").glob("*.distcp"))) == 2
    before = cc._tree_size(ckpt / "model_and_optim")

    assert cc.main([str(tmp_path / "results")]) == 0

    _assert_compacted(cc, ckpt, model)
    assert (ckpt / "eval_metrics.json").read_text() == "{}"
    # Weights only: AdamW kept two more tensors per parameter
    assert cc._tree_size(ckpt / "model_and_optim") < before / 2
    assert select_checkpoint(str(run)) == str(ckpt)
    assert select_checkpoint(str(ckpt)) == str(ckpt)

    # Starting a run from it while asking for the optimizer state falls back to a fresh optimizer
    fresh, optim = _trained(seed=1)
    Checkpointer().load(str(ckpt), fresh, optim, load_optimizer_state=True, load_trainer_state=False)
    assert torch.equal(fresh.proj.weight, model.proj.weight)

    # Resuming it fails loudly instead of silently continuing without the trainer state
    with pytest.raises(FileNotFoundError, match="Missing trainer state"):
        Checkpointer().load(str(ckpt), fresh, optim, load_optimizer_state=True, load_trainer_state=True)


def test_dry_run_and_rerun_change_nothing(cc, tmp_path):
    ckpt, model = _save(tmp_path / "run", 4)
    snapshot = _snapshot(tmp_path)
    assert cc.main([str(tmp_path), "--dry_run"]) == 0
    assert _snapshot(tmp_path) == snapshot

    assert cc.main([str(tmp_path)]) == 0
    snapshot = _snapshot(tmp_path)
    assert cc.main([str(ckpt)]) == 0
    assert _snapshot(tmp_path) == snapshot
    _assert_compacted(cc, ckpt, model)


def test_latest_checkpoint_of_a_resumable_run_is_kept(cc, tmp_path):
    run = tmp_path / "run"
    older, older_model = _save(run, 2, max_duration=10)
    latest, latest_model = _save(run, 4, max_duration=10, seed=2)
    # An unfinished save of the trainer is neither compacted nor counted as the latest
    (run / "step6-tmp" / "model_and_optim").mkdir(parents=True)

    assert cc.find_checkpoints([tmp_path]) == [older, latest]
    assert cc.main([str(run)]) == 0
    _assert_compacted(cc, older, older_model)
    assert any(fqn.startswith("optim.") for fqn in _metadata(latest).state_dict_metadata)
    assert (latest / "train").exists()

    assert cc.main([str(run), "--include_latest"]) == 0
    _assert_compacted(cc, latest, latest_model)


@pytest.mark.parametrize("max_duration, blocked", [(4, False), (10, True), ("4", False), ("2e12T", True)])
def test_resume_blocker(cc, tmp_path, max_duration, blocked):
    run = tmp_path / "run"
    ckpt = run / "step4"
    (run / "step2").mkdir(parents=True)
    ckpt.mkdir()
    OmegaConf.save(OmegaConf.create({"max_duration": max_duration}), ckpt / "config.yaml")
    assert (cc.resume_blocker(ckpt) is not None) == blocked
    assert cc.resume_blocker(run / "step2") is None


def test_bfloat16(cc, tmp_path):
    ckpt, model = _save(tmp_path / "run", 4)
    assert cc.main([str(ckpt), "--dtype", "bfloat16"]) == 0

    md = _metadata(ckpt).state_dict_metadata
    assert md["model.proj.weight"].properties.dtype == torch.bfloat16
    assert md["model.counts"].properties.dtype == torch.int64
    assert not (ckpt / "train").exists()
    fresh, _ = _trained(seed=1)
    load_model_state(str(ckpt), fresh)
    assert fresh.proj.weight.dtype == torch.float32
    for key, value in model.state_dict().items():
        expected = value.to(torch.bfloat16).to(value.dtype) if value.is_floating_point() else value
        assert torch.equal(fresh.state_dict()[key], expected), key

    # Already bf16: nothing left to do
    snapshot = _snapshot(tmp_path)
    assert cc.main([str(ckpt), "--dtype", "bfloat16"]) == 0
    assert _snapshot(tmp_path) == snapshot


def test_failed_verification_keeps_the_original(cc, tmp_path, monkeypatch):
    ckpt, model = _save(tmp_path / "run", 4)
    snapshot = _snapshot(tmp_path)
    copy_exact = cc._copy_exact
    # What was written is not what ends up on disk
    monkeypatch.setattr(cc, "_copy_exact", lambda f_in, f_out, length: copy_exact(f_in, f_out, length) ^ 1)

    assert cc.main([str(ckpt)]) == 1
    assert _snapshot(tmp_path) == snapshot
    assert not (ckpt / cc.TMP_DIR).exists()


@pytest.mark.parametrize("stage", ["partial_write", "between_renames", "deleting_original"])
def test_recovers_interrupted_compaction(cc, tmp_path, stage):
    ckpt, model = _save(tmp_path / "run", 4)
    dcp, tmp, orig = ckpt / "model_and_optim", ckpt / cc.TMP_DIR, ckpt / cc.ORIG_DIR
    if stage == "partial_write":
        tmp.mkdir()
        (tmp / "__0_0.distcp").write_bytes(b"partial")
    else:
        cc.write_compact(cc.plan(ckpt, None), tmp, None, 2)
        dcp.rename(orig)
        if stage == "deleting_original":
            tmp.rename(dcp)

    snapshot = _snapshot(tmp_path)
    assert cc.main([str(tmp_path), "--dry_run"]) == 0
    assert _snapshot(tmp_path) == snapshot

    assert cc.main([str(tmp_path)]) == 0
    _assert_compacted(cc, ckpt, model)


def _fsdp_worker(rank, world_size, store, root, phase):
    dist.init_process_group("gloo", init_method=f"file://{store}", rank=rank, world_size=world_size)
    try:
        torch.manual_seed(0 if phase == "save" else 1)
        model = TinyModel()
        # An explicit CPU mesh: the default one picks MPS on a Mac
        mesh = init_device_mesh("cpu", (world_size,))
        fully_shard(model.proj, mesh=mesh)
        fully_shard(model, mesh=mesh)
        ckpt = root / "run" / "step4"
        if phase == "save":
            optim = torch.optim.AdamW(model.parameters(), lr=1e-2)
            model(torch.randn(2, 8)).sum().backward()
            optim.step()
            Checkpointer(save_thread_count=2).save(
                ckpt, model, optim, {"global_step": 4},
                config=OmegaConf.create({"max_duration": 4}))
        else:
            load_model_state(str(ckpt), model)
        state = dist_cp_sd.get_model_state_dict(
            model, options=dist_cp_sd.StateDictOptions(full_state_dict=True, cpu_offload=True))
        if rank == 0:
            torch.save(state, root / f"{phase}.pt")
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_fsdp_sharded_checkpoint(cc, tmp_path):
    # Saved by two FSDP2 ranks like a training run: every sharded tensor has one chunk per rank
    torch.multiprocessing.spawn(_fsdp_worker, args=(2, tmp_path / "store_save", tmp_path, "save"), nprocs=2)
    ckpt = tmp_path / "run" / "step4"
    assert len(_metadata(ckpt).state_dict_metadata["model.proj.weight"].chunks) == 2
    assert len(list((ckpt / "model_and_optim").glob("*.distcp"))) == 4

    assert cc.main([str(ckpt)]) == 0

    expected = torch.load(tmp_path / "save.pt")
    # Loaded back sharded over two ranks, and into one unsharded process
    torch.multiprocessing.spawn(_fsdp_worker, args=(2, tmp_path / "store_load", tmp_path, "load"), nprocs=2)
    fresh = TinyModel()
    load_model_state(str(ckpt), fresh)
    for state in (torch.load(tmp_path / "load.pt"), fresh.state_dict()):
        assert state.keys() == expected.keys()
        for key, value in expected.items():
            assert torch.equal(state[key], value), key

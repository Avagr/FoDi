"""Compact training checkpoints: drop the optimizer and trainer state from sharded checkpoints
in place, keeping everything evaluation reads

    # See what would be freed under a results folder (every run, every checkpoint in it)
    python scripts/compact_checkpoints.py results/ --dry_run

    # Compact them; a run's latest checkpoint is left alone while the run can still resume
    python scripts/compact_checkpoints.py results/

    # One checkpoint, also storing the weights as bf16 (halves what is left again, but lossy)
    python scripts/compact_checkpoints.py results/v1_visual/step1000 --include_latest --dtype bfloat16

A sharded checkpoint (`Checkpointer.save`, `<save_folder>/step<N>/`) holds
- `config.yaml`: the run config, where the eval scripts read the model config from;
- `model_and_optim/`: a torch distributed checkpoint (`.metadata` + `__<rank>_<i>.distcp` files)
  with the FSDP shards of the weights (`model.*` entries) and of the AdamW state (`optim.*`:
  `exp_avg` and `exp_avg_sq` of every parameter, i.e. twice the fp32 weights, plus the param
  groups);
- `train/rank<r>.pt`: per-rank trainer state (step counters, RNG, data loader and packer state);
- whatever eval runs saved next to it (`--save_to_checkpoint_dir`).

Compaction rewrites `model_and_optim/` without its `optim.*` entries: every other entry is copied
byte for byte (same files, same FSDP shard chunks, new offsets) and a new `.metadata` lists only
them; `train/` is deleted and nothing else is touched. The result is still a sharded checkpoint,
read by the very same code (`load_model_state` -> `Checkpointer.load` ->
`load_model_and_optim_state`), so `eval_molmo2.py`, `batch_eval.py`, `select_checkpoint`,
`convert_checkpoint.py`, `build_visual_loss_store.py` and starting a new run from it
(`initial_model_checkpoint`) all work unchanged. What no longer works is resuming its run, which needs the
optimizer and trainer state (the trainer fails on the missing `train/` state). So the latest
`step<N>` of a run is skipped while the run could still resume from it (N below the
`max_duration` of its `config.yaml`, e.g. a run stopped early with `--stop_at`), unless
`--include_latest`.

`--dtype bfloat16` also stores the fp32 tensors as bf16. Loading casts them back into the model's
fp32 parameters, so everything above keeps working, but the weights are rounded: eval numbers can
move slightly (norm weights, embeddings and every op outside autocast see the rounded values).

Crash safety: the new files are written to `step<N>/.model_and_optim.compact-tmp/`, synced and
verified (every entry is re-read from disk and checked against the CRC of what was written, and
every tensor is deserialized and checked against the shape and dtype of the new metadata), and
only then swapped in (`model_and_optim` -> `.model_and_optim.orig`, the new files ->
`model_and_optim`, then the original is deleted). Running the script again over a checkpoint whose
compaction was interrupted finishes or undoes it first. Checkpoints are done one at a time, each
needing free space for its compacted copy (about a third of the original with fp32 AdamW).
Local (or network-mounted) filesystems only.
"""
import argparse
import dataclasses
import io
import logging
import os
import pickle
import shutil
import sys
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
from omegaconf import OmegaConf
from torch.distributed.checkpoint.metadata import (
    ChunkStorageMetadata,
    Metadata,
    MetadataIndex,
    TensorStorageMetadata,
)

from fodi.train.checkpointer import Checkpointer
from fodi.train.remote_filesystem import _MetadataUnpickler
from fodi.util import prepare_cli_environment

log = logging.getLogger(__name__)

DCP_DIR = "model_and_optim"  # `Checkpointer.save` / `Checkpointer.load`
METADATA_FILE = ".metadata"
TRAIN_DIR = "train"
TMP_DIR = ".model_and_optim.compact-tmp"
ORIG_DIR = ".model_and_optim.orig"
OPTIM_PREFIX = "optim."
DTYPES = {"bfloat16": torch.bfloat16}
CONVERTIBLE_DTYPES = (torch.float32, torch.float64)
COPY_CHUNK = 64 << 20

# (index, storage info, crc32 of the stored bytes) of one written entry. The storage info is
# `fodi.train.remote_filesystem._StorageInfo` (relative_path, offset, length)
Written = Tuple[MetadataIndex, Any, int]


@dataclasses.dataclass
class Plan:
    ckpt: Path
    metadata: Metadata
    keep: Dict[str, List[Tuple[MetadataIndex, Any]]]  # relative path -> entries kept from it
    convert: Set[str]  # fqns of the kept tensors stored in a new dtype
    dcp_bytes: int
    optim_bytes: int
    kept_bytes: int
    train_bytes: int

    @property
    def rewrite(self) -> bool:
        return self.optim_bytes > 0 or bool(self.convert)

    @property
    def estimated_after(self) -> int:
        if not self.rewrite:
            return self.dcp_bytes
        # Leaves out the new `.metadata`. A converted fp32 tensor halves, torch.save's few
        # hundred header bytes aside
        converted = sum(
            info.length for entries in self.keep.values() for index, info in entries
            if index.fqn in self.convert)
        return self.kept_bytes - converted // 2


def _fmt(n: int) -> str:
    for unit in ("B", "KiB", "MiB", "GiB"):
        if abs(n) < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TiB"


def _tree_size(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def _read_exact(f, length: int) -> bytes:
    data = f.read(length)
    if len(data) != length:
        raise EOFError(f"{f.name}: expected {length} bytes, file ended after {len(data)}")
    return data


def _copy_exact(f_in, f_out, length: int) -> int:
    crc = 0
    while length > 0:
        chunk = _read_exact(f_in, min(length, COPY_CHUNK))
        f_out.write(chunk)
        crc = zlib.crc32(chunk, crc)
        length -= len(chunk)
    return crc


def _load_metadata(dcp_dir: Path) -> Metadata:
    # What `RemoteFileSystemReader.read_metadata` does
    with (dcp_dir / METADATA_FILE).open("rb") as f:
        return _MetadataUnpickler(f).load()


def _group_by_file(storage_data: Dict[MetadataIndex, Any]) -> Dict[str, List[Tuple[MetadataIndex, Any]]]:
    by_file = defaultdict(list)
    for index, info in storage_data.items():
        by_file[info.relative_path].append((index, info))
    for entries in by_file.values():
        entries.sort(key=lambda entry: entry[1].offset)
    return dict(by_file)


def _chunk(md: TensorStorageMetadata, index: MetadataIndex) -> ChunkStorageMetadata:
    if index.index is not None and index.index < len(md.chunks) and md.chunks[index.index].offsets == index.offset:
        return md.chunks[index.index]
    for chunk in md.chunks:
        if chunk.offsets == index.offset:
            return chunk
    raise KeyError(f"no chunk at offset {index.offset} for {index.fqn}")


def find_checkpoints(paths: Sequence[Path]) -> List[Path]:
    """Every sharded checkpoint at or below `paths`, including ones with an interrupted compaction"""
    found = set()
    for path in paths:
        if not path.is_dir():
            raise FileNotFoundError(f"{path} is not a directory")
        for dirpath, dirnames, _ in os.walk(path):
            if DCP_DIR in dirnames or ORIG_DIR in dirnames:
                # `step<N>-tmp` is a save `Checkpointer` has not finished yet
                if not dirpath.endswith("-tmp"):
                    found.add(Path(os.path.abspath(dirpath)))
                dirnames[:] = []
    return sorted(found)


def _max_steps(config_path: Path) -> Optional[int]:
    """`max_duration` of a run config in steps, like `Trainer.max_steps`, if known without the trainer"""
    if not config_path.exists():
        return None
    max_duration = OmegaConf.load(config_path).get("max_duration")
    if isinstance(max_duration, (int, float)):
        return int(max_duration)
    if isinstance(max_duration, str) and not max_duration.endswith(("T", "ep")):
        try:
            return int(float(max_duration))
        except ValueError:
            return None
    # Token or epoch budgets depend on the trainer state
    return None


def resume_blocker(ckpt: Path) -> Optional[str]:
    """Why compacting `ckpt` would break resuming its run, if it would"""
    steps = {Path(path).name: step for step, path in Checkpointer.find_checkpoints(ckpt.parent)}
    step = steps.get(ckpt.name)
    if step is None or step < max(steps.values()):
        # `allow_resume` only ever resumes from the highest `step<N>` of a save folder
        return None
    max_steps = _max_steps(ckpt / Checkpointer.CONFIG_FILENAME)
    if max_steps is not None and step >= max_steps:
        # A finished run, `restore_checkpoint` refuses to resume past `max_duration`
        return None
    return (f"latest checkpoint of a run that can still resume from it "
            f"(step {step} < max_duration {'?' if max_steps is None else max_steps})")


def recover(ckpt: Path) -> None:
    """Finish or undo an interrupted compaction of `ckpt`"""
    dcp, tmp, orig = ckpt / DCP_DIR, ckpt / TMP_DIR, ckpt / ORIG_DIR
    if orig.exists():
        if dcp.exists():
            # The verified new files were swapped in, only deleting the original was left
            log.info(f"{ckpt}: deleting the original {DCP_DIR}/ left by an interrupted compaction")
            shutil.rmtree(orig)
        else:
            log.info(f"{ckpt}: restoring the original {DCP_DIR}/ of an interrupted compaction")
            orig.rename(dcp)
    if tmp.exists():
        shutil.rmtree(tmp)


def plan(ckpt: Path, dtype: Optional[torch.dtype]) -> Plan:
    dcp = ckpt / DCP_DIR
    metadata = _load_metadata(dcp)
    missing = {index.fqn for index in metadata.storage_data} - metadata.state_dict_metadata.keys()
    if missing:
        raise ValueError(f"{dcp}: storage entries without metadata, e.g. {sorted(missing)[:3]}")

    keep = {}
    optim_bytes = kept_bytes = 0
    for rel, entries in _group_by_file(metadata.storage_data).items():
        size = (dcp / rel).stat().st_size
        end = max(info.offset + info.length for _, info in entries)
        if end > size:
            raise ValueError(f"{dcp / rel}: truncated, {size} bytes but entries up to byte {end}")
        kept = [(index, info) for index, info in entries if not index.fqn.startswith(OPTIM_PREFIX)]
        optim_bytes += sum(info.length for index, info in entries if index.fqn.startswith(OPTIM_PREFIX))
        kept_bytes += sum(info.length for _, info in kept)
        if kept:
            keep[rel] = kept
    if not any(fqn.startswith("model.") for fqn in metadata.state_dict_metadata):
        raise ValueError(f"{dcp}: no model weights in the checkpoint")

    convert = set()
    if dtype is not None:
        convert = {
            fqn for fqn, md in metadata.state_dict_metadata.items()
            if not fqn.startswith(OPTIM_PREFIX) and isinstance(md, TensorStorageMetadata)
            and md.properties.dtype in CONVERTIBLE_DTYPES and md.properties.dtype != dtype
        }
    return Plan(ckpt, metadata, keep, convert, dcp_bytes=_tree_size(dcp), optim_bytes=optim_bytes,
                kept_bytes=kept_bytes, train_bytes=_tree_size(ckpt / TRAIN_DIR))


def _rewrite_file(src: Path, dst: Path, entries: List[Tuple[MetadataIndex, Any]],
                  convert: Set[str], dtype: Optional[torch.dtype]) -> List[Written]:
    written = []
    with src.open("rb") as f_in, dst.open("xb") as f_out:
        for index, info in entries:
            f_in.seek(info.offset)
            offset = f_out.tell()
            if index.fqn in convert:
                # Entries are `torch.save`d tensors (`remote_filesystem._write_items`)
                tensor = torch.load(io.BytesIO(_read_exact(f_in, info.length)), map_location="cpu",
                                    weights_only=True)
                buffer = io.BytesIO()
                torch.save(tensor.to(dtype), buffer)
                data = buffer.getbuffer()
                f_out.write(data)
                crc = zlib.crc32(data)
            else:
                crc = _copy_exact(f_in, f_out, info.length)
            written.append((index, dataclasses.replace(info, offset=offset, length=f_out.tell() - offset), crc))
        f_out.flush()
        os.fsync(f_out.fileno())
    return written


def _verify_file(path: Path, entries: List[Tuple[MetadataIndex, Any]], metadata: Metadata,
                 crcs: Dict[MetadataIndex, int]) -> None:
    end = 0
    for index, info in entries:
        if info.offset != end:
            raise ValueError(f"{path}: entry {index.fqn} at byte {info.offset}, expected {end}")
        end += info.length
    if end != path.stat().st_size:
        raise ValueError(f"{path}: {path.stat().st_size} bytes, entries cover {end}")

    with path.open("rb") as f:
        for index, info in entries:
            f.seek(info.offset)
            data = _read_exact(f, info.length)
            if zlib.crc32(data) != crcs[index]:
                raise ValueError(f"{path}: {index.fqn} differs from what was written")
            md = metadata.state_dict_metadata[index.fqn]
            if isinstance(md, TensorStorageMetadata):
                tensor = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
                chunk = _chunk(md, index)
                if tuple(tensor.shape) != tuple(chunk.sizes) or tensor.dtype != md.properties.dtype:
                    raise ValueError(
                        f"{path}: {index.fqn} is {tensor.dtype}{list(tensor.shape)}, the metadata "
                        f"says {md.properties.dtype}{list(chunk.sizes)}")


def write_compact(p: Plan, out: Path, dtype: Optional[torch.dtype], num_threads: int) -> Metadata:
    """Write the kept entries of `p` as a distributed checkpoint in `out`, verified on disk"""
    src = p.ckpt / DCP_DIR
    out.mkdir()
    with ThreadPoolExecutor(num_threads) as pool:
        results = pool.map(
            lambda item: _rewrite_file(src / item[0], out / item[0], item[1], p.convert, dtype),
            p.keep.items())
        written = [entry for result in results for entry in result]

    state_dict_metadata = {}
    for fqn, md in p.metadata.state_dict_metadata.items():
        if fqn.startswith(OPTIM_PREFIX):
            continue
        if fqn in p.convert:
            md = dataclasses.replace(md, properties=dataclasses.replace(md.properties, dtype=dtype))
        state_dict_metadata[fqn] = md
    planner_data = p.metadata.planner_data
    if isinstance(planner_data, dict):
        planner_data = {k: v for k, v in planner_data.items() if not k.startswith(OPTIM_PREFIX)}
    metadata = dataclasses.replace(
        p.metadata,
        state_dict_metadata=state_dict_metadata,
        planner_data=planner_data,
        storage_data={index: info for index, info, _ in written},
    )
    with (out / METADATA_FILE).open("xb") as f:
        pickle.dump(metadata, f)
        f.flush()
        os.fsync(f.fileno())

    # Verify what is on disk now, starting from the metadata as a loader would
    reread = _load_metadata(out)
    if (reread.state_dict_metadata.keys() != state_dict_metadata.keys()
            or reread.storage_data.keys() != metadata.storage_data.keys()):
        raise ValueError(f"{out}: the metadata does not read back as written")
    if {entry.fqn for entry in reread.storage_data} != state_dict_metadata.keys():
        raise ValueError(f"{out}: entries without data or data without entries")
    crcs = {index: crc for index, _, crc in written}
    by_file = _group_by_file(reread.storage_data)
    if set(os.listdir(out)) != set(by_file) | {METADATA_FILE}:
        raise ValueError(f"{out}: unexpected files {sorted(set(os.listdir(out)) - set(by_file))}")
    with ThreadPoolExecutor(num_threads) as pool:
        list(pool.map(lambda item: _verify_file(out / item[0], item[1], reread, crcs), by_file.items()))
    return reread


def compact(ckpt: Path, dtype: Optional[torch.dtype], num_threads: int, dry_run: bool) -> Tuple[int, int]:
    """Compact one checkpoint, returns its (before, after) size in bytes"""
    p = plan(ckpt, dtype)
    before = p.dcp_bytes + p.train_bytes
    if not p.rewrite and not (ckpt / TRAIN_DIR).exists():
        log.info(f"{ckpt}: already compact ({_fmt(before)})")
        return before, before

    what = [f"optimizer state {_fmt(p.optim_bytes)}"] if p.optim_bytes else []
    if p.convert:
        what.append(f"{len(p.convert)} tensors to {dtype}")
    if (ckpt / TRAIN_DIR).exists():
        what.append(f"{TRAIN_DIR}/ {_fmt(p.train_bytes)}")
    log.info(f"{ckpt}: {_fmt(before)} -> ~{_fmt(p.estimated_after)} ({', '.join(what)})")
    if dry_run:
        return before, p.estimated_after

    if p.rewrite:
        tmp = ckpt / TMP_DIR
        write_compact(p, tmp, dtype, num_threads)
        dcp, orig = ckpt / DCP_DIR, ckpt / ORIG_DIR
        dcp.rename(orig)
        tmp.rename(dcp)
        shutil.rmtree(orig)
    if (ckpt / TRAIN_DIR).exists():
        shutil.rmtree(ckpt / TRAIN_DIR)
    after = _tree_size(ckpt / DCP_DIR)
    log.info(f"{ckpt}: done, {_fmt(before)} -> {_fmt(after)}")
    return before, after


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", type=Path,
                        help="Checkpoint directories, or directories to search for them "
                             "(a save folder, `results/`, ...)")
    parser.add_argument("--dry_run", action="store_true",
                        help="Only report what would be removed and how much space it frees")
    parser.add_argument("--include_latest", action="store_true",
                        help="Also compact the latest checkpoint of runs that could still resume "
                             "from it (they no longer can afterwards)")
    parser.add_argument("--dtype", choices=sorted(DTYPES),
                        help="Also store fp32 tensors in this dtype (lossy, see above)")
    parser.add_argument("--num_threads", type=int, default=8,
                        help="Files rewritten and verified in parallel")
    args = parser.parse_args(argv)
    dtype = DTYPES[args.dtype] if args.dtype else None

    checkpoints = find_checkpoints(args.paths)
    log.info(f"Found {len(checkpoints)} sharded checkpoints")
    total_before = total_after = 0
    failed = []
    for ckpt in checkpoints:
        try:
            if (ckpt / TMP_DIR).exists() or (ckpt / ORIG_DIR).exists():
                if args.dry_run:
                    log.info(f"{ckpt}: interrupted compaction, rerun without --dry_run to repair it")
                    continue
                recover(ckpt)
            blocker = None if args.include_latest else resume_blocker(ckpt)
            if blocker:
                log.info(f"{ckpt}: skipped, {blocker}; --include_latest compacts it anyway")
                continue
            before, after = compact(ckpt, dtype, args.num_threads, args.dry_run)
            total_before += before
            total_after += after
        except Exception:
            log.exception(f"{ckpt}: failed")
            failed.append(ckpt)
            if not args.dry_run:
                try:
                    recover(ckpt)
                except Exception:
                    log.exception(f"{ckpt}: could not clean up, rerun the script on it to repair it")

    log.info(f"{'Would free' if args.dry_run else 'Freed'} {_fmt(total_before - total_after)} "
             f"({_fmt(total_before)} -> {_fmt(total_after)})")
    if failed:
        log.error(f"{len(failed)} checkpoints failed: {', '.join(map(str, failed))}")
    return 1 if failed else 0


if __name__ == "__main__":
    prepare_cli_environment()
    sys.exit(main())

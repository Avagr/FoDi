import dataclasses
import logging
import sys
import time
from typing import List, Optional, Any, Dict, Tuple

import numpy as np
import torch
from torch.utils.data import Sampler

from fodi.data.dataset import DeterministicDataset
from fodi.data.utils import make_random_state
from fodi.torch_util import (
    get_world_size,
    get_global_rank,
)

log = logging.getLogger(__name__)


@dataclasses.dataclass
class WorkerState:
    """State of a DataLoader worker that is using packing"""

    worker_global_id: int
    """Global id for the worker"""

    on_example: int
    """Last example that was added to the packer"""

    skipped_example_ids: List[int]
    """Examples the packer is currently buffering"""

    dataset_counts: Optional[List[int]] = None
    """Per-dataset counts of examples sampled from the mixture stream up to `on_example`"""

    @property
    def version(self):
        return self.on_example


@dataclasses.dataclass
class IterableDataMixtureCheckpoint:
    """Light-weight checkpoint that stores the state of a `IterableDatasetMixture`"""
    worker_states: List[WorkerState]
    world_size: int
    num_workers: int
    next_worker_id: int = 0

    def __post_init__(self):
        num_global_workers = self.world_size * self.num_workers
        states_by_id: Dict[int, WorkerState] = {}
        for state in self.worker_states:
            if not 0 <= state.worker_global_id < num_global_workers:
                raise ValueError(
                    f"Worker id {state.worker_global_id} outside the {num_global_workers} "
                    f"workers of world_size={self.world_size} x num_workers={self.num_workers}")
            previous = states_by_id.get(state.worker_global_id)
            if previous is None or previous.version < state.version:
                states_by_id[state.worker_global_id] = state
        missing = [i for i in range(num_global_workers) if i not in states_by_id]
        if missing:
            # Workers that have not yielded a batch yet (a run shorter than `num_workers`
            # steps, or a packer still filling its buffer) have contributed nothing the
            # model trained on, so on resume they correctly start from their first example
            log.warning(f"Dataloader workers {missing} have not produced a batch yet, "
                        f"checkpointing them as unstarted")
            for worker_id in missing:
                states_by_id[worker_id] = WorkerState(worker_id, on_example=-1, skipped_example_ids=[])
        self.worker_states = [states_by_id[i] for i in range(num_global_workers)]

    def seen_example(self, on_example: int) -> bool:
        """Whether the checkpointed dataloader already produced example number `on_example`"""
        state = self.worker_states[on_example % len(self.worker_states)]
        return (state.on_example >= on_example) and (on_example not in state.skipped_example_ids)


def get_dataset_sample_counts(worker_states: List[WorkerState]) -> Optional[List[int]]:
    """Get per-dataset counts of examples sampled from the mixture stream

    Every worker replays the entire sampling stream, so the counts from the state that has
    advanced the furthest cover all examples drawn so far, including the handful of examples
    workers have buffered in their packers but not yet yielded.
    """
    # `getattr` since states loaded from old checkpoints can predate `dataset_counts`
    worker_states = [x for x in worker_states if getattr(x, "dataset_counts", None) is not None]
    if not worker_states:
        return None
    newest = max(worker_states, key=lambda x: x.on_example)
    return list(newest.dataset_counts)


class IterableDatasetMixture(torch.utils.data.IterableDataset[Dict[str, Any]]):
    """Infinitely iterates over a mixture of datasets"""

    def __init__(
        self,
        datasets: List[DeterministicDataset],
        global_batch_size: Optional[int],
        packer: Any = None,
        mixture_rates: List[float]=None,
        seed: int = 0,
        start_index: int = 0,
        shuffle: bool = True,
        world_size: Optional[int] = None,
        rank: Optional[int] = None,
        stratify: bool = False,
        worker_info=None,
        track_packing_state: bool = False,
        resume_from: Optional[IterableDataMixtureCheckpoint] = None,
        dataset_names: Optional[List[str]] = None,
    ):
        self.datasets = list(datasets)
        self.dataset_names = list(dataset_names) if dataset_names else None
        self.track_packing_state = track_packing_state
        if mixture_rates:
            self.mixture_rates = np.array(mixture_rates, dtype=np.float32)
        else:
            self.mixture_rates = None

        self.seed = seed
        assert seed is not None
        self.shuffle = shuffle
        self.global_batch_size = global_batch_size

        self.resume_from = resume_from
        self.resume_from_index: int = start_index

        self.rank = rank if rank is not None else get_global_rank()
        self.world_size = world_size if world_size is not None else get_world_size()

        self.device_batch_size = global_batch_size // self.world_size
        self.stratify = stratify
        self.worker_info = worker_info  # For testing
        self.packer = packer

        self.global_batch_size = global_batch_size

    def _get_next_source(self, rng, counts) -> int:
        if len(self.datasets) == 1:
            return 0
        if self.stratify:
            return np.argmax(self.mixture_rates - counts/counts.sum())
        else:
            return rng.choice(len(self.datasets), p=self.mixture_rates)

    def _get_order(self, dataset_ix, epoch):
        shuffled_order = np.arange(len(self.datasets[dataset_ix]), dtype=np.int32)
        # Three seeds so this seed is not correlated with the seed used in dataset.get
        make_random_state(self.seed, epoch, 1).shuffle(shuffled_order)
        return shuffled_order

    def __iter__(self):
        worker_info = self.worker_info or torch.utils.data.get_worker_info()
        if worker_info:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
            if (
                self.resume_from is not None and
                self.resume_from.num_workers == num_workers and
                self.world_size == self.resume_from.world_size
            ):
                # Offset the worker ids so that the first batch will be yielded by worker_id
                # `resume_first_worker_id`
                # This is needed if resuming from stateful workers since, for example, if
                # worker 1 was the last worker used before checkpointing we should start
                # with worker 2, not worker 0
                worker_id = (worker_id + self.resume_from.next_worker_id) % worker_info.num_workers
        else:
            num_workers = 1
            worker_id = 0

        global_worker_id = self.rank * num_workers + worker_id
        num_global_workers = self.world_size * num_workers

        rng = np.random.RandomState(self.seed)
        counts = np.zeros(len(self.datasets), dtype=np.int64)

        on_example = -1
        shuffled_ixs = [(None, None) for _ in self.datasets]
        # Timing breakdown logged per-worker since profilers on the main process cannot
        # see where dataloader workers spend their time
        iter_start = time.perf_counter()
        examples_loaded = 0
        n_yielded = 0
        time_in_get = 0.0
        time_in_pack = 0.0
        while True:
            # Get the next dataset to sample, we do this in every worker, and even if we
            # are fast-forwarding, so `rng` and `counts` are synced with `on_example`
            dataset_ix = self._get_next_source(rng, counts)
            count = int(counts[dataset_ix])
            counts[dataset_ix] += 1
            on_example += 1

            # Maybe fast-forwarding past this example
            if self.resume_from:
                if self.resume_from.seen_example(on_example):
                    continue
            elif on_example < self.resume_from_index:
                continue

            # Check if the worker is assigned this example
            if self.global_batch_size and self.packer is None:
                # `DataLoader` will collect full batches one-at-a-time for each worker
                # (so global batch 0 is produced by all worker 0s on each rank)
                # To ensure each batch contains examples `on_example` to `on_example+global_batch_size`
                # we therefore have to assign example_ids->workers im blocks of size global_batch_size
                # This prevents data order changing w/num workers and edge cases where examples
                # from near the end of an epoch and the start of the next epoch get mixed together.
                on_batch = on_example // self.global_batch_size
                if on_batch % num_workers != worker_id:
                    continue
                batch_ix = on_example % self.global_batch_size
                if batch_ix % self.world_size != self.rank:
                    continue
            else:
                # if packing we can't make similar promises about the data order, or compute
                # what batch we are on in the same way, so we just keep it simple
                if on_example % num_global_workers != global_worker_id:
                    continue

            # Actually the load the example
            dataset = self.datasets[dataset_ix]
            epoch = count // len(dataset)
            if self.shuffle:
                shuffled_for, shuffled_order = shuffled_ixs[dataset_ix]
                if epoch != shuffled_for:
                    shuffled_order = self._get_order(dataset_ix, epoch)
                    shuffled_ixs[dataset_ix] = (epoch, shuffled_order)

                example_ix = int(shuffled_order[count % len(dataset)])
            else:
                example_ix = count % len(dataset)
            try:
                if count > 0 and count % 10000 == 0:
                    log.info(f"Processed {count} examples")
                t0 = time.perf_counter()
                out = dataset.get(example_ix, epoch)
                time_in_get += time.perf_counter() - t0
                examples_loaded += 1
            except Exception as e:
                e.add_note(f"Error getting example {example_ix}/{epoch} from {dataset.dataset}")
                raise e

            # Either yield it or add it to the packer
            if self.packer is None:
                yield out
                n_yielded += 1
            else:
                t0 = time.perf_counter()
                out = self.packer(on_example, out)
                time_in_pack += time.perf_counter() - t0
                if out is not None:
                    if self.track_packing_state:
                        # Snapshot the worker state to enable dataset checkpointing
                        out["data_worker_state"] = WorkerState(
                            global_worker_id, on_example, self.packer.get_buffered_example_ids(),
                            dataset_counts=counts.tolist())
                    yield out
                    n_yielded += 1
                else:
                    continue
            if n_yielded == 100 or n_yielded % 1000 == 0:
                elapsed = time.perf_counter() - iter_start
                log.info(
                    f"Data worker {global_worker_id}: yielded {n_yielded} items from "
                    f"{examples_loaded} examples in {elapsed:.1f}s "
                    f"(example loading/preprocessing {time_in_get:.1f}s, packing {time_in_pack:.1f}s)")

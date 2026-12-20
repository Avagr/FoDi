from __future__ import annotations

import logging
import time
from copy import deepcopy
from dataclasses import dataclass
from typing import Optional, Dict, List, Tuple

import numpy as np
import omegaconf
from torch.utils.data import DataLoader, DistributedSampler

from fodi.config import BaseConfig
from fodi.data.dataset import DeterministicDataset, Dataset
from fodi.diffusion.noisers import DEFAULT_NOISER_ID, build_noise_type_table
from fodi.data.dynamic_packer import PackingConfig
from fodi.data.get_dataset import get_dataset_by_name
from fodi.data.iterable_dataset_mixture import IterableDatasetMixture
from fodi.data.label_sources import get_label_source
from fodi.data.label_store import (
    ON_MISS_POLICIES, LabelStore, LabelStoreSet, default_label_store_root, label_store_path,
    preprocessor_provenance, store_exists)
from fodi.models.model_config import BaseModelConfig
from fodi.preprocessing.preprocessor_utils import TOKEN_POOLING_KEYS, \
    VariablePaddingSpec
from fodi.torch_util import get_global_rank, get_world_size

log = logging.getLogger(__name__)


@dataclass
class KwargsMixture(BaseConfig):
    """Group of datasets with a fixed sampling rate"""
    rate: float
    datasets: List[WeightedDataset]
    name: Optional[str] = None  # only used for logging


@dataclass
class WeightedDataset(BaseConfig):
    """Dataset, its sampling rate, and its noising strategy"""

    dataset_name: str
    """Data source to use"""

    sampling_rate: Optional[float] = None
    """Flat sampling rate, will be normalized"""

    noise_type: Optional[str] = None
    """Diffusion noising strategy for this dataset

    A `NOISER_REGISTRY` name or a parametrized 'mix[type:frac,...]' spec (so a
    dataset can e.g. keep the default strategy for a fraction of its samples).
    Datasets without an override use the global `DiffusionConfig.noise_type`.
    Only meaningful for diffusion training runs.
    """


def get_dataset_noise_types(
        data_config: Optional["DataLoaderConfig"], default_noise_type: str) -> Optional[Dict[str, str]]:
    """Effective diffusion noising strategy of every dataset in a training config

    Used to record the per-dataset strategies in saved configs (see
    `DiffusionConfig.dataset_noise_types`); the mixture's `WeightedDataset.noise_type`
    remains the authoritative setting.
    """
    if data_config is None:
        return None
    noise_types = {}
    if data_config.dataset:
        noise_types[data_config.dataset] = default_noise_type
    if data_config.kwargs_mixture:
        for group in data_config.kwargs_mixture:
            for task in group.datasets:
                noise_types[task.dataset_name] = task.noise_type or default_noise_type
    return noise_types or None


def get_noise_type_table(data_config: Optional["DataLoaderConfig"]) -> List[str]:
    """Per-dataset noise-type spec table for a training data config

    Derived deterministically from the mixture, so the data pipeline (which tags
    tokens with table indices, see `_build_mixture`) and the trainer's
    `PerDatasetNoiser` (which builds the strategies) agree on ids without passing
    state between them. Empty unless some dataset sets `WeightedDataset.noise_type`.
    """
    if data_config is None or not data_config.kwargs_mixture:
        return []
    return build_noise_type_table(
        task.noise_type for group in data_config.kwargs_mixture for task in group.datasets)


@dataclass
class DataLoaderConfig(BaseConfig):
    """Configuration for a torch `DataLoader`"""

    dataset: Optional[str] = None
    """Dataset name, will be used for `get_dataset_by_name`"""

    kwargs_mixture: Optional[List[KwargsMixture]] = None

    split: str = omegaconf.MISSING
    """Dataset split to load"""

    seed: int = omegaconf.MISSING
    """Dataset seed for shuffling and augmentation"""

    pad: Optional[str] = "to_max"
    """How to pad in the collator"""

    sequence_length: Optional[int] = None
    """Max sequence length to truncate examples to in the Collator"""

    shuffle: Optional[bool] = True
    """Should the data be shuffled"""

    start_index: int = 0
    """Example index to start at"""

    packing: Optional[PackingConfig] = None
    """Enable dynamic packing and set packing parameters"""

    enable_variable_sized_token_pooling: bool = True

    # DataLoader args passed to `torch.DataLoader`
    num_workers: int = 0
    drop_last: bool = False
    pin_memory: bool = True
    prefetch_factor: Optional[int] = None
    persistent_workers: bool = True
    timeout: int = 0

    multiprocessing_context: Optional[str] = "fork"
    """Start method for dataloader workers

    The global start method is "spawn" (see `prepare_torchrun_environment`), which requires
    pickling the entire dataset mixture to each worker and re-importing all modules there,
    making worker startup take minutes. Workers only do CPU preprocessing so "fork" is safe
    and starts near-instantly; set to "spawn" if a fork-related deadlock is suspected.
    """

    label_sources: Optional[List[str]] = None
    """Label sources (`fodi/data/label_sources.py`) whose precomputed per-token stores are
    attached to every training dataset; each stored column becomes a `token_label_<column>`
    batch channel (see `docs/label_stores.md`). Datasets without a store for a source emit
    that source's fill values."""

    label_store_root: Optional[str] = None
    """Root directory of the label stores, default `$MOLMO_DATA_DIR/label_stores`"""

    label_store_on_miss: str = "warn"
    """What to do for an answer with no stored unit: `fill` silently, `warn` (fill, log the
    first miss per store and count the rest), or `error`, which also refuses a dataset
    without a store"""

    def __post_init__(self):
        if self.label_store_on_miss not in ON_MISS_POLICIES:
            raise ValueError(
                f"label_store_on_miss must be one of {ON_MISS_POLICIES}, got "
                f"{self.label_store_on_miss!r}")

    def _open_label_stores(self, dataset_name: str, dataset, preprocessor) -> Optional[LabelStoreSet]:
        """The stores of every configured label source for one training dataset"""
        if not self.label_sources:
            return None
        root = self.label_store_root or default_label_store_root()
        provenance = preprocessor_provenance(preprocessor)
        stores = []
        for source_name in self.label_sources:
            source = get_label_source(source_name)
            path = label_store_path(root, source_name, dataset_name, self.split)
            name = f"{source_name}/{dataset_name}/{self.split}"
            if store_exists(path):
                store = LabelStore(
                    path, columns=source.columns, on_miss=self.label_store_on_miss,
                    name=name, expected_meta=provenance)
                if len(store) != len(dataset):
                    raise ValueError(
                        f"Label store {path} has {len(store)} examples but dataset "
                        f"{dataset_name}/{self.split} has {len(dataset)}; rebuild the store")
                log.info(f"Attached label store {name} ({store.num_units} units)")
            elif self.label_store_on_miss == "error":
                raise FileNotFoundError(
                    f"No label store for {name} at {path}: none of its answers has a stored "
                    f"unit, which label_store_on_miss='error' does not allow. Build the store "
                    f"or use 'warn'")
            else:
                log.warning(
                    f"No label store for {name} at {path}; its channels "
                    f"{[c.name for c in source.columns]} will hold fill values")
                store = LabelStore.empty(source.columns, len(dataset), name=name)
            stores.append(store)
        return LabelStoreSet(stores)

    def build_eval_dataloader(
        self,
        model_config: BaseModelConfig,
        batch_size: int,
        for_inference: bool,
        pad_batches: bool = False,
        max_steps_for_padding=None,
        include_image=False,
    ) -> DataLoader:
        log.info(f"Loading eval dataset: {self.dataset}/{self.split}")

        if self.pad:
            if not self.sequence_length:
                raise ValueError("Cannot pad without a sequence length set")

        preprocessor = model_config.build_preprocessor(
            for_inference=for_inference,
            is_training=False,
            max_seq_len=self.sequence_length,
            include_image=include_image
        )

        dataset = get_dataset_by_name(self.dataset, self.split)
        n_pad = 0
        dp_world_size = get_world_size()

        if pad_batches and not self.drop_last:
            global_batch_size = batch_size * dp_world_size
            n_steps = (len(dataset) + global_batch_size - 1) // global_batch_size
            if max_steps_for_padding:
                n_steps = min(n_steps, max_steps_for_padding)
            if n_steps*global_batch_size > len(dataset):
                # Pad the dataset so that it can produce enough batches of `global_batch_size` size
                # to cover the entire dataset without dropping any examples
                # We need this if evaluating FSDP models since they will need all devices to get
                # exactly the same number of batches
                n_pad = (n_steps*global_batch_size) - len(dataset)

        dataset = DeterministicDataset(
            dataset=dataset,
            seed=self.seed,
            preprocessor=preprocessor,
            n_pad=n_pad
        )
        output_shapes = preprocessor.get_output_shapes()
        if self.pad:
            output_shape_str = ", ".join(f"{k}={v.shape}" for k, v in output_shapes.items())
            log.info(f"Building eval dataset with output shapes: {output_shape_str}")
        collator = model_config.build_collator(output_shapes, self.pad)

        if self.packing is not None:
            raise NotImplementedError("Packing an evaluation loader is not part of this release")
        sampler = DistributedSampler(
            dataset,
            drop_last=self.drop_last,
            shuffle=self.shuffle,
            num_replicas=dp_world_size,
            rank=get_global_rank(),
            seed=self.seed,
        )
        return DataLoader(
            dataset,
            batch_size=batch_size,
            collate_fn=collator,
            num_workers=self.num_workers,
            sampler=sampler,
            pin_memory=self.pin_memory,
            prefetch_factor=None if self.num_workers == 0 else self.prefetch_factor,
            persistent_workers=False if self.num_workers == 0 else self.persistent_workers,
            timeout=self.timeout,
            multiprocessing_context=None if self.num_workers == 0 else self.multiprocessing_context,
        )

    def _build_mixture(self, preprocessor):
        if self.dataset:
            ds = get_dataset_by_name(self.dataset, self.split)
            datasets = [DeterministicDataset(
                ds, preprocessor, self.seed, dataset_id=0,
                label_stores=self._open_label_stores(self.dataset, ds, preprocessor))]
            rates = [1]
            names = [self.dataset]
        else:
            mixture: Dict[str, Tuple[Dataset, float, Optional[Dict]]] = {}
            if self.kwargs_mixture:
                total_rate = {}
                for group in self.kwargs_mixture:
                    group_datasets = {}
                    for task in group.datasets:
                        t0 = time.perf_counter()
                        log.info(f"Loading train dataset {task.dataset_name}/{self.split}")
                        dataset = get_dataset_by_name(task.dataset_name, self.split)
                        delta = time.perf_counter() - t0
                        if delta > 1:
                            log.info(f"Dataset {task.dataset_name}/{self.split} took {delta:0.1f} seconds")
                        size = np.sqrt(len(dataset))
                        if task.sampling_rate is not None:
                            size = size * task.sampling_rate
                        group_datasets[task.dataset_name] = (dataset, size, task)
                    total_rate = sum(x[1] for x in group_datasets.values())
                    mixture.update({name: (ds, r/total_rate*group.rate, w)
                                    for name, (ds, r, w) in group_datasets.items()})
            else:
                raise ValueError("A training loader needs `dataset` or `kwargs_mixture`")

            total_rate = sum(x[1] for x in mixture.values())
            mixture = sorted(mixture.items(), key=lambda x: x[0])
            rates = [rate/total_rate for (_, (_, rate, _)) in mixture]
            # If any dataset overrides the noising strategy, every dataset must tag its
            # tokens (the packer concatenates `token_label_*` keys, so a missing tag
            # would misalign the packed rows)
            noise_type_ids = {
                spec: i for i, spec in enumerate(get_noise_type_table(self))}
            datasets = []
            # Every dataset also tags its tokens with its index in `names` (same order
            # as `datasets`), consumed by per-dataset diagnostics in the trainer
            for dataset_id, (name, (dataset, _, task)) in enumerate(mixture):
                noiser_id = None
                if noise_type_ids:
                    if task.noise_type is not None:
                        noiser_id = noise_type_ids[task.noise_type]
                    else:
                        noiser_id = DEFAULT_NOISER_ID
                # Stores live on the dataset wrapper, not the (deep-copied) preprocessor
                label_stores = self._open_label_stores(name, dataset, preprocessor)
                datasets.append(DeterministicDataset(
                    dataset, deepcopy(preprocessor), self.seed,
                    noiser_id=noiser_id, dataset_id=dataset_id, label_stores=label_stores))
            log.info("Sampling rates:")
            names = list(x[0] for x in mixture)
            for ix in np.argsort(rates)[::-1]:
                log.info(f"{names[ix]}: {100*rates[ix]:0.2f} (size={len(datasets[ix])})")
        return datasets, rates, names

    def build_train_dataloader(
        self,
        model_config: BaseModelConfig,
        global_batch_size: int,
    ) -> DataLoader:
        if self.pad:
            if not self.sequence_length:
                raise ValueError("Cannot pad without a sequence length set")
        preprocessor = model_config.build_preprocessor(
            for_inference=False, is_training=True, max_seq_len=self.sequence_length)
        datasets, rates, dataset_names = self._build_mixture(preprocessor)
        output_shapes = preprocessor.get_output_shapes()
        if self.packing:
            # Tell the collator these keys can have a variable shape after padding
            if self.enable_variable_sized_token_pooling:
                for k in TOKEN_POOLING_KEYS:
                    spec = output_shapes.get(k)
                    if spec is not None:
                        output_shapes[k] = VariablePaddingSpec([1]*len(spec.shape), spec.dtype)
            if (hasattr(model_config, "vision_backbone") and
                model_config.vision_backbone and not
                model_config.vision_backbone.pooling_attention_mask):
                log.warning("Packing should be used with models with pooling_attention_mask=True "
                            "to avoid unexpected test-time behavior")
            max_text_len = output_shapes["tokens"].shape[0]
            max_image_len = output_shapes["images"].shape[0]
            log.info(f"Packing with text={max_text_len}, images={max_image_len}")
            packer = self.packing.bulid(max_text_len, max_image_len)
        else:
            packer = None

        output_shape_str = ", ".join(f"{k}={v.shape}" for k, v in output_shapes.items())
        log.info(f"Building train dataset with output shapes: {output_shape_str}")
        collator = model_config.build_collator(output_shapes, self.pad)

        dataset = IterableDatasetMixture(
            start_index=self.start_index,
            datasets=datasets,
            dataset_names=dataset_names,
            mixture_rates=rates,
            seed=self.seed,
            shuffle=self.shuffle,
            packer=packer,
            track_packing_state=self.packing is not None and self.packing.track_packing_state,
            global_batch_size=global_batch_size
        )

        world_size = get_world_size()
        assert global_batch_size % world_size == 0, \
            f"Global batch size {global_batch_size} not divisible by world size {world_size}"
        device_batch_size = global_batch_size // world_size

        return DataLoader(
            dataset,
            batch_size=device_batch_size,
            drop_last=self.drop_last,
            collate_fn=collator,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            prefetch_factor=None if self.num_workers == 0 else self.prefetch_factor,
            persistent_workers=self.persistent_workers,
            timeout=self.timeout,
            multiprocessing_context=None if self.num_workers == 0 else self.multiprocessing_context,
        )


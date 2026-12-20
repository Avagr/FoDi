import os
import warnings
from os.path import join

import datasets
import numpy as np

from fodi.data.utils import make_random_state
from fodi.util import flatten_list

if "MOLMO_DATA_DIR" in os.environ:
    DATA_HOME = join(os.environ["MOLMO_DATA_DIR"], "torch_datasets")
else:
    warnings.warn("MOLMO_DATA_DIR is not set, data loading might fail")
    DATA_HOME = os.environ.get('DATA_HOME', "")

class Dataset:
    text_only = False
    """Whether the examples carry no image or video. The SFT launch scripts keep the
    visual noisers off such datasets (`apply_text_only_noise_types` in launch_scripts/sft.py)"""

    @classmethod
    def download(cls, n_procs=1):
        raise NotImplementedError()

    def __len__(self):
        raise NotImplementedError()

    def __getitem__(self, item):
        return self.get(item, np.random)

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def get(self, item, rng):
        # `rng` is used to support deterministic data augmentation for tasks that require it.
        # Used to avoid the hazards of relying on the global rng state for determinism
        raise NotImplementedError()


class DeterministicDataset:
    """Dataset wrapper that supports padding and control the random seed based on the epoch"""

    def __init__(self, dataset: Dataset, preprocessor, seed, n_pad=0,
                 preprocessor_kwargs=None, noiser_id=None, dataset_id=None, label_stores=None):
        self.dataset = dataset
        self.preprocessor = preprocessor
        self.seed = seed
        self.n_pad = n_pad
        self.preprocessor_kwargs = preprocessor_kwargs if preprocessor_kwargs else {}
        self.noiser_id = noiser_id
        self.dataset_id = dataset_id
        self.label_stores = label_stores
        """Precomputed per-token label stores of this dataset (`LabelStoreSet`), or None"""

    def __len__(self):
        return len(self.dataset) + self.n_pad

    def __getitem__(self, idx):
        return self.get(idx, 0)

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def get(self, idx, epoch=0):
        rng = make_random_state(idx, epoch)
        if idx >= len(self.dataset):
            # Padding example
            item = self.dataset.get(0, rng)
            item = dict(item, metadata=dict(item.get("metadata", {}), valid=False))
        else:
            item = dict(self.dataset.get(idx, rng))
        if self.label_stores is not None:
            # The example's stored answer labels; the preprocessor matches them to the
            # answers it tokenizes and emits them as `token_label_*` channels
            item["token_label_store"] = self.label_stores.example(
                0 if idx >= len(self.dataset) else idx)
        if self.preprocessor:
            item = self.preprocessor(item, rng, **self.preprocessor_kwargs)
        if self.noiser_id is not None and "input_tokens" in item:
            # Tags every token with this dataset's diffusion noising strategy so it
            # survives packing/collation, which can mix datasets within a batch row
            item["token_label_noiser"] = np.full(
                len(item["input_tokens"]), self.noiser_id, dtype=np.int32)
        if self.dataset_id is not None and "input_tokens" in item:
            # Tags every token with the index of its dataset in the training mixture, so
            # per-dataset diagnostics (e.g. the masking sample log) can attribute tokens
            # of packed rows to their dataset
            item["token_label_dataset"] = np.full(
                len(item["input_tokens"]), self.dataset_id, dtype=np.int32)
        return item


class DatasetBase(Dataset):
    def __init__(self, split, sample: int=None):
        super().__init__()
        self.split = split
        self.sample = sample
        data = self.load()
        if sample is not None:
            data = data[:self.sample]
        self.data = data

    def load(self):
        raise NotImplementedError()

    def __len__(self):
        if self.data is None:
            raise ValueError("Dataset not loaded")
        return len(self.data)

    def __getitem__(self, item):
        return self.get(item, rng=np.random)

    def get(self, item, rng):
        raise NotImplementedError()


class HfDataset(Dataset):
    PATH = None

    @classmethod
    def download(cls, n_procs=None):
        datasets.load_dataset_builder(cls.PATH).download_and_prepare()

    def __init__(self, split: str, keep_in_memory=True, **kwargs):
        self.split = split
        self.dataset = datasets.load_dataset(
            self.PATH, split=split, keep_in_memory=keep_in_memory, **kwargs)

    def __len__(self):
        return len(self.dataset)


class Ai2HfDataset(Dataset):

    def __init__(self, name, hf_source, style, flatten_annotations=False, sample=None):
        self.hf_source = hf_source
        self.style = style
        self.sample = sample
        self.data = datasets.load_dataset(hf_source, name=name, keep_in_memory=flatten_annotations)["train"]
        if flatten_annotations:
            self.data = flatten_list([(dict(message_list=[msg]) for msg in ex["message_list"])
                                      for ex in self.data])
            if self.sample is not None:
                np.random.RandomState(69282).shuffle(self.data)
                self.data = self.data[:sample]
        else:
            if sample is not None:
                self.data = self.data.shuffle(seed=69282).select(range(sample))

    def __len__(self):
        return len(self.data)

    def get(self, item, rng):
        example = dict(self.data[item])
        metadata = {}
        for k in list(example):
            if k.startswith("metadata/"):
                metadata[k[len("metadata/"):]] = example.pop(k)
        example["image"] = join(DATA_HOME, example["image"])
        if "message_lists" in example:
            example["message_lists"] = [dict(msg, style=self.style) for msg in example["message_list"]]
        else:
            example["style"] = self.style
        example["metadata"] = metadata
        return example

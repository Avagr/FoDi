import logging
import os
import re
from os.path import join, exists

import datasets
import numpy as np

from fodi.data.dataset import DATA_HOME, Dataset
from fodi.data.dataset_builders.download_urls import download_pixmo_urls, filter_and_group_data
from fodi.data.utils import save_local_dataset
from fodi.preprocessing.detect_counting_question import is_pixmo_point_and_count_question
from fodi.util import flatten_lists

if DATA_HOME is not None:
    PIXMO_DATASETS = join(DATA_HOME, "pixmo_datasets")
else:
    PIXMO_DATASETS = None
"""Where to save local version of the data after URLs filtering"""

if "PIXMO_IMAGE_DIR" in os.environ:
    PIXMO_IMAGES = os.environ["PIXMO_IMAGE_DIR"]
elif DATA_HOME is not None:
    PIXMO_IMAGES = join(DATA_HOME, "pixmo_images")
else:
    PIXMO_IMAGES = None
"""Where to save downloaded images"""


VERIFY = True
"""Verify SSL certificates when downloading"""

NO_POINT_PREFIX = [
    "No pointing: ",
    "No pointing: ",
    "no pointing:\n",
    "No pointing:\n",
    "Not pointing:\n",
    "No Points: ",
    "No Points: ",
    "NO POINTING\n",
    "No pontiing\n",
    "No Points:\n ",
    "No pointing\n",
    "Do not point. ",
    "Refrain from pointing. ",
    "Avoid generating points . ",
    "For this question, do not use points. ",
    "Refrain from using points:\n",
    "Don't include points in your response. ",
    "Don't point. ",
    "Don't use points. ",
    "Please don't use points.\n\n",
    "Please don't use points.\n\n",
    "Respond without using points. ",
    "Respond without pointing:\n",
    "Do not generate ponits: ",
    "Do not point. ",
    "Do not point\n",
    "no pointing\n\n",
    "Answer without points: ",
    "Answer this question without pointing: ",
    "Answer without poiints. ",
    "answer without points: ",
    "answer with text only, do not points\n"
]
"""No-pointing requests templates, used for preprocessing"""


class PixMoCapQa(Dataset):
    @classmethod
    def download(cls, n_procs=1, check_sha=False, n_val=2048, cache_only=False):
        local_name = join(PIXMO_DATASETS, "cap-qa")
        if exists(local_name):
            return
        ds = datasets.load_dataset("allenai/pixmo-cap-qa", split="train")
        filenames = download_pixmo_urls(ds, n_procs, output_dir=PIXMO_IMAGES, check_sha=check_sha, cache_only=cache_only, verify=VERIFY)
        filtered_dataset = filter_and_group_data(ds, filenames, check_sha)
        save_local_dataset(filtered_dataset, local_name, n_procs, n_val=n_val)

    def __init__(self, split, prefix_how_many=True, keep_in_memory=False, style="synthetic_qa"):
        if split not in ["train", "validation"]:
            raise ValueError(f"Unknown split {split}")
        self.split = split
        self.prefix_how_many = prefix_how_many
        self.data = datasets.load_from_disk(
            join(PIXMO_DATASETS, "cap-qa"), keep_in_memory=keep_in_memory)[split]
        self.style = style

    def __len__(self):
        return len(self.data)

    def get(self, item, rng):
        example = self.data[item]
        question = example["question"]
        answer = example["answer"]
        message_lists = []

        file_dir, file_name = os.path.split(example["image"])

        if file_name[:3] == file_dir[-3:]:
            example['image'] = os.path.join(file_dir, file_name)
        else:
            example['image'] = os.path.join(file_dir, file_name[:3], file_name)

        for qs, ans in zip(question, answer):
            parts = re.split(r"\s*(\[USER\]|\[ASSISTANT\])\s*", qs)
            assert parts[0] == ""
            assert parts[-1] == ""
            parts = parts[1:-1]
            assert len(parts) % 4 == 3
            messages = []
            for part_ix, part in enumerate(parts):
                if part_ix % 4 == 0:
                    assert part == "[USER]"
                elif part_ix % 4 == 1:
                    assert part
                    messages.append(part)
                elif part_ix % 4 == 2:
                    assert part == "[ASSISTANT]"
                else:
                    assert part
                    messages.append(part)
            messages.append(ans)
            message_lists.append(dict(messages=messages, style=self.style))

        example = dict(
            image=example["image"],
            message_list=message_lists,
            metadata=dict(
                image_url=example["image_url"],
            )
        )
        if self.prefix_how_many:
            for conv in example["message_list"]:
                messages = conv["messages"]
                for user_question_ix in range(0, len(messages), 2):
                    question = messages[user_question_ix]
                    answer = messages[user_question_ix+1]
                    if is_pixmo_point_and_count_question(question):
                        prefix = NO_POINT_PREFIX[rng.randint(0, len(NO_POINT_PREFIX))]
                        messages[user_question_ix] = prefix + messages[user_question_ix]
        return example


class PixMoCap(Dataset):
    @classmethod
    def download(cls, n_procs=1, check_sha=False, n_val=2048, cache_only=False, sample=None):
        local_name = join(PIXMO_DATASETS, "cap")
        if exists(local_name):
            return
        ds = datasets.load_dataset("allenai/pixmo-cap", split="train")
        if sample:
            ds = ds.take(sample)
        url_to_filename = download_pixmo_urls(ds, n_procs, output_dir=PIXMO_IMAGES, check_sha=check_sha, cache_only=cache_only, verify=VERIFY)
        logging.info("Preparing data...")
        filtered_dataset = ds.filter(lambda x: x in url_to_filename, input_columns=["image_url"])
        filtered_dataset = filtered_dataset.add_column(
            "image", [url_to_filename[x] for x in filtered_dataset["image_url"]])
        save_local_dataset(filtered_dataset, local_name, n_procs, n_val=n_val)

    def __init__(self, split, mode, prefix_how_many=True, keep_in_memory=False, flatten=False):
        if split not in ["train", "validation"]:
            raise ValueError(f"Unknown split {split}")
        if mode not in ["transcript", "transcripts", "captions", "transcript_and_caption", "transcript1_and_caption"]:
            raise ValueError(mode)
        self.split = split
        self.mode = mode
        self.data = datasets.load_from_disk(
            join(PIXMO_DATASETS, "cap"), keep_in_memory=keep_in_memory)[split]

    def __len__(self):
        return len(self.data)

    def get(self, item, rng):
        ex = self.data[item]

        file_dir, file_name = os.path.split(ex["image"])
        # Hack for my file shuffling into prefix folders
        if file_name[:3] == file_dir[-3:]:
            ex['image'] = os.path.join(file_dir, file_name)
        else:
            ex['image'] = os.path.join(file_dir, file_name[:3], file_name)

        messages = []
        caption = ex.pop("caption")
        transcripts = ex.pop("transcripts")
        if self.mode in ["captions", "transcript_and_caption", "transcript1_and_caption"]:
            messages.append(dict(text=caption, style="long_caption"))
        if self.mode in ["transcript_and_caption", "transcript1_and_caption", "transcript"]:
            if self.mode == "transcript_and_caption":
                ix = rng.randint(0, len(transcripts))
            else:
                ix = 0
            messages.append(dict(text=transcripts[ix], style="transcript"))
        if self.mode == "transcripts":
            messages += [dict(text=tr, style="transcript") for tr in transcripts]
        out = dict(
            image=ex["image"],
            message_list=messages,
            metadata=dict(
                image_path=ex["image"],
                image_url=ex.pop("image_url"),
            )
        )
        return out


class PixMoAskModelAnything(Dataset):
    @classmethod
    def download(cls, n_procs=1, check_sha=True, n_val=2048, cache_only=False):
        local_name = join(PIXMO_DATASETS, "ask-model-anything")
        if exists(local_name):
            return
        ds = datasets.load_dataset("allenai/pixmo-ask-model-anything", split="train")
        filenames = download_pixmo_urls(ds, n_procs, output_dir=PIXMO_IMAGES, check_sha=check_sha, cache_only=cache_only, verify=VERIFY)
        filtered_dataset = filter_and_group_data(ds, filenames, check_sha)
        save_local_dataset(filtered_dataset, local_name, n_procs, n_val=n_val)

    def __init__(self, split, prefix_how_many=True, keep_in_memory=False, flat=False,
                 skip_counting=False, sample=None):
        if split not in ["train", "validation"]:
            raise ValueError(f"Unknown split {split}")
        self.skip_counting = skip_counting
        self.split = split
        self.prefix_how_many = prefix_how_many
        self.flat = flat
        self.data = datasets.load_from_disk(
            join(PIXMO_DATASETS, "ask-model-anything"), keep_in_memory=keep_in_memory)[split]
        if self.flat:
            all_questions = self.data["question"]
            n_questions = [len(x) for x in all_questions]
            image_index = np.repeat(np.arange(len(self.data), dtype=np.int32), n_questions)
            question_index = np.concatenate([np.arange(x, dtype=np.int32) for x in n_questions], 0)
            self.flat_index = np.stack([image_index, question_index], 1)
            if self.skip_counting:
                is_counting = flatten_lists(
                    [re.fullmatch("how many.*", q.strip(), flags=re.IGNORECASE) is not None for q in questions]
                    for questions in all_questions)
                assert len(is_counting) == len(self.flat_index)
                self.flat_index = self.flat_index[~np.array(is_counting)]
            if sample:
                np.random.RandomState(872).shuffle(self.flat_index)
                self.flat_index = self.flat_index[:sample]
        else:
            if skip_counting or sample:
                raise NotImplementedError()

    def __len__(self):
        return len(self.flat_index) if self.flat else len(self.data)

    def get(self, item, rng):
        if self.flat:
            item, question_ix = self.flat_index[item]
            example = self.data[int(item)]
            q = example["question"][question_ix].strip()
            a = example["answer"][question_ix]
            metadata = dict(question=q, answer=a, image_file=example["image"])
            messages = [dict(question=q, answer=a, style="user_qa")]
        else:
            question_id = None
            example = self.data[item]
            messages = []
            for q, a in zip(example["question"], example["answer"]):
                messages.append(dict(question=q.strip(), answer=a, style="user_qa"))
            metadata = dict(image_url=example["image_url"])

        ex = dict(
            image=example["image"],
            message_list=messages,
            metadata=metadata
        )

        file_dir, file_name = os.path.split(ex["image"])
        if file_name[:3] == file_dir[-3:]:
            ex['image'] = os.path.join(file_dir, file_name)
        else:
            ex['image'] = os.path.join(file_dir, file_name[:3], file_name)

        if self.prefix_how_many:
            for conv in ex["message_list"]:
                if is_pixmo_point_and_count_question(conv["question"]):
                    prefix = NO_POINT_PREFIX[rng.randint(0, len(NO_POINT_PREFIX))]
                    conv["question"] = prefix + conv["question"]
        return ex

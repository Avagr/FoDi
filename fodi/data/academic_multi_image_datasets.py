import logging
import zipfile
from os.path import join, exists
from pathlib import Path
from typing import List
import numpy as np

import datasets
from huggingface_hub import snapshot_download

from fodi.data.dataset import Dataset, DATA_HOME


class BLINK(Dataset):
    """1-4 images per question"""
    NAMES = [
        'Art_Style', 'Functional_Correspondence', 'Multi-view_Reasoning',
        'Relative_Reflectance', 'Visual_Correspondence', 'Counting',
        'IQ_Test', 'Object_Localization', 'Semantic_Correspondence',
        'Visual_Similarity', 'Forensic_Detection', 'Jigsaw',
        'Relative_Depth', 'Spatial_Relation',
    ]

    @classmethod
    def download(cls, n_procs=1):
        for name in cls.NAMES:
            builder = datasets.load_dataset_builder("BLINK-Benchmark/BLINK", name=name)
            builder.download_and_prepare()

    def __init__(self, split: str):
        split = "val" if split == "validation" else split
        all_parts = []
        for name in self.NAMES:
            all_parts.append(datasets.load_dataset("BLINK-Benchmark/BLINK", name=name, split=split,
                                                   keep_in_memory=True))
        self.data = datasets.concatenate_datasets(all_parts)

    def __len__(self):
        return len(self.data)

    def get(self, item, rng):
        ex = self.data[item]

        images = [ex[f"image_{i}"] for i in range(1, 5) if ex[f"image_{i}"] is not None]
        if len(images) > 1:
            style = "mantis_instruct_mc"
        else:
            style = "eval_multiple_choice"

        answer = ex["answer"].replace("(", "").replace(")", "")

        out = dict(
            image=images if len(images) > 1 else images[0],
            question=ex["prompt"],
            answer=answer,
            style=style,
            metadata=dict(
                options=ex["choices"],
                answer_idx=ord(answer) - ord("A"),
                example_id=ex["idx"],
                sub_task=ex["sub_task"],
            )
        )
        return out


class MantisInstruct(Dataset):
    HOME = join(DATA_HOME, "mantis-instruct")
    NAMES = [
        "nlvr2",
        "llava_665k_multi",
        "spot-the-diff",
        "nextqa",
        "star",
    ]
    TRAIN_ONLY = [
        "llava_665k_multi",
        "spot-the-diff",
        "nextqa",
        "star",
    ]
    SPLITS = ["train", "validation"]
    PATH = "TIGER-Lab/Mantis-Instruct"

    @classmethod
    def download(cls, n_procs=1):
        for name in cls.NAMES:
            local_name = join(cls.HOME, name)
            if exists(local_name):
                continue

            # Download our pre-processed data
            datasets.load_dataset_builder(f"allenai/molmo2-mantis-instruct-{name}").download_and_prepare()

            # Download the dataset
            logging.info(f"Downloading Mantis-Instruct, {name} to {local_name}...")
            snapshot_download(
                repo_id=cls.PATH,
                repo_type="dataset",
                revision="main",
                local_dir=cls.HOME,
                local_dir_use_symlinks=False,
                allow_patterns=[f"{name}/*", f"{name}/**"],
            )

            splits = ["train"] if name in cls.TRAIN_ONLY else ["train", "val"]
            for split in splits:
                # Unzip the images and remove the zip file
                zip_path = join(DATA_HOME, "mantis-instruct", name, f"{split}_images.zip")
                extract_dir = join(DATA_HOME, "mantis-instruct", name, f"{split}_images")
                if exists(extract_dir):
                    continue
                logging.info(f"Unzipping Mantis-Instruct, {name} images...")
                Path(extract_dir).mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(zip_path, "r") as zip_ref:
                    zip_ref.extractall(extract_dir)
                Path(zip_path).unlink()

    def __init__(self, name: str, split: str, direct_answer=False, multi_image_only=False, flat=False, sample=None, keep_in_memory=False,
                 max_images=None):
        assert split in self.SPLITS
        self.split = split
        self.direct_answer = direct_answer
        self.style = "mantis_instruct_" + ("da" if direct_answer else "mc")
        self.data = datasets.load_dataset(
            f"allenai/molmo2-mantis-instruct-{name}", keep_in_memory=keep_in_memory
        )[split]
        if multi_image_only:
            self.data = self.data.filter(lambda images: len(images) > 1, input_columns="images")
        if max_images is not None:
            # The preprocessor keeps only the first `max_images` images of a row but all of
            # its questions, which name the image they ask about ("For the image 3, ...")
            self.data = self.data.filter(lambda images: len(images) <= max_images, input_columns="images")
        self.flat = flat
        if flat:
            flattened_data = []
            for item in self.data:
                for i in range(len(item["mc_question"])):
                    flattened_data.append(dict(
                        subset=item["subset"],
                        example_id=f"{item['example_id']}-{i:03d}",
                        images=item["images"],
                        mc_question=item["mc_question"][i],
                        oe_question=item["oe_question"][i],
                        direct_answer=item["direct_answer"][i],
                        choices=item["choices"][i],
                        correct_choice_idx=item["correct_choice_idx"][i],
                    ))
            if sample:
                logging.info(f"Sampling {sample} of {len(flattened_data)} ({100*sample/len(flattened_data)}:0.1f)")
                np.random.RandomState(9123).shuffle(flattened_data)
                flattened_data = flattened_data[:sample]
            self.data = flattened_data
        else:
            assert sample is None

    def __len__(self):
        return len(self.data)

    def shuffle_options(self, options: List[str], answer_idx: int, rng: np.random.RandomState):
        perm = rng.permutation(len(options))
        shuffled_options = [options[i] for i in perm]

        inverse_perm = np.empty_like(perm)
        inverse_perm[perm] = np.arange(len(perm))

        shuffled_answer_idx = int(inverse_perm[answer_idx])
        return shuffled_options, shuffled_answer_idx

    def get(self, item, rng: np.random.RandomState):
        ex = self.data[item]
        images = [join(DATA_HOME, x) for x in ex["images"]]
        if self.flat:
            question = ex["oe_question"] if self.direct_answer else ex["mc_question"]
            out = dict(
                image=images,
                question=question,
                metadata=dict(
                    example_id=ex["example_id"],
                    subset=ex["subset"],
                ),
                style=self.style,
            )
            if self.direct_answer:
                out["answer"] = ex["direct_answer"]
            else:
                out["options"], out["answer_idx"] = self.shuffle_options(
                    ex["choices"], ex["correct_choice_idx"], rng
                )
        else:
            questions = ex["oe_question"] if self.direct_answer else ex["mc_question"]
            messages = []
            for i, question in enumerate(questions):
                if self.direct_answer:
                    messages.append(dict(question=question, answer=ex["direct_answer"][i], style=self.style))
                else:
                    options, answer_idx = self.shuffle_options(
                        ex["choices"][i], ex["correct_choice_idx"][i], rng
                    )
                    messages.append(
                        dict(
                            question=question,
                            options=options,
                            answer_idx=answer_idx,
                            style=self.style,
                        )
                    )
            out = dict(
                image=images,
                message_list=messages,
                metadata=dict(
                    example_id=ex["example_id"],
                    subset=ex["subset"],
                ),
            )

        return out


import json
import logging
import math
import os
import re
import string
import zipfile
from os.path import join, exists
from typing import List
import numpy as np

import datasets
from huggingface_hub import snapshot_download

from fodi.util import flatten_list

from fodi.data.dataset import Dataset, DatasetBase, DATA_HOME, Ai2HfDataset, HfDataset
from fodi.data.dataset_builders.ai2d import Ai2dDatasetBuilder
from fodi.data.dataset_builders.charxiv import build_descriptive_query, build_reasoning_query
from fodi.data.utils import save_local_dataset, maybe_download_and_unzip
from fodi.eval.capability_utils import IMAGE_CAPTION_PROMPT, IMAGE_VIEWS
from fodi.eval.captionqa_utils import gt_index, is_yesno_question, replay_option_permutations


log = logging.getLogger(__name__)


# FIXME all these class should use ACADEMIC_DATASETS
# Switch once we get a break between training runs
if DATA_HOME is not None:
    ACADEMIC_DATASETS = join(DATA_HOME, "academic_datasets")
else:
    ACADEMIC_DATASETS = None


COCO2014_URLS_IMAGES = {
    "val2014": "http://images.cocodataset.org/zips/val2014.zip",
    "train2014": "http://images.cocodataset.org/zips/train2014.zip",
    "test2015": "http://images.cocodataset.org/zips/test2015.zip",
}

COCO2017_URLS_IMAGES = {
    "val2017": "http://images.cocodataset.org/zips/val2017.zip",
    "train2017": "http://images.cocodataset.org/zips/train2017.zip",
    "test2017": "http://images.cocodataset.org/zips/test2017.zip",
}


def _ensure_coco2014_downloaded():
    for name, url in COCO2014_URLS_IMAGES.items():
        maybe_download_and_unzip(join(DATA_HOME, "images", "coco"), url, name)


def _ensure_coco2017_downloaded():
    for name, url in COCO2017_URLS_IMAGES.items():
        maybe_download_and_unzip(join(DATA_HOME, "images", "coco"), url, name)


class TextVqa(Ai2HfDataset):
    IMAGE_HOME = join(DATA_HOME, "text_vqa")
    HF_SOURCE = "allenai/molmo2-text-vqa"
    IMAGE_URLS = {
        "train_images": "https://dl.fbaipublicfiles.com/textvqa/images/train_val_images.zip",
        "test_images": "https://dl.fbaipublicfiles.com/textvqa/images/test_images.zip",
    }

    @classmethod
    def download(cls, n_procs=1):
        for name, url in cls.IMAGE_URLS.items():
            maybe_download_and_unzip(join(cls.IMAGE_HOME, name), url)
        for k in ["train", "validation", "test"]:
            datasets.load_dataset_builder(cls.HF_SOURCE, name=k).download_and_prepare()

    def __init__(self, split: str):
        super().__init__(split, self.HF_SOURCE, "text_vqa")


class OkVqa(Dataset):
    HF_SOURCE = "allenai/molmo2-okvqa"
    SPLITS = ["train", "val", "test"]

    @classmethod
    def download(cls, n_procs=1):
        _ensure_coco2014_downloaded()
        for k in ["train", "val"]:
            datasets.load_dataset_builder(cls.HF_SOURCE, name=k).download_and_prepare()

    def __init__(self, split: str, flatten_annotations=False):
        self.data = datasets.load_dataset(self.HF_SOURCE, split, keep_in_memory=flatten_annotations)["train"]
        self.flatten_annotations = flatten_annotations
        if flatten_annotations:
            self.data = flatten_list([dict(ex, qas=[q]) for q in ex["qas"]] for ex in self.data)

    def __len__(self):
        return len(self.data)

    def get(self, item, rng):
        example = dict(self.data[item])
        message_list = []
        for q in example["qas"]:
            message_list.append(dict(
                question=q["question"],
                answers=[x["raw_answer"] for x in q["answers"]],
                style="okvqa",
            ))
        if self.flatten_annotations:
            metadata = dict(example_id=example["qas"][0]["question_id"])
        else:
            metadata = dict(image_id=example["image_id"])
        return dict(
            image=join(DATA_HOME, example["image"]),
            message_list=message_list,
            metadata=metadata,
        )


def _caption_qa_id_questions(dataset):
    """(image_id, questions) pairs; column access skips decoding the images"""
    if isinstance(dataset, list):  # plain-dict rows from the test fakes
        return [(ex["id"], ex["questions"]) for ex in dataset]
    return list(zip(dataset["id"], dataset["questions"]))


class CaptionQa(HfDataset):
    """CaptionQA caption-utility benchmark (arxiv.org/abs/2511.21025)

    657 images over four domain splits (natural/document/ecommerce/embodiedai),
    each with 12-18 multiple-choice questions. The eval job only generates one
    caption per image; scoring runs offline via scripts/captionqa_score.py,
    where a judge LLM answers every question from the caption alone.

    Everything the scorer needs is embedded in the metadata, including the
    option-shuffle permutations of the official protocol's single shared
    random.Random(0), replayed in the leaderboard's all-split order
    (natural -> document -> ecommerce -> embodiedai). A single-split instance
    therefore loads the questions of the preceding splits to advance the RNG,
    and its permutations match an `--split all` run of the official qa.py, not
    a per-split one (which would reseed).
    """
    PATH = "Borise/CaptionQA"
    SPLITS = ["natural", "document", "ecommerce", "embodiedai"]

    def __init__(self, split: str, keep_in_memory=False):
        assert split in self.SPLITS + ["all"]
        super().__init__(split, keep_in_memory=keep_in_memory)
        self.permutations = self._replay_permutations()

    def _replay_permutations(self):
        own = _caption_qa_id_questions(self.dataset)
        if self.split == "all":  # the HF magic split concatenating all splits in order
            return replay_option_permutations(own)
        id_questions = []
        for split in self.SPLITS:
            if split == self.split:
                id_questions.extend(own)
                break  # later splits cannot affect this split's permutations
            preceding = datasets.load_dataset(self.PATH, split=split, keep_in_memory=False)
            id_questions.extend(_caption_qa_id_questions(preceding))
        permutations = replay_option_permutations(id_questions)
        own_ids = {image_id for image_id, _ in own}
        return {k: v for k, v in permutations.items() if k[0] in own_ids}

    def get(self, item, rng):
        ex = self.dataset[item]
        images = ex["images"]
        message = dict(text="", style="long_caption")
        if len(images) > 1:
            # the official captioner's multi-view prefix (38 embodiedai rows); a
            # message-level question overrides the long_caption prompt template
            message["question"] = (f"You are viewing {len(images)} related images. "
                                   f"Describe every image in detail.")
        questions = []
        for q_idx, q in enumerate(ex["questions"]):
            choices = list(q["choices"])
            questions.append(dict(
                question=q["question"],
                choices=choices,
                answer=q["answer"],
                # None marks questions the official protocol drops before judging
                gt_index=gt_index(choices, q["answer"]),
                category=list(q["category"]),
                source=q.get("source", ""),
                cannot_option=not is_yesno_question(q["question"], choices),
                perm=self.permutations.get((ex["id"], q_idx)),
                n_original_choices=len(choices),
            ))
        return dict(
            image=images[0] if len(images) == 1 else list(images),
            message_list=[message],
            metadata=dict(
                example_id=ex["id"],
                example_index=item,
                domain=ex["domain"],
                n_images=len(images),
                # questions ride through SavePredictions' scalar-only filter as one string
                questions_json=json.dumps(questions, ensure_ascii=False),
            ),
        )


class AOkVqa(Dataset):
    HF_SOURCE = "allenai/molmo2-a-ok-vqa"
    SPLITS = ["train", "val", "test"]

    @classmethod
    def download(cls, n_procs=1):
        _ensure_coco2017_downloaded()
        for k in ["train", "val", "test"]:
            datasets.load_dataset_builder(cls.HF_SOURCE, name=k).download_and_prepare()

    def __init__(self, split: str, direct_answer, flatten=False):
        if split == "validation":
            split = "val"
        self.data = datasets.load_dataset(self.HF_SOURCE, name=split, keep_in_memory=flatten)["train"]
        self.direct_answer = direct_answer
        if flatten:
            self.data = flatten_list([dict(message_list=[msg]) for msg in ex["message_list"]]
                                     for ex in self.data)
        self.split = split
        if self.split in ["validation", "test"] and direct_answer:
            assert flatten
            self.data = [x for x in self.data if not x["difficult_direct_answer"]]

    def __len__(self):
        return len(self.data)

    def get(self, item, rng):
        example = dict(self.data[item])
        metadata = {}
        for k in list(example):
            if k.startswith("metadata/"):
                metadata[k[len("metadata/"):]] = example.pop(k)
        if len(example["message_list"]) == 1:
            metadata["example_id"] = example["message_list"][0]["question_id"]
        example["metadata"] = metadata
        example["image"] = join(DATA_HOME, example["image"])

        messages = []
        for msg in example["message_list"]:
            if self.direct_answer:
                msg = dict(
                    question=msg["question"],
                    answers=msg["direct_answers"],
                    style="a_okvqa_da"
                )
            else:
                msg = dict(
                    question=msg["question"],
                    options=msg["choices"],
                    answer_idx=msg.get("answer_idx"),
                    style="a_okvqa_mc"
                )
            messages.append(msg)
        example["message_list"] = messages
        return example


class DocQa(DatasetBase):
    home = join(DATA_HOME, "docqa")
    SPLITS = ["train", "validation", "test"]

    @classmethod
    def download(cls, n_procs=1):
        for split in cls.SPLITS:
            if split == "validation":
                split = "val"
            if split == "test":
                src = join(cls.home, f"{split}_v1.0.json")
            else:
                src = join(cls.home, f"{split}_v1.0_withQT.json")
            if not exists(src):
                raise ValueError(
                    "DocQa requires manually downloading https://rrc.cvc.uab.es/?ch=17 (Task 1)"
                    f" please download and unzip the data into `{cls.home}`"
                )

    def __init__(self, split):
        assert split in self.SPLITS
        super().__init__(split)

    def load(self):
        split = self.split
        if split == "validation":
            split = "val"
        if self.split == "test":
            src = join(self.home, f"{split}_v1.0.json")
        else:
            src = join(self.home, f"{split}_v1.0_withQT.json")
        log.info(f"Loading docqa data from {src}")
        with open(src) as f:
            data = json.load(f)
        out = []
        for ex in data["data"]:
            assert ex.pop("data_split") == split
            image_path = join(self.home, ex["image"])
            if self.split == "test":
                for k in ["answers", "question_types"]:
                    assert k not in ex
                    ex[k] = [""]
            out.append(dict(
                image=join(self.home, ex["image"]),
                question=ex["question"],
                answers=ex.get("answers"),
                metadata=dict(
                    doc_id=ex["docId"],
                    question_types=ex.get("question_types"),
                    example_id=ex["questionId"],
                ),
            ))
        return out

    def get(self, item, rng):
        return dict(self.data[item], style="doc_qa")


class AI2D(Dataset):
    home = join(ACADEMIC_DATASETS, "academic_datasets", "ai2d")

    @classmethod
    def download(cls, n_procs=1):
        if exists(cls.home):
            return
        Ai2dDatasetBuilder().download_and_prepare()
        all_data = datasets.DatasetDict()
        for split in ["train", "validation", "test"]:
            ds = Ai2dDatasetBuilder().as_dataset(split)
            all_data[split] = ds
        save_local_dataset(all_data, cls.home, n_procs)

    def __init__(self, split, boxes="both", keep_in_memory=False):
        assert split in ["train", "validation", "test"]
        dataset = datasets.load_from_disk(
            self.home, keep_in_memory=keep_in_memory)[split]
        if boxes == "transparent":
            dataset = dataset.filter(lambda x: not x["abc_label"] or x["has_transparent_box"])
        elif boxes == "opaque":
            dataset = dataset.filter(lambda x: not x["abc_label"] or not x["has_transparent_box"])
        elif boxes == "both":
            pass
        else:
            raise NotImplementedError(boxes)
        self.dataset = dataset

        self.split = split
        self.boxes = boxes
        super().__init__()

    def __len__(self):
        return len(self.dataset)

    def get(self, item, rng):
        _ex = dict(self.dataset[item])
        ex = dict(
            image=_ex["image"],
            question=_ex["question"],
            answer_idx=_ex["correct_answer"],
            metadata=dict(
                example_id=_ex["question_id"],
                image_id=_ex["image_id"],
                abc_label=_ex["abc_label"],
                has_transparent_box=_ex["has_transparent_box"]
            ),
        )
        options = _ex["answer_texts"]
        if _ex["abc_label"] and sum(_ex["option_is_abc"]) >= (len(options)-1):
            ex["unlabelled_options"] = [
                opt.upper() if abc else opt
                for opt, abc in zip(options, _ex["option_is_abc"])
            ]
            ex["style"] = "ai2_diagram_no_letter"
        else:
            ex["options"] = options
            ex["style"] = "ai2_diagram"
        return ex


class MMMU(Dataset):
    NAMES = [
        'Accounting', 'Agriculture', 'Architecture_and_Engineering', 'Art', 'Art_Theory',
        'Basic_Medical_Science', 'Biology', 'Chemistry', 'Clinical_Medicine', 'Computer_Science',
        'Design', 'Diagnostics_and_Laboratory_Medicine', 'Economics', 'Electronics', 'Energy_and_Power',
        'Finance', 'Geography', 'History', 'Literature', 'Manage', 'Marketing', 'Materials', 'Math',
        'Mechanical_Engineering', 'Music', 'Pharmacy', 'Physics', 'Psychology', 'Public_Health',
        'Sociology'
    ]

    @classmethod
    def download(cls, n_procs=1):
        for name in cls.NAMES:
            if exists(join(DATA_HOME, "mmmu", name)):
                continue
            builder = datasets.load_dataset_builder("MMMU/MMMU", name=name)
            builder.download_and_prepare()

    def __init__(self, split: str, use_multi_image: bool = False):
        all_parts = []
        for name in self.NAMES:
            all_parts.append(datasets.load_dataset("MMMU/MMMU", name=name, split=split))
        self.data = datasets.concatenate_datasets(all_parts)
        self.use_multi_image = use_multi_image

    def __len__(self):
        return len(self.data)

    def replace_placeholders(self, all_strings: List[str]) -> List[str]:
        replaced = []
        for s in all_strings:
            replaced.append(re.sub(r"<image\s*(\d+)>", r"Image \1", s))

        return replaced

    def get(self, item, rng):
        ex = self.data[item]
        mc = ex["question_type"] == "multiple-choice"
        images = [ex[f"image_{i}"] for i in range(1, 8) if ex[f"image_{i}"] is not None]
        if len(images) > 1 and self.use_multi_image:
            style = "mantis_instruct_mc" if mc else "mantis_instruct_da"
            image = images
        else:
            style = 'a_okvqa_mc' if mc else 'vqa2'
            image = ex["image_1"]
        if self.use_multi_image:
            question = self.replace_placeholders([ex["question"]])[0]
        else:
            question = ex["question"]
        out = dict(
            image=image,
            text=ex["answer"],
            question=question,
            metadata=dict(answer=ex["answer"], example_id=ex["id"], question_type=ex["question_type"]),
            style=style
        )
        if mc:
            options = eval(ex["options"])
            if not self.use_multi_image and sum((re.match("<img='(.*?)'>", opt) is not None) for opt in options) > 1:
                # Following LLaVa, don't use any images if there are multiple images paths
                # I think the rationale is that this means the image are answer-options
                del out["image"]
            elif self.use_multi_image:
                options = self.replace_placeholders(options)
            out["options"] = options
        return out


class RealWorldQa(HfDataset):
    PATH = "xai-org/RealworldQA"

    @classmethod
    def download(cls, n_procs=None):
        datasets.load_dataset_builder(cls.PATH).download_and_prepare()

    def __init__(self, mode="no_mc_instruction", in_memory=False):
        super().__init__("test", in_memory)
        self.mode = mode

    def get(self, item, rng):
        ex = self.dataset[item]
        prompt: str = ex["question"]
        if "Please answer directly with a single word or number." in prompt:
            question_type = "short_answer"
        else:
            assert "Please answer directly with only the letter of the correct option and nothing else." in prompt
            question_type = "multiple_choice"
        out = dict(
            image=ex["image"],
            metadata=dict(answer=ex["answer"], prompt=ex["question"], question_type=question_type),
        )
        if self.mode == "plain":
            out.update(style="none", prompt=prompt)
        else:
            if question_type == "short_answer":
                style = "eval_short_answer"
            else:
                style = "eval_multiple_choice"
            if self.mode == "no_instruction":
                if question_type == "short_answer":
                    prompt = prompt.split("\n")[0]
            else:
                if self.mode != "vqa_style_tag":
                    raise NotImplementedError(self.mode)
            out.update(style=style, question=prompt)
        return out


class CoSyn(Dataset):
    PATH = "allenai/CoSyn-400K"

    @classmethod
    def download(cls, n_procs=None):
        for config_name in ['chart', 'chemical', 'circuit', 'diagram', 'document', 'graphic',
                            'math', 'music', 'nutrition', 'table']:
            datasets.load_dataset_builder(cls.PATH, config_name).download_and_prepare()

    def __init__(self, doc_type: str, split: str, use_exp=True, keep_in_memory=False):
        self.doc_type = doc_type
        self.use_exp = use_exp
        self.split = split
        self.dataset = datasets.load_dataset(
            self.PATH, doc_type, split=split, keep_in_memory=keep_in_memory)

    def __len__(self):
        return len(self.dataset)

    def get(self, item, rng):
        style = f"cosyn_{self.doc_type}"
        example = self.dataset[int(item)]
        qeas = example["qa_pairs"]
        if self.use_exp:
            style += "_exp"
            message_list = [
                dict(question=q, explanation=e, answer=a, style=style) for q, e, a in
                zip(qeas["question"], qeas["explanation"], qeas["answer"])
            ]
        else:
            message_list = [
                dict(question=q, answer=a, style=style) for q, a in
                zip(qeas["question"], qeas["answer"])
            ]
        return dict(
            image=example["image"],
            message_list=message_list,
            metadata=dict(
                image_id=example["id"]
            )
        )


class ChartQa(HfDataset):
    """
    ChartQA dataset from HuggingFace M4 project. Can be weighted to balanced human/synthetic data
    """
    PATH = "HuggingFaceM4/ChartQA"

    def __init__(self, split: str, parts="both", weighted=False, keep_in_memory=False):
        assert split in ["train", "validation", "test"]
        assert parts in ["human", "augmented", "both"]

        if split == "validation":
            split = "val"
        self.updated_split = split
        self.weighted = weighted
        self.parts = parts
        super().__init__(split, keep_in_memory=keep_in_memory)
        if self.parts != "both":
            # Filter out either human or aug datasets
            to_keep = 0 if (self.parts == "human") else 1
            self.dataset = self.dataset.filter(
                lambda x: x == to_keep,
                input_columns=["human_or_machine"]
            )

    def get(self, item, rng):
        ex = self.dataset[item]
        ex = dict(
            image=ex["image"],
            question=ex["query"],
            answers=ex["label"],
            style="chart_qa",
            metadata=dict(
                is_human=ex['human_or_machine'] == 0,
            )
        )
        if self.weighted:
            is_human = ex["metadata"]["is_human"]
            # Weight to balanced human/augmented sets
            if is_human:
                w = 2*20901/(20901+7398)
            else:
                w = 2*7398/(20901+7398)
            ex["weight"] = w
        return ex


class CharXiv(HfDataset):
    """CharXiv chart understanding benchmark (https://charxiv.github.io/)

    Each figure has 4 descriptive questions (built from 19 templates) and one reasoning
    question, all constructed with the official CharXiv prompt templates. Note that the
    answers of the test split are withheld by the authors, so metrics are only
    meaningful on the validation split.
    """
    PATH = "princeton-nlp/CharXiv"
    QUESTIONS_PER_FIGURE = 4

    def __init__(self, split: str, mode: str = "reasoning", keep_in_memory=False):
        assert split in ["validation", "test"]
        assert mode in ["descriptive", "reasoning"]
        self.mode = mode
        super().__init__(split, keep_in_memory=keep_in_memory)

    def __len__(self):
        if self.mode == "descriptive":
            return len(self.dataset) * self.QUESTIONS_PER_FIGURE
        return len(self.dataset)

    def get(self, item, rng):
        if self.mode == "descriptive":
            ex = self.dataset[item // self.QUESTIONS_PER_FIGURE]
            q_ix = item % self.QUESTIONS_PER_FIGURE
        else:
            ex = self.dataset[item]
        figure_id = ex["figure_path"].split("/")[-1].split(".")[0]
        if self.mode == "descriptive":
            qid = int(ex[f"descriptive_q{q_ix + 1}"])
            question = build_descriptive_query(
                qid, ex["subplot_row"], ex["subplot_col"], ex["subplot_loc"])
            metadata = dict(
                example_id=f"{figure_id}_{q_ix}",
                answer=ex[f"descriptive_a{q_ix + 1}"],
                charxiv_qid=qid,
            )
        else:
            question = build_reasoning_query(
                ex["reasoning_q"], int(ex["reasoning_a_type"]), ex["reasoning_a"])
            metadata = dict(
                example_id=figure_id,
                answer=ex["reasoning_a"],
                charxiv_inst_category=int(ex["reasoning_a_type"]),
                raw_question=ex["reasoning_q"],
            )
        metadata["category"] = ex["category"]
        return dict(
            image=ex["image"],
            question=question,
            style="eval_short_answer",
            metadata=metadata,
        )


class CVBench(HfDataset):
    """CV-Bench (https://arxiv.org/abs/2406.16860): 2,638 multiple-choice questions, object
    counting and spatial relations on ADE20K and COCO images (2D) and depth order and relative
    distance on Omni3D images (3D); the official score averages over the three image sources
    """
    PATH = "nyu-visionx/CV-Bench"

    def __init__(self, split: str = "test", keep_in_memory=False):
        assert split == "test"
        super().__init__(split, keep_in_memory=keep_in_memory)

    def get(self, item, rng):
        ex = self.dataset[item]
        return dict(
            image=ex["image"],
            question=ex["question"],
            options=list(ex["choices"]),
            answer_idx=string.ascii_uppercase.index(ex["answer"].strip("()")),
            style="eval_multiple_choice",
            metadata=dict(example_id=ex["idx"], source=ex["source"], task=ex["task"]),
        )


class CAPability(Dataset):
    """CAPability (https://arxiv.org/abs/2502.14914), its nine image views: one detailed
    caption per image under the official prompt, judged offline against the one fact annotated
    for the image in its view (an object, its count or colour, a spatial relation, the scene,
    the camera angle, an OCR string, the style, a character's name) by
    scripts/llm_judge_everything.py (fodi/eval/capability_utils.py). The video views are not
    wired.

    Read from the files of the HF repo: `annotations/<view>.jsonl` and `data/<view>.zip`,
    which holds `<view>/<file_id>.<ext>` and is extracted into `data/`, so a row's `file_path`
    (`data/OCR/OCR_0.jpg`) resolves against `SRC_DIR`.
    """
    HF_REPO = "lntzm/CAPability"
    SRC_DIR = join(DATA_HOME, "capability")

    @classmethod
    def download(cls, n_procs=1):
        # A view is complete once its images are extracted and its zip removed, so an
        # interrupted extraction is redone
        missing = [view for view in IMAGE_VIEWS
                   if not exists(join(cls.SRC_DIR, "data", view))
                   or exists(join(cls.SRC_DIR, "data", f"{view}.zip"))]
        if not missing:
            return
        snapshot_download(
            repo_id=cls.HF_REPO, repo_type="dataset", local_dir=cls.SRC_DIR, max_workers=n_procs,
            allow_patterns=[f"annotations/{view}.jsonl" for view in missing]
                           + [f"data/{view}.zip" for view in missing])
        for view in missing:
            zip_path = join(cls.SRC_DIR, "data", f"{view}.zip")
            log.info(f"Extracting {zip_path}")
            with zipfile.ZipFile(zip_path) as zip_ref:
                zip_ref.extractall(join(cls.SRC_DIR, "data"))
            os.remove(zip_path)

    def __init__(self, split: str = "test", subsample: int = None):
        """`subsample`: keep one in this many images of every view (a fixed seeded draw per
        view, rounded up), so the views keep their shares and every model sees the same images"""
        assert split == "test"
        if subsample is not None and subsample < 1:
            raise ValueError(f"subsample must be at least 1, got {subsample}")
        rng = np.random.RandomState(14914)
        self.data = []
        for view in IMAGE_VIEWS:
            with open(join(self.SRC_DIR, "annotations", f"{view}.jsonl"), encoding="utf-8") as f:
                rows = [json.loads(line) for line in f if line.strip()]
            for row in rows:
                if row["task"] != view or row["data_type"] != "image":
                    raise ValueError(
                        f"CAPability {view} annotation {row['file_id']} is tagged "
                        f"{row['task']}/{row['data_type']}")
            if subsample is not None:
                kept = sorted(rng.choice(len(rows), math.ceil(len(rows) / subsample), replace=False))
                rows = [rows[i] for i in kept]
            self.data += rows

    def __len__(self):
        return len(self.data)

    def get(self, item, rng):
        row = self.data[item]
        return dict(
            image=join(self.SRC_DIR, row["file_path"]),
            question=IMAGE_CAPTION_PROMPT,
            style="long_caption",
            metadata=dict(
                example_id=row["file_id"],
                view=row["task"],
                # A string; object_number and object_color hold a one-item JSON object, which
                # the judge decodes (predictions.json keeps only scalar metadata)
                annotation=row["annotation"],
            ),
        )

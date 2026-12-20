import inspect
import itertools
import re

from fodi.data.academic_image_datasets import TextVqa, DocQa, AI2D, OkVqa, MMMU, CoSyn, RealWorldQa, \
    ChartQa, AOkVqa, CaptionQa, CharXiv, CVBench, CAPability
from fodi.data.academic_multi_image_datasets import BLINK, MantisInstruct
from fodi.data.dataset import Dataset
from fodi.data.pixmo_datasets import PixMoCapQa, PixMoCap, PixMoAskModelAnything
from fodi.data.text_datasets import Tulu4Filtered


def get_dataset_by_name(dataset_name, split) -> Dataset:
    if dataset_name == "caption_qa":
        if split in ("validation", "test"):  # the default eval split names; the benchmark splits are domains
            split = "all"
        return CaptionQa(split)
    if dataset_name == "text_vqa":
        return TextVqa(split)
    if dataset_name == "doc_qa":
        return DocQa(split)
    if dataset_name == "ai2_diagram_v2_mix_transparent":
        return AI2D(split=split, boxes="both")
    if dataset_name == "okvqa":
        return OkVqa(split, flatten_annotations=True)
    if dataset_name == "a_okvqa_da":
        return AOkVqa(split=split, direct_answer=True)
    if dataset_name in ["mmmu_test"]:
        return MMMU(split)
    if dataset_name == "chart_qa_weighted":
        return ChartQa(split, weighted=True)
    if dataset_name == "charxiv_descriptive":
        return CharXiv(split, mode="descriptive")
    if dataset_name == "charxiv_reasoning":
        return CharXiv(split, mode="reasoning")
    if dataset_name == "cv_bench":
        return CVBench(split)
    match = re.fullmatch(r"capability(?:_1in(\d+))?", dataset_name)
    if match:
        # `capability_1in<k>`: one in k images of every view, for faster evaluation
        return CAPability(split, subsample=int(match.group(1)) if match.group(1) else None)
    if dataset_name == "real_world_qa_no_instruction":
        assert split == "test"
        return RealWorldQa("no_instruction")
    if dataset_name == "tulu4":
        return Tulu4Filtered(split=split)

    # Multi-Image data
    if dataset_name == "blink":
        return BLINK(split)
    if dataset_name.startswith("mantis_instruct"):
        # `_max<N>` keeps rows with at most N images, e.g. `..._multi_only_max2`
        max_images = None
        match = re.search(r"_max(\d+)$", dataset_name)
        if match:
            max_images = int(match.group(1))
            dataset_name = dataset_name[:match.start()]
        direct_answer = "_da" in dataset_name
        multi_image_only = "_multi_only" in dataset_name
        flat = "_flat" in dataset_name
        name = dataset_name.replace("_da", "").replace("_flat", "").replace("_multi_only", "")[len("mantis_instruct_"):]
        return MantisInstruct(name, split, direct_answer=direct_answer, multi_image_only=multi_image_only, flat=flat,
                              max_images=max_images)


    # Cosyn data
    doc_types = [
        "chart", "chemical", "circuit", "diagram",
        "document", "graphic", "math", "music",
        "nutrition", "table"
    ]
    cosyn_dataset_names = [f"cosyn_{doc_type}{suffix}" for doc_type, suffix in
                           itertools.product(doc_types, ["", "_exp"])]
    if dataset_name in cosyn_dataset_names:
        doc_type = dataset_name.split("_")[1]
        return CoSyn(doc_type, split=split, use_exp=dataset_name.endswith("_exp"))

    # PixMo Data
    if dataset_name in ["pixmo_cap"]:
        return PixMoCap(split, mode="captions")
    elif dataset_name in ["pixmo_cap_qa"]:
        return PixMoCapQa(split=split)
    elif dataset_name in ["pixmo_ask_model_anything"]:
        return PixMoAskModelAnything(split=split)

    raise NotImplementedError(f"Dataset {dataset_name} not found")


def get_all_dataset_classes():
    """Get all dataset classes"""
    return [x for x in globals().values() if (inspect.isclass(x) and issubclass(x, Dataset))]


def get_dataset_class_by_name(dataset_name):
    """Get the class of the named dataset"""
    # We need to call `download` before initialization, so we do a bit of
    # monkey-patching so we can call `get_dataset_by_name` to get the correct class without actually
    # calling the dataset __init__ method
    if dataset_name in ["real_world_qa_no_instruction", "cv_bench"]:
        split = "test"
    else:
        split = "train"
    dataset_classes = get_all_dataset_classes()
    originals = {cls: cls.__init__ for cls in dataset_classes}
    try:
        for cls in dataset_classes:
            cls.__init__ = lambda *a, **kw: None
        dataset = get_dataset_by_name(dataset_name, split)
        return type(dataset)
    finally:
        for cls, init in originals.items():
            cls.__init__ = init

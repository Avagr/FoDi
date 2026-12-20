"""The download hooks and scripts/download_datasets.py, without the network"""
import io
import sys
from types import SimpleNamespace

import datasets
import PIL.Image
import pytest

from fodi.data.dataset_builders import download_urls
from fodi.data.get_dataset import get_dataset_class_by_name
from fodi.data.text_datasets import Tulu4Filtered
from scripts import download_datasets as script


def test_pixmo_images_download_into_a_fresh_directory(tmp_path, monkeypatch):
    buffer = io.BytesIO()
    PIL.Image.new("RGB", (4, 4)).save(buffer, format="PNG")
    png = buffer.getvalue()

    def get(url):
        def raise_for_status():
            if "missing" in url:
                raise ValueError("404")
        return SimpleNamespace(status_code=200, content=png, raise_for_status=raise_for_status)

    monkeypatch.setattr(download_urls, "client", SimpleNamespace(get=get))
    monkeypatch.setattr(download_urls, "init_worker", lambda: None)
    found_url, missing_url = "https://example.com/a.png", "https://example.com/missing.png"
    out = tmp_path / "pixmo_images"
    found = download_urls.download_pixmo_urls(
        datasets.Dataset.from_dict({"image_url": [found_url, missing_url]}), 1, check_sha=False, output_dir=str(out))

    # Every file lies in the bucket of the first three characters of its hash
    image_id = download_urls.compute_hash(found_url)
    assert found == {found_url: str(out / image_id[:3] / image_id)}
    assert (out / image_id[:3] / image_id).read_bytes() == png
    # A failed download leaves its error in its bucket, so it is not tried again
    missing_id = download_urls.compute_hash(missing_url)
    assert (out / missing_id[:3] / missing_id).read_text() == "404"


def test_tulu4_downloads_its_hub_dataset(monkeypatch):
    prepared = []
    monkeypatch.setattr(datasets, "load_dataset_builder", lambda path: SimpleNamespace(
        download_and_prepare=lambda: prepared.append(path)))
    Tulu4Filtered.download(n_procs=4)
    assert prepared == ["allenai/molmo2-tulu4-classified"]


def test_every_dataset_of_the_groups_resolves():
    classes = {name: get_dataset_class_by_name(name).__name__ for name in script.DATASET_GROUPS["all"]}
    assert classes == {
        "pixmo_cap": "PixMoCap", "pixmo_cap_qa": "PixMoCapQa", "pixmo_ask_model_anything": "PixMoAskModelAnything",
        "tulu4": "Tulu4Filtered", "a_okvqa_da": "AOkVqa", "okvqa": "OkVqa",
        "ai2_diagram_v2_mix_transparent": "AI2D", "text_vqa": "TextVqa", "cosyn_document": "CoSyn",
        "mantis_instruct_llava_665k_multi_multi_only_max2": "MantisInstruct", "cosyn_chart_exp": "CoSyn",
        "chart_qa_weighted": "ChartQa", "doc_qa": "DocQa", "charxiv_reasoning": "CharXiv",
        "charxiv_descriptive": "CharXiv", "capability": "CAPability", "real_world_qa_no_instruction": "RealWorldQa",
        "mmmu_test": "MMMU", "blink": "BLINK", "cv_bench": "CVBench", "caption_qa": "CaptionQa",
    }
    assert len(script.TRAIN_DATASETS) == 13 and len(script.EVAL_DATASETS) == 9


def run_script(monkeypatch, *names):
    downloaded = []
    monkeypatch.setattr(script, "prepare_cli_environment", lambda: None)
    monkeypatch.setattr(script, "download_datasets",
                        lambda classes, n_procs: downloaded.extend(cls.__name__ for cls in classes) or 0)
    monkeypatch.setattr(sys, "argv", ["download_datasets.py", *names])
    assert script.main() == 0
    return downloaded


def test_groups_names_and_class_names_select_the_classes_once(monkeypatch):
    assert run_script(monkeypatch, "eval", "tulu4", "pixmocap", "cv_bench") == [
        "CharXiv", "CAPability", "AI2D", "RealWorldQa", "MMMU", "BLINK", "CVBench", "CaptionQa",
        "Tulu4Filtered", "PixMoCap"]
    assert len(run_script(monkeypatch, "all")) == 19


@pytest.mark.parametrize("name", ["pixmo_points_train", "video_tracking", "not_a_dataset"])
def test_an_unknown_name_fails_with_its_message(monkeypatch, name):
    with pytest.raises(ValueError, match=f"No dataset or dataset class found with name {name}"):
        run_script(monkeypatch, "text_vqa", name)


def test_the_groups_are_those_of_the_launch_scripts():
    from launch_scripts.eval_molmo2 import MAIN_EVAL_TASKS
    from launch_scripts.sft import MIXTURES
    assert script.TRAIN_DATASETS == [name for _, group in MIXTURES["v5"].values() for name in group]
    assert script.EVAL_DATASETS == [task.split(":")[0] for task in MAIN_EVAL_TASKS]

"""Mantis-Instruct name flags, in particular `_max<N>`: rows with more images than the
model keeps lose those images but not the questions about them. Fake hub rows, no data."""
import datasets
import pytest

from fodi.data import academic_multi_image_datasets
from fodi.data.academic_multi_image_datasets import MantisInstruct
from fodi.data.get_dataset import get_dataset_by_name, get_dataset_class_by_name


def patch_hub(monkeypatch):
    rows = [dict(example_id=f"ex{n}", subset="llava_665k_merged",
                 images=[f"image_{i}.jpg" for i in range(n)]) for n in [1, 2, 3, 4, 2]]

    def fake_load_dataset(path, keep_in_memory=False):
        assert path == "allenai/molmo2-mantis-instruct-llava_665k_multi"
        return datasets.DatasetDict(train=datasets.Dataset.from_list(rows))
    monkeypatch.setattr(academic_multi_image_datasets.datasets, "load_dataset", fake_load_dataset)


@pytest.mark.parametrize("name,n_images,direct_answer", [
    ("mantis_instruct_llava_665k_multi_multi_only", [2, 3, 4, 2], False),
    ("mantis_instruct_llava_665k_multi_multi_only_max2", [2, 2], False),
    ("mantis_instruct_llava_665k_multi_da_max3", [1, 2, 3, 2], True),
])
def test_image_count_filters(monkeypatch, name, n_images, direct_answer):
    patch_hub(monkeypatch)
    dataset = get_dataset_by_name(name, "train")
    assert isinstance(dataset, MantisInstruct)
    assert [len(images) for images in dataset.data["images"]] == n_images
    assert dataset.direct_answer == direct_answer


def test_max_images_name_resolves_without_loading():
    # The download script and the launch tests look classes up by name
    assert get_dataset_class_by_name("mantis_instruct_llava_665k_multi_multi_only_max2") is MantisInstruct

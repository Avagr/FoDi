import pytest

from fodi.data.get_dataset import get_dataset_by_name, get_dataset_class_by_name


@pytest.mark.parametrize("name", ["pixmo_points_train", "vg150", "mvbench", "chart_qa", "not_a_dataset"])
def test_names_outside_the_release_are_refused(name):
    with pytest.raises(NotImplementedError, match=f"Dataset {name} not found"):
        get_dataset_by_name(name, "train")
    with pytest.raises(NotImplementedError, match=f"Dataset {name} not found"):
        get_dataset_class_by_name(name)

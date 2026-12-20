"""Saved configs hold every setting of the research code: loading drops the ones this
release has no code for and refuses the values it cannot honour"""
import copy
import subprocess
import sys
from pathlib import Path

import pytest
from omegaconf import OmegaConf
from omegaconf.errors import ConfigKeyError

from fodi.config import ANY_VALUE, REMOVED_DIFFUSION_SETTINGS
from fodi.models.molmo2.molmo2 import REMOVED_MODEL_SETTINGS, Molmo2Config
from fodi.models.molmo2.molmo2_preprocessor import REMOVED_PREPROCESSOR_SETTINGS
from fodi.nn.image_vit import REMOVED_VIT_SETTINGS
from fodi.nn.llm import REMOVED_LLM_SETTINGS
from fodi.nn.vision_backbone import REMOVED_VISION_BACKBONE_SETTINGS
from fodi.preprocessing.data_formatter import REMOVED_FORMATTER_SETTINGS
from fodi.preprocessing.multicrop_preprocessor import REMOVED_MULTI_CROP_SETTINGS
from fodi.preprocessing.text_preprocessor import REMOVED_TEXT_PREPROCESSOR_SETTINGS

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
PAPER_CONFIGS = ["model_4b.yaml", "model_8b.yaml"]

REMOVED = {
    "": REMOVED_MODEL_SETTINGS,
    "data_formatter": REMOVED_FORMATTER_SETTINGS,
    "llm": REMOVED_LLM_SETTINGS,
    "vision_backbone": REMOVED_VISION_BACKBONE_SETTINGS,
    "vision_backbone.vit": REMOVED_VIT_SETTINGS,
    "mm_preprocessor": {**REMOVED_PREPROCESSOR_SETTINGS, **REMOVED_TEXT_PREPROCESSOR_SETTINGS},
    "mm_preprocessor.image": REMOVED_MULTI_CROP_SETTINGS,
    "mm_preprocessor.diffusion_config": REMOVED_DIFFUSION_SETTINGS,
}
"""Section of the model config -> the settings that loading removes from it"""

# For every removed setting with a single supported value, a value of the research code
# that needs the code this release does not have
UNSUPPORTED_VALUES = {
    "llm.block_type": "moe",
    "llm.layer_norm_type": "default",
    "llm.activation_type": "gelu",
    "llm.rope": False,
    "llm.rope_type": "llama3",
    "llm.attention_type": "flash",
    "llm.full_attention_layers": [0],
    "llm.norm_after": True,
    "llm.can_predict_extra_tokens": True,
    "llm.init_fn": "mitchell",
    "vision_backbone.image_pooling_2d": "attention",
    "vision_backbone.image_projector": "linear",
    "vision_backbone.image_padding_embed": "pad_embed",
    "vision_backbone.use_deepstack": True,
    "vision_backbone.vit.image_model_type": "openai",
    "vision_backbone.vit.attention_type": "direct",
    "vision_backbone.vit.resize_mode": "default",
    "vision_backbone.vit.normalize": "openai",
    "mm_preprocessor.token_labeller_type": "pos",
    "mm_preprocessor.image.crop_mode": "resize",
    "mm_preprocessor.diffusion_config.token_shift": True,
    "mm_preprocessor.diffusion_config.training_mode": "ar_diffusion",
    "mm_preprocessor.diffusion_config.feedback": {"capture": True},
}


def paper_model(name="model_8b.yaml") -> dict:
    """The model section of a config of the paper's runs, as the research code saved it"""
    return OmegaConf.to_container(OmegaConf.load(FIXTURES / name))["model"]


def section_of(model: dict, section: str) -> dict:
    for part in section.split(".") if section else []:
        model = model[part]
    return model


def without_removed(settings: dict, section: str = "") -> dict:
    """`settings`, a section of a model config of the research code, without the settings
    that loading removes from it and from the sections it holds"""
    settings = copy.deepcopy(settings)
    prefix = section + "." if section else ""
    for path, removed in REMOVED.items():
        if path != section and not path.startswith(prefix):
            continue
        inner = section_of(settings, path[len(prefix):])
        if inner is not None:
            for key in removed:
                del inner[key]
    return settings


def load(model: dict, tmp_path) -> Molmo2Config:
    path = tmp_path / "config.yaml"
    OmegaConf.save(OmegaConf.create({"model": model}), path)
    return Molmo2Config.load(str(path), key="model", validate_paths=False)


def written(config: Molmo2Config, tmp_path) -> dict:
    """The model config as this release writes it to a config file"""
    path = tmp_path / "written.yaml"
    config.save(path)
    return OmegaConf.to_container(OmegaConf.load(path))


@pytest.mark.parametrize("name", PAPER_CONFIGS)
def test_a_config_of_the_paper_loads_as_itself_without_the_removed_settings(name, tmp_path):
    saved = paper_model(name)
    expected = without_removed(saved)  # every removed setting is in the paper's configs

    config = load(saved, tmp_path)
    assert written(config, tmp_path) == expected
    # What this release writes loads back: nothing but saved configs needs the removed settings
    assert load(expected, tmp_path) == config


def test_every_setting_with_one_supported_value_has_an_unsupported_one_to_refuse():
    with_one_value = {f"{section}.{key}" for section, removed in REMOVED.items()
                      for key, supported in removed.items() if supported is not ANY_VALUE}
    assert set(UNSUPPORTED_VALUES) == with_one_value


@pytest.mark.parametrize("setting, value", UNSUPPORTED_VALUES.items())
def test_a_value_this_release_has_no_code_for_is_refused(setting, value, tmp_path):
    section, key = setting.rsplit(".", 1)
    saved = paper_model()
    assert section_of(saved, section)[key] == REMOVED[section][key]
    section_of(saved, section)[key] = value
    with pytest.raises(NotImplementedError, match=rf"{key}=.* is not part of this release"):
        load(saved, tmp_path)


def test_a_setting_that_never_reached_the_image_path_is_dropped_whatever_it_holds(tmp_path):
    saved = paper_model()
    config = load(saved, tmp_path)
    for section, removed in REMOVED.items():
        for key, supported in removed.items():
            if supported is ANY_VALUE:
                section_of(saved, section)[key] = {"anything": [1, "else"]}
    assert load(saved, tmp_path) == config


def test_a_setting_of_neither_code_is_still_rejected(tmp_path):
    saved = paper_model()
    saved["llm"]["rope_scaling"] = 2.0
    with pytest.raises(ConfigKeyError, match="rope_scaling"):
        load(saved, tmp_path)


def test_a_config_from_before_the_video_block_loads(tmp_path):
    """Older configs of the research code hold the video settings next to the text ones"""
    saved = paper_model()
    preprocessor = saved["mm_preprocessor"]
    saved["mm_preprocessor"] = dict(
        {key: preprocessor[key] for key in [
            "image", "max_answer_len", "last_message_loss_only", "max_text_tokens", "loss_token_weighting"]},
        **{key: value for key, value in preprocessor["video"].items() if key != "per_frame_special_token"},
        max_crops=1, periodic_high_res_frame=None, image_padding_mask=False,
        query_based_resolution_selection=False)

    loaded, reference = load(saved, tmp_path), load(paper_model(), tmp_path)
    assert loaded.mm_preprocessor.diffusion_config is None
    reference.mm_preprocessor.diffusion_config = None
    assert loaded == reference


def test_no_video_library_is_imported():
    code = ("import sys, fodi.models.molmo2.molmo2_preprocessor, fodi.data.data_loader, fodi.data.get_dataset; "
            "print(sorted({'decord', 'av', 'torchcodec', 'cv2', 'spacy'} & set(sys.modules)))")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                            cwd=Path(__file__).resolve().parents[2])
    assert result.stdout.strip().splitlines()[-1] == "[]"

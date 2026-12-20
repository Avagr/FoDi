"""Launch-script glue of launch_scripts/sft.py: the mixture, the shared default noiser, the
DiffusionConfig override shorthand and the command lines of the slurm launchers (no data,
tokenizer or GPU needed)"""
import sys

import pytest
from omegaconf import OmegaConf
from omegaconf.errors import ConfigAttributeError

import launch_scripts.sft as sft
from launch_scripts.sft import MIXTURES, expand_diffusion_override, get_training_mixture
from fodi.config import DiffusionConfig
from fodi.data.get_dataset import get_dataset_class_by_name
from fodi.models.molmo2.molmo2 import Molmo2Config
from fodi.preprocessing.text_preprocessor import TextPreprocessorConfig


def _config(noise_type="complementary"):
    return DiffusionConfig(
        block_size=8, noise_lower_bound=0.3, noise_upper_bound=0.8,
        noise_type=noise_type, num_noised_repetitions=2)


@pytest.mark.parametrize("name", sorted(MIXTURES))
def test_mixtures_carry_no_noise_tags(name):
    mixture = get_training_mixture(name)
    assert [group.name for group in mixture] == list(MIXTURES[name])
    assert [group.rate for group in mixture] == [share for share, _ in MIXTURES[name].values()]
    assert sum(group.rate for group in mixture) == pytest.approx(1.0)
    for group in mixture:
        _, expected = MIXTURES[name][group.name]
        assert [task.dataset_name for task in group.datasets] == list(expected)
        assert [task.sampling_rate for task in group.datasets] == list(expected.values())
        # Every dataset uses the run's --noise_type
        assert all(task.noise_type is None for task in group.datasets)


def test_only_the_v5_mixture_exists():
    assert sorted(MIXTURES) == ["v5"]
    for name in ["v4", "molmo2", "tulu4,okvqa"]:
        with pytest.raises(NotImplementedError, match="not part of this release"):
            get_training_mixture(name)


@pytest.mark.parametrize("name", sorted(MIXTURES))
def test_every_mixture_dataset_resolves(name):
    # The data loader looks the names up after the model is built, so a name without a
    # branch in `get_dataset_by_name` only fails minutes into a job
    for group in get_training_mixture(name):
        for task in group.datasets:
            get_dataset_class_by_name(task.dataset_name)


def test_expand_diffusion_override():
    assert expand_diffusion_override("diffusion.visual_amplification=2") == \
        "model.mm_preprocessor.diffusion_config.visual_amplification=2"
    assert expand_diffusion_override("optimizer.llm_learning_rate=2e-5") == \
        "optimizer.llm_learning_rate=2e-5"


def test_diffusion_overrides_reach_the_attached_config():
    # sft.py attaches the DiffusionConfig before the dotlist merge, so any field is
    # reachable and `__post_init__` re-validates the merged values on to_object
    conf = OmegaConf.create(TextPreprocessorConfig(diffusion_config=_config()))
    conf.merge_with_dotlist([
        "diffusion_config.visual_amplification=2", "diffusion_config.visual_max_multiplier=4"])
    cfg = OmegaConf.to_object(conf)
    assert cfg.diffusion_config.visual_amplification == 2
    assert cfg.diffusion_config.visual_max_multiplier == 4
    assert cfg.diffusion_config.noise_type == "complementary"

    conf.merge_with_dotlist(["diffusion_config.visual_max_multiplier=0.5"])
    with pytest.raises(ValueError, match="visual_max_multiplier"):
        OmegaConf.to_object(conf)


def _run_main(monkeypatch, argv):
    """Run sft.main() without a checkpoint, process group or trainer; returns what
    run_trainer would have received"""
    captured = {}
    monkeypatch.setattr(sft, "prepare_torchrun_environment", lambda: None)
    monkeypatch.setattr(sft, "select_checkpoint", lambda path: path)
    monkeypatch.setattr(sft, "get_model", lambda checkpoint: Molmo2Config())
    monkeypatch.setattr(
        sft, "run_trainer",
        lambda conf, diffusion_cfg=None: captured.update(conf=conf, diffusion_cfg=diffusion_cfg))
    monkeypatch.setenv("WANDB_PROJECT", "project")
    monkeypatch.setenv("WANDB_ENTITY", "entity")
    monkeypatch.setattr(sys, "argv", ["sft.py", "ckpt", *argv, "--save_folder=/tmp/run"])
    sft.main()
    return captured["conf"], captured["diffusion_cfg"]


def test_main_shares_one_noiser(monkeypatch):
    conf, diffusion_cfg = _run_main(monkeypatch, ["v5"])
    assert conf.model.mm_preprocessor.diffusion_config is diffusion_cfg
    assert diffusion_cfg.noise_type == "complementary"
    assert diffusion_cfg.num_noised_repetitions == 2
    assert all(task.noise_type is None
               for group in conf.data.kwargs_mixture for task in group.datasets)
    assert conf.initial_model_checkpoint == "ckpt"


def _tags(conf):
    return {task.dataset_name: task.noise_type
            for group in conf.data.kwargs_mixture for task in group.datasets if task.noise_type}


@pytest.mark.parametrize("label_sources, batch_size, extra", [
    ("visual_loss", 8, []),  # scripts/slurm/fodi.sh
    ("visual_loss_8b", 4, ["--stop_at=500"]),  # scripts/slurm/fodi_8b.sh
])
def test_main_takes_the_command_line_of_the_slurm_launchers(monkeypatch, label_sources, batch_size, extra):
    conf, diffusion_cfg = _run_main(monkeypatch, [
        "v5", "--wandb.name=run", "--wandb.project=project", "--wandb.entity=entity",
        "--max_duration=1000", "--noise_type=mix[visual:0.75,complementary:0.25]",
        "--diffusion.visual_amplification=3", f"--label_sources={label_sources}",
        f"--device_batch_size={batch_size}", "--diffusion.attention_bias_type=flex",
        "--diffusion.visual_independent_copies=true", *extra])
    assert conf.wandb.name == "run" and conf.wandb.project == "project"
    assert conf.save_folder == "/tmp/run"
    assert conf.max_duration == 1000
    assert conf.stop_at == (500 if extra else 1000)
    assert conf.device_train_microbatch_size == batch_size
    assert conf.data.label_sources == [label_sources]
    assert diffusion_cfg.noise_type == "mix"
    assert diffusion_cfg.noise_mix_params == {"visual": 0.75, "complementary": 0.25}
    assert diffusion_cfg.visual_amplification == 3
    assert diffusion_cfg.attention_bias_type == "flex"
    assert diffusion_cfg.visual_independent_copies is True
    assert (diffusion_cfg.block_size, diffusion_cfg.noise_lower_bound,
            diffusion_cfg.noise_upper_bound, diffusion_cfg.noise_level_shape) == (8, 0.3, 0.8, "gaussian")
    assert _tags(conf) == {"tulu4": "complementary"}


def test_debug_trains_a_tiny_model_without_a_checkpoint(monkeypatch):
    conf, _ = _run_main(monkeypatch, ["v5", "--debug"])
    assert conf.initial_model_checkpoint is None
    assert conf.wandb is None and conf.allow_resume is False
    assert conf.model.llm.n_layers == 1
    assert conf.global_train_batch_size == 2


def test_the_noising_seed_reaches_the_config(monkeypatch):
    _, diffusion_cfg = _run_main(monkeypatch, ["v5"])
    assert diffusion_cfg.noising_seed is None
    _, diffusion_cfg = _run_main(monkeypatch, ["v5", "--noising_seed=7"])
    assert diffusion_cfg.noising_seed == 7


def test_settings_outside_the_release_are_refused(monkeypatch):
    with pytest.raises(ValueError, match="Unknown noise type"):
        _run_main(monkeypatch, ["v5", "--noise_type=word"])
    for override in ["loss_weight_form=odds", "attention_bias_type=absolute_block"]:
        with pytest.raises(NotImplementedError, match="not part of this release"):
            _run_main(monkeypatch, ["v5", f"--diffusion.{override}"])
    # The settings of code that is not here are no fields of the config
    for override in ["token_shift=true", "training_mode=ar_diffusion"]:
        with pytest.raises(ConfigAttributeError, match=override.split("=")[0]):
            _run_main(monkeypatch, ["v5", f"--diffusion.{override}"])


def test_legacy_mask_type_is_migrated_on_load():
    raw = OmegaConf.create({"diffusion_config": {
        "block_size": 8, "noise_lower_bound": 0.3, "noise_upper_bound": 0.8,
        "noise_type": "complementary", "num_noised_repetitions": 2, "mask_type": "basic"}})
    migrated = TextPreprocessorConfig.update_legacy_settings(raw)
    assert "mask_type" not in migrated.diffusion_config
    cfg = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(TextPreprocessorConfig), migrated))
    assert cfg.diffusion_config.attention_bias_type == "basic"

    # No diffusion section (an autoregressive checkpoint) is left alone
    plain = OmegaConf.create({"max_answer_len": 3})
    assert TextPreprocessorConfig.update_legacy_settings(plain) is plain


def test_every_turn_is_trained_unless_last_message_loss_only_is_overridden(monkeypatch):
    conf, _ = _run_main(monkeypatch, ["v5"])
    assert conf.model.mm_preprocessor.last_message_loss_only is False
    conf, _ = _run_main(monkeypatch, ["v5", "--model.mm_preprocessor.last_message_loss_only=true"])
    # The model config is what a checkpoint is trained and prompted with
    assert conf.model.mm_preprocessor.last_message_loss_only is True


def test_text_only_datasets_fall_back_from_visual_noising(monkeypatch):
    # tulu4 has no image for the visual_loss store to score; the image datasets keep the
    # run's default
    conf, diffusion_cfg = _run_main(monkeypatch, ["v5", "--noise_type=visual", "--label_sources=visual_loss"])
    assert diffusion_cfg.noise_type == "visual"
    assert _tags(conf) == {"tulu4": "complementary"}

    # The fallback reads the merged config, so a dotlist override of the default counts
    conf, _ = _run_main(monkeypatch, ["v5", "--diffusion.noise_type=visual", "--label_sources=visual_loss"])
    assert _tags(conf) == {"tulu4": "complementary"}

    # Mix specs keep their non-visual components, the visual fractions merge
    conf, _ = _run_main(monkeypatch, [
        "v5", "--noise_type=mix[visual:0.6,uniform:0.4]", "--label_sources=visual_loss"])
    assert _tags(conf) == {"tulu4": "mix[complementary:0.6,uniform:0.4]"}
    conf, _ = _run_main(monkeypatch, [
        "v5", "--noise_type=mix[visual:0.5,complementary:0.5]", "--label_sources=visual_loss"])
    assert _tags(conf) == {"tulu4": "complementary"}

    # Without a visual noiser nothing is tagged
    conf, _ = _run_main(monkeypatch, ["v5", "--noise_type=mix[uniform:0.5,complementary:0.5]"])
    assert _tags(conf) == {}


def test_text_only_fallback_is_refused_without_two_noised_copies(monkeypatch):
    # Independent visual copies accept any copy count, complementary noising does not
    argv = ["v5", "--noise_type=visual", "--label_sources=visual_loss",
            "--diffusion.visual_independent_copies=true"]
    conf, _ = _run_main(monkeypatch, argv)
    assert _tags(conf)["tulu4"] == "complementary"
    with pytest.raises(ValueError, match="'tulu4'.*num_noised_repetitions=2"):
        _run_main(monkeypatch, argv + ["--diffusion.num_noised_repetitions=3"])


def test_a_visual_noiser_needs_its_label_store(monkeypatch):
    with pytest.raises(ValueError, match="visual_loss"):
        _run_main(monkeypatch, ["v5", "--noise_type=visual"])

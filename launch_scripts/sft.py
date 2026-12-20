"""Multitask SFT of a Molmo2 checkpoint as a masked block-diffusion model

Every run trains a diffusion model: `DiffusionMolmo2` with the `DiffusionTrainer`; there
is no plain autoregressive path. All datasets of the mixture are noised with the strategy
of `--noise_type`; the text-only datasets (`Dataset.text_only`) fall back to complementary
noising where that strategy names a visual noiser (`apply_text_only_noise_types`). Example:

    torchrun --nproc-per-node=4 launch_scripts/sft.py models/Molmo2-4B-SFT v5 \\
        --save_folder=results/v5 --noise_type=complementary

Any other `--key=value` argument is an OmegaConf dotlist override of the `TrainConfig`
(e.g. `--optimizer.llm_learning_rate=2e-5`, `--model.mm_preprocessor.image.max_images=2`).
`--diffusion.<field>=<value>` is a shorthand for the `DiffusionConfig` fields
(fodi/config.py documents which noisers each one affects), e.g.
`--diffusion.visual_amplification=3`.
"""

import argparse
import dataclasses
from os.path import join
from typing import Dict, List, Tuple

from omegaconf import OmegaConf, omegaconf

from fodi.config import VISUAL_NOISE_TYPES, DiffusionConfig
from fodi.data.data_loader import DataLoaderConfig, KwargsMixture, WeightedDataset
from fodi.data.dynamic_packer import PackingConfig
from fodi.data.get_dataset import get_dataset_class_by_name
from fodi.data.label_sources import parse_label_sources
from fodi.diffusion.noisers import validate_noise_type_spec
from fodi.diffusion.visual_noisers import check_visual_noising_sources
from fodi.models.molmo2.molmo2 import Molmo2Config
from fodi.models.molmo2.molmo2_preprocessor import Molmo2PreprocessorConfig
from fodi.train.optim import (
    OptimizerConfig,
    OptimizerType,
    SchedulerConfig,
    SchedulerType,
)
from fodi.train.run_trainer import run_trainer
from fodi.train.trainer_config import (
    BatchDivisor,
    CompilerConfig,
    FSDPConfig,
    SpeedMonitorConfig,
    TrainConfig,
    WandbConfig,
)
from fodi.util import clean_opt, prepare_torchrun_environment, select_checkpoint

MIXTURES: Dict[str, Dict[str, Tuple[float, Dict[str, float]]]] = {
    "v5": {
        "caption": (
            0.5,
            {
                "pixmo_cap": 12 / 40,
                "pixmo_cap_qa": 17 / 40,
                "pixmo_ask_model_anything": 11 / 40,
            },
        ),
        "text": (
            0.10,
            {
                "tulu4": 1.0,
            },
        ),
        "vqa": (
            0.40,
            {
                "a_okvqa_da": 2 / 40,
                "okvqa": 1.5 / 40,
                "ai2_diagram_v2_mix_transparent": 2 / 40,
                "text_vqa": 2 / 40,
                "cosyn_document": 4 / 40,
                "mantis_instruct_llava_665k_multi_multi_only_max2": 4.5 / 40,
                "cosyn_chart_exp": 4 / 40,
                "chart_qa_weighted": 3 / 40,
                "doc_qa": 2 / 40,
            },
        ),
    },
}
"""Named mixtures: group -> (share of the mixture, {dataset: sampling rate within the group})

Any name `get_dataset_by_name` resolves can go in a group. A dataset's share of its group
is sqrt(size) * rate."""


def get_model(checkpoint):
    model_cfg = Molmo2Config.load(join(checkpoint, "config.yaml"), key="model")
    image_preprocessor_cfg = model_cfg.mm_preprocessor.image

    model_cfg = Molmo2Config(
        llm=model_cfg.llm,
        vision_backbone=model_cfg.vision_backbone,
        data_formatter=model_cfg.data_formatter,
        mm_preprocessor=Molmo2PreprocessorConfig(
            image=image_preprocessor_cfg,
        ),
        bi_directional_attn=model_cfg.bi_directional_attn,
    )

    # Fine-tuning settings
    model_cfg.vision_backbone.pooling_attention_mask = True

    model_cfg.llm.residual_dropout = 0.1
    model_cfg.llm.response_residual_dropout = 0.0
    model_cfg.data_formatter.prompt_templates = "uber_model_v2"
    model_cfg.data_formatter.message_format = "qwen3"
    model_cfg.data_formatter.system_prompt = "demo_or_style_v2"
    model_cfg.mm_preprocessor.loss_token_weighting = "root_subsegments_root_tokens"

    # Multi-image settings
    model_cfg.mm_preprocessor.image.max_multi_image_crops = 8
    model_cfg.mm_preprocessor.image.max_images = 2

    model_cfg.llm.max_sequence_length = 8192

    # Reduce shared memory requirements
    model_cfg.vision_backbone.normalize_on_gpu = True

    return model_cfg


def get_training_mixture(name: str) -> List[KwargsMixture]:
    """Training mixture by name

    `name` is a mixture of `MIXTURES`. No dataset carries a noising strategy: every
    dataset uses the run's `--noise_type`.
    """
    if name in MIXTURES:
        training_mixture = [
            [
                group,
                [
                    WeightedDataset(dataset, sampling_rate=rate)
                    for dataset, rate in datasets.items()
                ],
                share,
            ]
            for group, (share, datasets) in MIXTURES[name].items()
        ]
    else:
        raise NotImplementedError(f"Mixture {name!r} is not part of this release")
    return [
        KwargsMixture(rate, submixture, group)
        for group, submixture, rate in training_mixture
    ]


def apply_text_only_noise_types(
    training_mixture: List[KwargsMixture], diffusion_cfg: DiffusionConfig
):
    """Keep the visual noisers off the text-only datasets of the mixture

    Their examples carry no image, so no `visual_loss` store scores their tokens and a
    visual noiser would mask them at flat rates (independent copies under
    `visual_independent_copies`) while the saved config reports it as visual. When the
    run's `noise_type` routes tokens to a visual noiser, a text-only dataset
    (`Dataset.text_only`) is tagged with that strategy with every visual component
    replaced by complementary, fractions merged: `visual` becomes `complementary`,
    `mix[visual:0.5,uniform:0.5]` becomes `mix[complementary:0.5,uniform:0.5]`. Called on
    the merged config, so a `--diffusion.noise_type` override is the default it sees.
    """
    components = diffusion_cfg.noise_mix_params or {diffusion_cfg.noise_type: 1.0}
    for group in training_mixture:
        for task in group.datasets:
            if not get_dataset_class_by_name(task.dataset_name).text_only:
                continue
            if not any(name in VISUAL_NOISE_TYPES for name in components):
                continue
            merged: Dict[str, float] = {}
            for name, fraction in components.items():
                if name in VISUAL_NOISE_TYPES:
                    name = "complementary"
                merged[name] = merged.get(name, 0.0) + fraction
            if len(merged) == 1:
                spec = next(iter(merged))
            else:
                spec = "mix[" + ",".join(f"{k}:{v:g}" for k, v in merged.items()) + "]"
            # replace() re-runs DiffusionConfig.__post_init__, which refuses complementary
            # noising without exactly two noised copies
            try:
                dataclasses.replace(
                    diffusion_cfg, noise_type=spec, noise_mix_params=None
                )
            except ValueError as e:
                raise ValueError(
                    f"Text-only dataset {task.dataset_name!r} falls back from its visual "
                    f"noise type to {spec!r}, which this run cannot use ({e})"
                ) from None
            task.noise_type = spec


DIFFUSION_OVERRIDE_PREFIX = "diffusion."
DIFFUSION_CONFIG_PATH = "model.mm_preprocessor.diffusion_config."


def expand_diffusion_override(
    arg: str, config_path: str = DIFFUSION_CONFIG_PATH
) -> str:
    """`diffusion.<field>=<value>` shorthand for a `DiffusionConfig` dotlist override

    `arg` is a cleaned dotlist entry (`clean_opt`); other entries pass through. The
    config is attached to the model before the dotlist merge, so every field is
    reachable. `config_path` is where the model config holds the `DiffusionConfig`.
    """
    if arg.startswith(DIFFUSION_OVERRIDE_PREFIX):
        return config_path + arg[len(DIFFUSION_OVERRIDE_PREFIX) :]
    return arg


def main():
    prepare_torchrun_environment()

    parser = argparse.ArgumentParser(
        prog="sft.py",
        description="Multitask block-diffusion SFT of a Molmo2 checkpoint",
    )
    parser.add_argument("checkpoint", help="Checkpoint to start from")
    parser.add_argument("mixture", help="Training mixture: a name of MIXTURES (v5)")
    parser.add_argument(
        "--debug", action="store_true", help="Tiny random model, no wandb, no resume"
    )
    parser.add_argument("--device_batch_size", default=4, type=int)

    noising = parser.add_argument_group(
        "noising",
        "Other DiffusionConfig fields: --diffusion.<field>=<value> (fodi/config.py)",
    )
    noising.add_argument(
        "--noise_type",
        default="complementary",
        type=str,
        help="Noising strategy of every dataset: a NOISER_REGISTRY name "
        "(fodi/diffusion/noisers.py) or a mix like "
        "'mix[visual:0.75,complementary:0.25]'; text-only datasets fall back to "
        "complementary where it names a visual noiser",
    )
    noising.add_argument(
        "--noising_seed",
        default=None,
        type=int,
        help="Seed for all noiser randomness, derived per (step, rank) so "
        "resumed runs replay identical noise; default uses the global RNG",
    )
    noising.add_argument(
        "--label_sources",
        default=None,
        type=str,
        help="Comma-separated label sources (fodi/data/label_sources.py) whose "
        "precomputed per-token stores are attached to every training "
        "dataset; each stored column becomes a token_label_<column> batch "
        "channel (docs/label_stores.md)",
    )
    args, other_args = parser.parse_known_args()

    training_mixture = get_training_mixture(args.mixture)
    validate_noise_type_spec(args.noise_type)

    checkpoint = select_checkpoint(args.checkpoint)
    model_cfg = get_model(checkpoint)
    seq_len = 8192
    num_workers = 4
    prefetch_factor = 4
    warmup_steps = 100
    if args.debug:
        # A tiny random model with the checkpoint's architecture, no weights loaded
        checkpoint = None
        model_cfg.llm.n_layers = 1
        model_cfg.vision_backbone.vit_layers = [-1, -2]
        model_cfg.vision_backbone.vit.image_num_layers = 2
        num_workers = 1
        prefetch_factor = 2

    # Attached before the dotlist merge so `--diffusion.<field>` overrides reach it; the
    # same object then goes to the preprocessor, the model factory and the trainer
    model_cfg.mm_preprocessor.diffusion_config = DiffusionConfig(
        block_size=8,
        noise_lower_bound=0.3,
        noise_upper_bound=0.8,
        noise_type=args.noise_type,
        num_noised_repetitions=2,
        noise_level_shape="gaussian",
        noising_seed=args.noising_seed,
    )

    log_interval = 1
    cfg = TrainConfig(
        run_name="multitask_train",
        save_folder=omegaconf.MISSING,
        seed=6198,
        dry_run=False,
        wandb=None
        if args.debug
        else WandbConfig(
            name="${run_name}",
            project="${oc.env:WANDB_PROJECT}",
            group=None,
            entity="${oc.env:WANDB_ENTITY}",
            log_interval=log_interval,
            allow_resume=True,
            finish_on_sigterm=True,
        ),
        compile=CompilerConfig(mode="default", dynamic=False),
        allow_resume=not args.debug,
        model=model_cfg,
        save_overwrite=True,
        data=DataLoaderConfig(
            kwargs_mixture=training_mixture,
            shuffle=True,
            split="train",
            drop_last=True,
            sequence_length=seq_len,
            num_workers=num_workers,
            pad="to_max",
            pin_memory=True,
            prefetch_factor=prefetch_factor,
            seed=50189,
            packing=PackingConfig(
                buffer_size=48,
                image_weight=30,
                shortcut_max_len_images=False,
            ),
            label_sources=parse_label_sources(args.label_sources),
        ),
        ft_connector=args.debug,
        ft_llm=not args.debug,
        ft_vit=False,
        optimizer=OptimizerConfig(
            name=OptimizerType.adamw,
            connector_learning_rate=5e-6,
            vit_learning_rate=5e-6,
            llm_learning_rate=4e-5,
        ),
        scheduler=SchedulerConfig(
            name=SchedulerType.multimodal,
            connector_t_warmup=warmup_steps,
            vit_t_warmup=warmup_steps,
            llm_t_warmup=warmup_steps,
            alpha_f=0.1,
            warmup_min_lr=0.0,
        ),
        fsdp=FSDPConfig(fsdp2=True),
        initial_model_checkpoint=checkpoint,
        save_interval=200,
        save_num_checkpoints_to_keep=5,
        global_train_batch_size=2 if args.debug else 256,
        device_train_microbatch_size=args.device_batch_size,
        time_limit=None,
        max_duration=2000,
        stop_at="${max_duration}",
        max_grad_norm=1,
        batch_divisor=BatchDivisor.global_batch,
        precision="amp_bf16",
        console_log_interval=log_interval,
        speed_monitor=SpeedMonitorConfig(window_size=20),
        softmax_auxiliary_loss=True,
        softmax_auxiliary_loss_scale=1e-4,
        save_final_optim=True,
        response_logits_only=True,
    )

    conf = OmegaConf.create(cfg)
    conf.merge_with_dotlist(
        [expand_diffusion_override(clean_opt(arg)) for arg in other_args]
    )
    conf = OmegaConf.to_object(conf)

    diffusion_cfg = conf.model.mm_preprocessor.diffusion_config
    # On the merged config, so a `--diffusion.noise_type` override is the default seen
    apply_text_only_noise_types(conf.data.kwargs_mixture, diffusion_cfg)
    noise_specs = [
        task.noise_type for group in conf.data.kwargs_mixture for task in group.datasets
    ]
    # Before the model loads: a visual noiser without its store would only fail on the
    # first training step
    check_visual_noising_sources(diffusion_cfg, noise_specs, conf.data.label_sources)

    run_trainer(conf, diffusion_cfg=diffusion_cfg)


if __name__ == "__main__":
    main()

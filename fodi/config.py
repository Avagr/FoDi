from __future__ import annotations

import dataclasses
from dataclasses import asdict
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional, Type, TypeVar, cast

from omegaconf import DictConfig, ListConfig
from omegaconf import OmegaConf as om
from omegaconf.errors import OmegaConfBaseException

from fodi.exceptions import OLMoConfigurationError
from fodi.io import PathOrStr, read_file

C = TypeVar("C", bound="BaseConfig")
D = TypeVar("D", bound="DictConfig|ListConfig")


@dataclasses.dataclass
class BaseConfig:
    @classmethod
    def update_legacy_settings(cls, config: D) -> D:
        """
        Update the legacy config settings whose schemas have undergone backwards-incompatible changes.
        """
        return config

    @classmethod
    def load(
        cls: Type[C],
        path: PathOrStr,
        overrides: Optional[List[str]] = None,
        key: Optional[str] = None,
        validate_paths: bool = True,
    ) -> C:
        """Load from a YAML file."""
        schema = om.structured(cls)
        try:
            raw = om.create(read_file(path))

            if key is not None:
                raw = raw[key]  # type: ignore
            raw = cls.update_legacy_settings(raw)
            conf = om.merge(schema, raw)
            if overrides:
                conf = om.merge(conf, om.from_dotlist(overrides))
            return cast(C, om.to_object(conf))
        except OmegaConfBaseException as e:
            raise OLMoConfigurationError(e)

    def save(self, path: PathOrStr) -> None:
        """Save to a YAML file."""
        om.save(config=self, f=str(path))

    def asdict(self, exclude: Optional[Iterable[str]] = None) -> Dict[str, Any]:
        out = asdict(self)  # type: ignore
        if exclude is not None:
            for name in exclude:
                if name in out:
                    del out[name]
        return out

    def __setattr__(self, key, value):
        # Make it impossible to add new attributes on accident, such as by mistyping a field name
        if any(key == f.name for f in dataclasses.fields(self)) or isinstance(
            getattr(type(self), key, None), property
        ):
            super().__setattr__(key, value)
        else:
            raise AttributeError(f"Cannot add new attribute '{key}'")


class StrEnum(str, Enum):
    """
    This is equivalent to Python's :class:`enum.StrEnum` since version 3.11.
    We include this here for compatibility with older version of Python.
    """

    def __str__(self) -> str:
        return self.value

    def __repr__(self) -> str:
        return f"'{str(self)}'"


ANY_VALUE = object()
"""In a table of removed settings: the key is dropped whatever the saved config holds"""


def drop_removed_settings(config: D, removed: Dict[str, Any], section: str) -> D:
    """Delete the settings this release has no code for from a saved config

    The configs of checkpoints trained with the research code hold every setting of that
    code, and loading rejects a key the schema does not have. `removed` maps such a key to
    the one value this release behaves as, or to `ANY_VALUE` for a setting whose value
    cannot matter here: it was read only outside the image path (video, pointing) or by
    code that another key already refuses. A config saved with another value needs code
    that is not here and is refused. A config without the key, as this release writes
    it, is left alone.
    """
    for key, supported in removed.items():
        if key not in config:
            continue
        if supported is not ANY_VALUE and config[key] != supported:
            raise NotImplementedError(
                f"{section}.{key}={config[key]!r} in the saved config is not part of this release, "
                f"which always behaves as {supported!r}")
        del config[key]
    return config


COMPLEMENTARY_NOISE_TYPES = (
    "complementary",
    "visual",
)
"""Noise types whose second noised copy is the inverse of the first

They need `num_noised_repetitions=2`; the `VISUAL_NOISE_TYPES` among them accept any
count with `visual_independent_copies`. The registry itself (`NOISER_REGISTRY`) lives in
fodi/diffusion/noisers.py, which imports this module, so the names are repeated here.
"""

VISUAL_NOISE_TYPES = ("visual",)
"""Noise types of fodi/diffusion/visual_noisers.py, driven by the `visual_loss` label store"""

ATTENTION_BIAS_TYPES = ("basic", "flex")
"""Values of `DiffusionConfig.attention_bias_type`, the names of `ATTENTION_BIAS_REGISTRY`"""

LOSS_WEIGHT_FORMS = ("nelbo", "odds")
"""Values of `DiffusionConfig.loss_weight_form`; 'odds' is not part of this release"""

REMOVED_DIFFUSION_SETTINGS = {
    "token_shift": False,
    "training_mode": "diffusion",
    "feedback": None,
    # Settings of the training mode and the noisers refused above or by `NOISER_REGISTRY`;
    # none of them changes how a checkpoint decodes
    "ar_loss_weight": ANY_VALUE,
    "pos_importance_threshold": ANY_VALUE,
    "noise_priority_multiplier": ANY_VALUE,
    "json_structure_multiplier": ANY_VALUE,
    "json_key_multiplier": ANY_VALUE,
    "json_value_multiplier": ANY_VALUE,
    "vqa_answer_multiplier": ANY_VALUE,
    "vqa_whole_answer_max_words": ANY_VALUE,
    "visual_schedule_low_threshold": ANY_VALUE,
    "visual_schedule_high_threshold": ANY_VALUE,
    "visual_schedule_boost": ANY_VALUE,
    "visual_schedule_suppress": ANY_VALUE,
}
"""`DiffusionConfig` settings of the research code that saved configs still hold
(`drop_removed_settings`)"""


@dataclasses.dataclass
class DiffusionConfig(BaseConfig):
    """Masked block-diffusion training and decoding settings

    One instance is threaded to three places: the text preprocessor (sequence layout:
    block padding and the noised response copies, `InterleavedTextPreprocessor`), the
    model factory (`build_model(diffusion_config=...)` gives `DiffusionMolmo2`, which uses
    it for the attention bias and generation) and the `DiffusionTrainer` (noising, loss
    reweighting). Each field's docstring names the noisers that read it (registry names
    of `NOISER_REGISTRY`, fodi/diffusion/noisers.py) and the other pipeline stages that
    consume it.

    Noiser families, for the consumer lists below:
    - token noisers: `uniform`, `complementary`;
    - the unit noiser `visual` (fodi/diffusion/visual_noisers.py, a subclass of `WordNoiser`);
    - routers: `mix` (`MixedNoiser`, per batch row) and `PerDatasetNoiser` (per token, by the
      `token_label_noiser` tags of `WeightedDataset.noise_type`), which only delegate.

    The saved configs of earlier runs also hold settings of code that is not part of this
    release: loading drops them and refuses the values that would need that code
    (`REMOVED_DIFFUSION_SETTINGS`). A noise type without a noiser is refused when the
    trainer builds its noiser.
    """

    # --- Sequence layout and noise level: read by the preprocessor, every noiser and the trainer

    block_size: int
    """Block-diffusion block length in tokens

    Consumers: the text preprocessor pads every response to a multiple of it and lays
    the noised copies out block-aligned (`tokenize_message`); the training attention bias
    (`multimodal_dialogue_block_causal`: bidirectional inside a block, causal across
    blocks); block-wise decoding (`DiffusionMolmo2.generate`). No noiser reads it."""
    noise_lower_bound: float
    """Lower bound of the per-sample noise level t drawn by `get_noise_level`

    A token of a noised copy is masked with probability 1 - t. Consumers: every noiser
    (`uniform`, `complementary` and `visual` draw t there; `mix` and `PerDatasetNoiser`
    through their components); the trainer scales the loss of a token masked with
    probability p by `loss_weight_form` of p (`_prepare_diffusion_batch`), with p = 1 - t
    in the first copy and t in the copy that the complementary noiser inverts."""
    noise_upper_bound: float
    """Upper bound of the per-sample noise level, see `noise_lower_bound`"""
    noise_type: str
    """Default noising strategy: a `NOISER_REGISTRY` name or 'mix[type:frac,...]'

    Consumers: `PerDatasetNoiser` (the trainer's noiser) builds it for every dataset
    without its own `WeightedDataset.noise_type` tag, so with untagged mixtures it is the
    strategy of the whole run; `run_trainer` records the resulting per-dataset strategies
    in `dataset_noise_types`; `MaskingSampleLogger` prints it; `check_visual_noising_sources`
    checks it against the attached label sources. `__post_init__` rewrites 'mix[...]' into
    noise_type='mix' plus `noise_mix_params`."""
    num_noised_repetitions: int = 1
    """Noised copies of every response with loss, appended after its clean copy

    Consumers: the text preprocessor (appends the copies with section types
    SEC_NOISE_RESPONSE + i, `tokenize_message`); the attention bias derives the copy count
    from the section types and keeps the copies from attending to each other's blocks;
    `complementary` masks the second copy as the inverse of the first and requires exactly
    2 (checked in `__post_init__`); `uniform` and `visual` accept any count."""
    noise_level_shape: str = "uniform"
    """Distribution of the noise level t: 'uniform' over the bounds, or 'gaussian'
    (N(0.5, 0.1) clamped to the bounds)

    Consumers: `get_noise_level`, i.e. every noiser."""
    loss_weight_form: str = "nelbo"
    """Loss weight of a masked token as a function of the probability p = 1 - level it was
    masked with, the level being what the noiser reports for its copy

    'nelbo': 1 / p, the masked-diffusion negative-ELBO weight -a'_t / (1 - a_t) of a linear
    schedule (LLaDA2.0 eq. 1; every masked token of a copy then stands for the whole copy,
    so a token's two complementary copies weigh 2 together and a visual multiplier m moves
    its share to m / mean(m)). The trainer divides by the summed weights, so only the
    ratios matter. 'odds', the form of runs before 2026-11-06, is not part of this release.

    Consumers: `DiffusionTrainer._prepare_diffusion_batch` (`masked_token_loss_factor`)."""
    mask_token_id: int = 151669
    """Vocab id written at masked positions; the default is the first reserved (unused
    but embedded) id of the Qwen3 vocab

    Consumers: every noiser writes it; the trainer finds the masked positions by it for
    the `loss_weight_form` reweighting and the `fraction_noised_tokens` metric; generation
    fills each new block with it (`DiffusionMolmo2.generate`); `MaskingSampleLogger` marks
    it; the eval-time `RemaskingConfig.mask_id` must match. The legacy module constant
    `MASK_TOKEN_ID` (fodi/diffusion/noisers.py) is its default."""
    attention_bias_type: str = "basic"
    """Attention-rule builder of `ATTENTION_BIAS_REGISTRY` (fodi/diffusion/utils.py) used
    for training batches: 'basic' builds the dense `(B, 1, S, S)` bias
    (`MultimodalBlockAttentionBias`); 'flex' the same rule as a flex-attention `BlockMask`
    (`FlexBlockAttentionMask`), with the compiled model only (docs/flex_attention.md)

    Consumers: `DiffusionTrainer.__post_init__`. Generation always uses
    `MultimodalBlockAttentionBias`. Not a noiser setting (that is `noise_type`); it was
    called `mask_type` in older saved configs."""
    noise_mix_params: Optional[Dict[str, float]] = None
    """Component fractions of a 'mix' strategy, e.g. {'visual': 0.75, 'complementary': 0.25}

    Filled by `__post_init__` from a 'mix[...]' `noise_type`, rarely set directly.
    Consumers: `MixedNoiser` (`mix`) builds one sub-noiser per entry and splits each
    batch's rows by the normalized fractions; `config_uses_visual_noising`;
    `PerDatasetNoiser` clears it when deriving per-dataset sub-configs."""
    noising_seed: Optional[int] = None
    """Seed of all noiser randomness; None draws from the global torch RNG

    Consumers: `DiffusionTrainer.train_batch` derives a per-step generator from
    (seed, global_step, rank), handed to every noiser as `NoisingContext.generator`
    (noise levels, token and unit draws), so a resumed run replays the noise of an
    uninterrupted one."""

    # --- Visual-information-gain noising: read only by `visual`, which needs a
    # `visual_loss` label store attached (`--label_sources visual_loss`)

    visual_score: str = "log_ppl_ratio"
    """Per-token visual-information-gain score, a key of `VISUAL_SCORE_FUNCTIONS`
    (fodi/diffusion/visual_noisers.py), computed from the `visual_loss` store columns
    (loss with the real image, loss with it blurred); the default is
    log(ppl_blur / ppl_full) = loss_blur - loss_full

    Consumers: `visual_token_multipliers`, i.e. `VisualNoiser`;
    `check_visual_noising_sources` fails the launch when it is selected without the
    store. No other noiser."""
    visual_amplification: float = 1.0
    """A scored token's relative masking rate is 1 + visual_amplification * score
    (expected masked fraction preserved per example).
    Consumers: `visual`."""
    visual_min_multiplier: float = 0.1
    """Floor of the visual multiplier, reached by tokens the real image makes harder
    (negative score).
    Consumers: `visual`."""
    visual_max_multiplier: Optional[float] = None
    """Optional cap of the visual multiplier, None leaves it unbounded.
    Consumers: `visual`."""
    visual_independent_copies: bool = False
    """Draw every noised copy's mask independently at the visual rates instead of
    making the second copy the inverse of the first; `visual` needs it set, the inverted
    second copy is not part of this release

    Under the complementary scheme a grounded token masked more often in the first copy
    is masked less often in the second: every token is masked exactly once per pair, so
    its total loss share barely moves (the trainer weights by the copy's level, not the
    token's rate). Independent copies mask it more often in every copy; each copy of each
    example draws and reports its own level t (weight by `loss_weight_form`, as under
    `uniform`), so a token's share becomes m / mean(m) of its example under 'nelbo', a unit
    whose rate clamps at 1 is masked in every copy, and `num_noised_repetitions` may be any
    positive count. Consumers: `visual`."""

    # --- Diagnostics and bookkeeping: no noiser reads these

    log_masking_samples: int = 16
    """Noised training examples per dataset that rank 0 writes to
    `<save_folder>/masking_samples/`; 0 disables

    Each sample shows the clean response and both noised copies with the masked spans
    marked. Consumers: `DiffusionTrainer._build_masking_logger` (`MaskingSampleLogger`)."""
    dataset_noise_types: Optional[Dict[str, str]] = None
    """Effective noising strategy of every training dataset, recorded for reproducibility

    Stamped by `run_trainer` (`get_dataset_noise_types`) before configs are saved; nothing
    reads it at runtime. Per-dataset routing itself uses the `token_label_noiser` tags
    the data pipeline derives from `WeightedDataset.noise_type`."""

    @classmethod
    def update_legacy_settings(cls, config: D) -> D:
        """`mask_type` (the attention-bias builder) was renamed `attention_bias_type`"""
        if config is None:
            return config
        if "mask_type" in config:
            if "attention_bias_type" not in config:
                config["attention_bias_type"] = config["mask_type"]
            del config["mask_type"]
        return drop_removed_settings(config, REMOVED_DIFFUSION_SETTINGS, "diffusion_config")

    def __post_init__(self):
        # Mix format: "mix[visual:0.75,complementary:0.25]"
        if self.noise_type.startswith("mix["):
            noise_mix_split = self.noise_type[4:-1].split(",")
            self.noise_type = "mix"
            self.noise_mix_params = {
                k: float(v) for k, v in [n.split(":") for n in noise_mix_split]
            }

        if self.attention_bias_type not in ATTENTION_BIAS_TYPES:
            raise NotImplementedError(
                f"attention_bias_type={self.attention_bias_type!r} is not part of this release")
        if self.loss_weight_form not in LOSS_WEIGHT_FORMS:
            raise ValueError(
                f"loss_weight_form must be one of {LOSS_WEIGHT_FORMS}, got {self.loss_weight_form!r}."
            )
        if self.loss_weight_form != "nelbo":
            raise NotImplementedError(
                f"loss_weight_form={self.loss_weight_form!r} is not part of this release")

        if self.log_masking_samples < 0:
            raise ValueError(
                f"log_masking_samples must be >= 0, got {self.log_masking_samples}."
            )
        if self.visual_amplification < 0:
            raise ValueError(
                f"visual_amplification must be >= 0, got {self.visual_amplification}."
            )
        if not 0.0 < self.visual_min_multiplier <= 1.0:
            raise ValueError(
                f"visual_min_multiplier must be in (0, 1], got {self.visual_min_multiplier}."
            )
        if self.visual_max_multiplier is not None and self.visual_max_multiplier < 1.0:
            raise ValueError(
                f"visual_max_multiplier must be >= 1 or None, got {self.visual_max_multiplier}."
            )

        complementary = self.noise_type in COMPLEMENTARY_NOISE_TYPES and not (
            self.visual_independent_copies and self.noise_type in VISUAL_NOISE_TYPES)
        if complementary and self.num_noised_repetitions != 2:
            raise ValueError(
                f"Noise type {self.noise_type!r} is complementary and requires "
                f"num_noised_repetitions=2, got {self.num_noised_repetitions}."
            )

        if self.num_noised_repetitions <= 0:
            raise ValueError(
                f"num_noised_repetitions must be positive, got {self.num_noised_repetitions}."
            )

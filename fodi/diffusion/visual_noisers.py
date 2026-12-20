"""The noiser driven by the precomputed `visual_loss` label stores.

Every answer token of a training example can carry two stored columns
(`docs/label_stores.md` §5.1, attached with `--label_sources visual_loss`): the
cross-entropy the base autoregressive model paid for it with the real image
(`token_label_loss_full`) and with the image blurred down to colour blobs
(`token_label_loss_blur`). The noiser here turns that pair into a per-token
*visual information gain* (VIG) score and masks visually grounded tokens (lower
loss with the image than without) more often.

Score -> multiplier: `1 + visual_amplification * score`, clamped to
`[visual_min_multiplier, visual_max_multiplier]`. Tokens without a stored pair
(datasets without a store, unscored tokens, the EOS and block padding, the
prompt: the column fill -1) are neutral, multiplier 1. Multipliers are relative
rates in the sense of `WordNoiser`: the base rate is re-solved per example so the
expected masked fraction still equals the sampled noise level. The text-only
datasets (`Dataset.text_only`) never reach this noiser: the SFT launch script
tags them with complementary noising instead (`apply_text_only_noise_types` in
launch_scripts/sft.py).

`visual` (`VisualNoiser`): every token is its own unit, so the multiplier applies
per token. Every noised copy of every example (a subsegment of the row) draws its
own level t and its own mask at the visual rates (base rate solved per copy,
`visual_independent_copies`), so grounded tokens are masked more often in every
copy (a unit whose rate clamps at 1 in every copy), a boosted token is paid for by
the other tokens of its own example, not by whatever was packed next to it, and any
`num_noised_repetitions` is accepted.

The score is pluggable: `VISUAL_SCORE_FUNCTIONS` maps `DiffusionConfig.visual_score`
to a function of `(loss_full, loss_blur)`; the default `log_ppl_ratio` is
log(ppl_blur / ppl_full) = loss_blur - loss_full (per-token CE in nats).
"""
import dataclasses
from typing import Callable, Dict, Iterable, Optional, Tuple

import torch

from fodi.config import VISUAL_NOISE_TYPES, DiffusionConfig
from fodi.diffusion.context import NoisingContext
from fodi.diffusion.noisers import NOISER_REGISTRY, WordNoiser

LOSS_FULL_CHANNEL = "token_label_loss_full"
LOSS_BLUR_CHANNEL = "token_label_loss_blur"

VisualScoreFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]
"""Per-token score from `(loss_full, loss_blur)` float tensors of equal shape; larger
means more visually grounded, 0 means the image made no difference"""


def log_perplexity_ratio(loss_full: torch.Tensor, loss_blur: torch.Tensor) -> torch.Tensor:
    """log(ppl_without_image / ppl_with_image); with per-token CE in nats,
    ppl = exp(CE), so this is simply loss_blur - loss_full"""
    return loss_blur - loss_full


VISUAL_SCORE_FUNCTIONS: Dict[str, VisualScoreFn] = {
    "log_ppl_ratio": log_perplexity_ratio,
}


def get_visual_score(name: str) -> VisualScoreFn:
    if name not in VISUAL_SCORE_FUNCTIONS:
        raise ValueError(
            f"Unknown visual score {name!r}, known: {sorted(VISUAL_SCORE_FUNCTIONS)}")
    return VISUAL_SCORE_FUNCTIONS[name]


def visual_token_multipliers(
        batch: Dict[str, torch.Tensor], config: DiffusionConfig,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-token relative masking-rate multiplier and whether the token was scored

    Returns `(multipliers, scored)`, both shaped like the label channels `[B, S]`.
    Unscored positions (either column negative: the store fill, the collator pad,
    tokens the store could not score) get multiplier 1.
    """
    try:
        loss_full = batch[LOSS_FULL_CHANNEL]
        loss_blur = batch[LOSS_BLUR_CHANNEL]
    except KeyError as e:
        raise ValueError(
            f"Visual noising needs the {LOSS_FULL_CHANNEL} and {LOSS_BLUR_CHANNEL} batch "
            f"channels of a visual_loss label store, missing {e}; launch with "
            f"--label_sources visual_loss (or visual_loss_8b) after building "
            f"the stores with scripts/build_visual_loss_store.py") from None
    loss_full = loss_full.to(torch.float)
    loss_blur = loss_blur.to(torch.float)
    scored = (loss_full >= 0) & (loss_blur >= 0)

    score = get_visual_score(config.visual_score)(loss_full, loss_blur)
    multipliers = 1.0 + config.visual_amplification * score
    multipliers = multipliers.clamp(min=config.visual_min_multiplier)
    if config.visual_max_multiplier is not None:
        multipliers = multipliers.clamp(max=config.visual_max_multiplier)
    multipliers = torch.where(scored, multipliers, torch.ones_like(multipliers))
    return multipliers, scored


@dataclasses.dataclass
class VisualNoiser(WordNoiser):
    """Per-token visual-information-gain noising

    Every response token is its own unit: tokens whose loss drops with the real
    image are masked `1 + visual_amplification * score` times more often than
    neutral ones (relative rates, expected masked fraction preserved per example).
    """

    def __post_init__(self):
        get_visual_score(self.diffusion_config.visual_score)  # fail at construction
        if not self.diffusion_config.visual_independent_copies:
            raise NotImplementedError(
                "Visual noising without visual_independent_copies is not part of this release")

    def _unit_ids(self, batch, noising_mask, ctx: Optional[NoisingContext] = None):
        batch_size, seq_len = noising_mask.shape
        return torch.arange(seq_len, device=noising_mask.device).unsqueeze(0).expand(batch_size, seq_len)

    def _unit_multipliers(self, batch, valid_unit_mask, unique_unit_keys, inverse,
                          masked_fraction, ctx: Optional[NoisingContext] = None):
        num_units = unique_unit_keys.shape[0]
        multipliers, scored = visual_token_multipliers(batch, self.diffusion_config)
        # Unscored tokens must not take part in the per-unit max: a unit with no
        # scored token is neutral, one with any scored token uses its largest multiplier
        token_multipliers = torch.where(
            scored, multipliers, torch.full_like(multipliers, float("-inf")))[valid_unit_mask]
        unit_multipliers = self._aggregate_unit_labels(token_multipliers, num_units, inverse)
        return torch.where(torch.isinf(unit_multipliers), torch.ones_like(unit_multipliers), unit_multipliers)


NOISER_REGISTRY["visual"] = VisualNoiser


def spec_uses_visual_noising(spec: Optional[str]) -> bool:
    """Whether a noise-type spec (a registry name or 'mix[type:frac,...]') routes any
    tokens to a visual noiser"""
    if spec is None:
        return False
    if spec.startswith("mix[") and spec.endswith("]"):
        names = {part.split(":")[0].strip() for part in spec[4:-1].split(",")}
        return any(name in VISUAL_NOISE_TYPES for name in names)
    return spec in VISUAL_NOISE_TYPES


def label_sources_provide_visual_loss(label_sources: Optional[Iterable[str]]) -> bool:
    """Whether the attached label sources emit the two visual-loss columns"""
    from fodi.data.label_sources import LABEL_SOURCES

    columns = set()
    for name in label_sources or []:
        source = LABEL_SOURCES.get(name)
        if source is not None:
            columns.update(f"token_label_{c.name}" for c in source.columns)
    return LOSS_FULL_CHANNEL in columns and LOSS_BLUR_CHANNEL in columns


def config_uses_visual_noising(config: DiffusionConfig) -> bool:
    """Whether the run's default strategy (`noise_type`, or the components of a parsed
    `mix[...]`) routes any tokens to a visual noiser"""
    if config.noise_type in VISUAL_NOISE_TYPES:
        return True
    return any(name in VISUAL_NOISE_TYPES for name in (config.noise_mix_params or {}))


def check_visual_noising_sources(
        config: DiffusionConfig, noise_type_specs: Iterable[Optional[str]],
        label_sources: Optional[Iterable[str]]):
    """Fail early when a visual noiser is selected without a visual_loss store attached

    `noise_type_specs` are the per-dataset specs of the mixture (the noise-type
    table), `label_sources` the `--label_sources` names.
    """
    used = sorted({s for s in noise_type_specs if spec_uses_visual_noising(s)})
    if config_uses_visual_noising(config):
        used.insert(0, config.noise_type if config.noise_mix_params is None
                    else f"mix{list(config.noise_mix_params)}")
    if used and not label_sources_provide_visual_loss(label_sources):
        raise ValueError(
            f"Noise types {used} need the visual_loss label store, but --label_sources is "
            f"{list(label_sources or [])!r}; add visual_loss (or visual_loss_8b) "
            f"after building the stores with "
            f"scripts/build_visual_loss_store.py")

import dataclasses
import logging
import random
from typing import Iterable, List, Optional, Sequence

import torch

from fodi.config import DiffusionConfig
from fodi.diffusion.context import NoisingContext
from fodi.preprocessing.text_preprocessor import SEC_NOISE_RESPONSE

log = logging.getLogger(__name__)

# Legacy default mask id (first reserved id of the Qwen3 vocab). New code should read
# `DiffusionConfig.mask_token_id` instead; this constant remains as the default value
# and for call sites that have no diffusion config in scope (e.g. batch statistics).
MASK_TOKEN_ID = 151669


def get_noise_level(diffusion_config: DiffusionConfig, size: int, device,
                    generator: Optional[torch.Generator] = None):
    match diffusion_config.noise_level_shape:
        case 'uniform':
            return torch.rand(size, dtype=torch.float, device=device, generator=generator) * (
                    diffusion_config.noise_upper_bound - diffusion_config.noise_lower_bound
            ) + diffusion_config.noise_lower_bound
        case 'gaussian':
            # Clamp to the configured bounds; the raw normal can leave [0, 1] entirely,
            # which would give negative masking probabilities / loss factors
            return torch.normal(0.5, 0.1, size=[size], device=device, generator=generator).clamp(
                diffusion_config.noise_lower_bound, diffusion_config.noise_upper_bound)
        case _:
            raise ValueError(f'Unknown noise level shape: {diffusion_config.noise_level_shape}')


def _rand_like(t: torch.Tensor, generator: Optional[torch.Generator]) -> torch.Tensor:
    """Uniform [0, 1) floats in `t`'s shape/device; the global RNG stream if unseeded"""
    return torch.rand(t.shape, dtype=torch.float, device=t.device, generator=generator)


def _noising_group_ids(batch: dict[str, torch.Tensor], noising_mask: torch.Tensor,
                       per_copy: bool, per_example: bool) -> tuple[torch.Tensor, int]:
    """Group ids `[B, S]` and their count; a noising group draws one noise level

    A group is a row, split by noised copy under `per_copy` (the preprocessor appends
    `num_noised_repetitions` copies, section types SEC_NOISE_RESPONSE + copy) and by
    example under `per_example` (`subsegment_ids`: packed examples and the annotations
    of a message tree are separate subsegments, a response's copies share the one of
    their clean text). The positions outside the noising mask fall into groups of their
    own or of their example, which nothing reads.
    """
    batch_size = noising_mask.shape[0]
    batch_ids = torch.arange(batch_size, device=noising_mask.device).unsqueeze(1).expand_as(noising_mask)
    key_columns = [batch_ids]
    if per_copy:
        key_columns.append((batch["section_types"] - SEC_NOISE_RESPONSE).clamp(min=0))
    if per_example:
        subsegment_ids = batch.get("subsegment_ids")
        if subsegment_ids is None:
            subsegment_ids = torch.zeros_like(batch_ids)
        key_columns.append(subsegment_ids)
    group_keys = torch.stack([column.reshape(-1).to(torch.long) for column in key_columns], dim=1)
    unique_groups, group_ids = torch.unique(group_keys, dim=0, return_inverse=True)
    return group_ids.view(batch_size, -1), unique_groups.shape[0]


@dataclasses.dataclass
class Noiser:
    """Base of all noisers: (batch, noising_mask[, ctx]) -> (noised ids, noise level)

    The noise level is `[B, 1]` or `[B, S]` and says how a token was masked: with
    probability 1 - level. The trainer weights the loss of the masked tokens with it,
    so a copy that is masked with another probability than the rest of its row (the
    inverted copy of the complementary noisers) has to carry its own level.

    `ctx` carries the step counter and an optionally seeded generator (see
    `NoisingContext`); with `ctx` None or an unseeded one the draws come from the
    global RNG stream.
    """
    diffusion_config: DiffusionConfig

    def __call__(self, batch: dict[str, torch.Tensor], noising_mask: torch.Tensor,
                 per_sample_noise_level=True, ctx: Optional[NoisingContext] = None):
        raise NotImplementedError


@dataclasses.dataclass
class UniformNoiser(Noiser):
    """Independent per-token masking

    Every noised copy of every example (a subsegment of the row) draws its own level t
    and masks each of its tokens with probability 1 - t, like the visual noisers under
    `visual_independent_copies`; any `num_noised_repetitions` is accepted.
    """

    def __call__(self, batch: dict[str, torch.Tensor], noising_mask: torch.Tensor,
                 per_sample_noise_level=True, ctx: Optional[NoisingContext] = None):
        if not per_sample_noise_level:
            raise ValueError("Uniform noising draws its noise level per copy of every example.")
        input_ids = batch["input_ids"]
        generator = ctx.generator if ctx is not None else None
        group_ids, num_groups = _noising_group_ids(batch, noising_mask, per_copy=True, per_example=True)
        noise_level = get_noise_level(self.diffusion_config, num_groups, noising_mask.device,
                                      generator=generator)[group_ids]  # [B, S]

        tokens_to_noise = _rand_like(noising_mask, generator) < 1. - noise_level
        noised_inputs = torch.where(tokens_to_noise & noising_mask, self.diffusion_config.mask_token_id, input_ids)

        return noised_inputs, noise_level


@dataclasses.dataclass
class ComplementaryNoiser(Noiser):

    def __call__(self, batch: dict[str, torch.Tensor], noising_mask: torch.Tensor,
                 per_sample_noise_level=True, ctx: Optional[NoisingContext] = None):
        input_ids = batch["input_ids"]
        section_types = batch["section_types"]
        generator = ctx.generator if ctx is not None else None
        noise_level = get_noise_level(self.diffusion_config, input_ids.shape[0] if per_sample_noise_level else 1,
                                      noising_mask.device, generator=generator).unsqueeze(1)
        p_mask = 1. - noise_level
        primary_segment = section_types == SEC_NOISE_RESPONSE
        secondary_segment = section_types == (SEC_NOISE_RESPONSE + 1)

        # Fallback for cases where there is truncation and the secondary segment is cut off (uniform noising for those batches)
        batches_where_equal = (primary_segment.sum(dim=1) == secondary_segment.sum(dim=1)).unsqueeze(1)

        primary_segment_mask = noising_mask & primary_segment & batches_where_equal
        secondary_segment_mask = noising_mask & secondary_segment & batches_where_equal
        tokens_to_noise = _rand_like(noising_mask, generator) < p_mask

        tokens_to_noise[secondary_segment_mask] = ~tokens_to_noise[primary_segment_mask]
        noised_inputs = torch.where(tokens_to_noise & noising_mask, self.diffusion_config.mask_token_id, input_ids)

        # The inverted copy is masked where the primary one is not: with probability t
        return noised_inputs, torch.where(secondary_segment_mask, 1. - noise_level, noise_level)


@dataclasses.dataclass
class WordNoiser(Noiser):
    """Noising over units of tokens with relative masking rates, the base of `visual`

    Tokens sharing a unit id are masked with a single Bernoulli draw. Subclasses group
    tokens into units (`_unit_ids`) and give units priority multipliers
    (`_unit_multipliers`); the base per-unit rate is then solved per noising group so the
    expected masked fraction of the group still equals `p_mask`:
    p_base = p * sum(L_u) / sum(m_u * L_u), p_u = clamp(m_u * p_base).
    A noising group draws one level t and solves one base rate. It is a noised copy of an
    example, i.e. of a subsegment of a row (`subsegment_ids`: packed examples and the
    annotations of a message tree are separate subsegments, a response's copies share the
    one of their clean text), so a boosted unit is paid for by the other units of its own
    example, and every copy of every packed example draws its own t and its own mask.
    """

    def _unit_ids(self, batch: dict[str, torch.Tensor], noising_mask: torch.Tensor,
                  ctx: Optional[NoisingContext] = None) -> torch.Tensor:
        """Per-token unit ids; tokens with the same (row, id) mask together, < 0 is untouched"""
        raise NotImplementedError

    def _unit_multipliers(
            self,
            batch: dict[str, torch.Tensor],
            valid_unit_mask: torch.Tensor,
            unique_unit_keys: torch.Tensor,
            inverse: torch.Tensor,
            masked_fraction: torch.Tensor,
            ctx: Optional[NoisingContext] = None,
    ) -> Optional[torch.Tensor]:
        """Relative masking-rate multiplier of each unique unit (None means all equal)

        `masked_fraction` is the sampled masking probability 1 - t of every noising
        group, shape [G]: every noised copy of every example; a unit's group is
        `unique_unit_keys[:, 0]`."""
        return None

    def _aggregate_unit_labels(self, token_labels: torch.Tensor, num_units: int, inverse: torch.Tensor):
        """Strongest label among each unit's tokens, for multiplier decisions"""
        unit_labels = torch.full(
            (num_units,), float("-inf"), dtype=torch.float, device=token_labels.device)
        unit_labels.scatter_reduce_(0, inverse, token_labels.to(torch.float), reduce="amax", include_self=True)
        return unit_labels

    def __call__(
            self,
            batch: dict[str, torch.Tensor],
            noising_mask: torch.Tensor,
            per_sample_noise_level=True,
            ctx: Optional[NoisingContext] = None,
    ):
        input_ids = batch["input_ids"]

        if input_ids.shape != noising_mask.shape:
            raise ValueError(f"noising_mask shape {noising_mask.shape} must match input_ids shape {input_ids.shape}.")
        if not per_sample_noise_level:
            raise ValueError("Unit-based complementary noising does not support per-sample noise levels.")

        device = noising_mask.device
        generator = ctx.generator if ctx is not None else None

        # A noising group draws one level and has its base rate solved over its units:
        # every noised copy of every example
        group_ids, num_groups = _noising_group_ids(
            batch, noising_mask, per_copy=True, per_example=True)

        noise_level = get_noise_level(self.diffusion_config, num_groups, device, generator=generator)
        p = 1. - noise_level  # [G], the base per-unit masking probability of every group

        unit_ids = self._unit_ids(batch, noising_mask, ctx=ctx)
        tokens_to_noise = torch.zeros_like(noising_mask, dtype=torch.bool)
        valid_unit_mask = noising_mask & (unit_ids >= 0)
        # The copies of a response carry the same unit ids; keyed by group, a unit is drawn
        # once per copy
        unit_keys = torch.stack([group_ids[valid_unit_mask], unit_ids[valid_unit_mask].to(torch.long)], dim=1)
        unique_unit_keys, inverse = torch.unique(unit_keys, dim=0, return_inverse=True)
        num_units = unique_unit_keys.shape[0]
        unit_group = unique_unit_keys[:, 0]

        multipliers = self._unit_multipliers(batch, valid_unit_mask, unique_unit_keys, inverse, p, ctx=ctx)
        if multipliers is None:
            unit_probs = p[unit_group]
        else:
            # Unit token counts L_u, then solve the base rate per group so the expected
            # number of masked tokens matches the unweighted scheme
            unit_lengths = torch.zeros(num_units, dtype=torch.float, device=device)
            unit_lengths.scatter_add_(0, inverse, torch.ones(inverse.shape[0], dtype=torch.float, device=device))
            total_tokens = torch.zeros(num_groups, dtype=torch.float, device=device)
            total_tokens.scatter_add_(0, unit_group, unit_lengths)
            weighted_tokens = torch.zeros(num_groups, dtype=torch.float, device=device)
            weighted_tokens.scatter_add_(0, unit_group, unit_lengths * multipliers)
            p_base = torch.where(weighted_tokens > 0, p * total_tokens / weighted_tokens, p)
            unit_probs = (multipliers * p_base[unit_group]).clamp(0., 1.)

        unit_draws = torch.rand(num_units, dtype=torch.float, device=device,
                                generator=generator) < unit_probs
        tokens_to_noise[valid_unit_mask] = unit_draws[inverse]

        token_level = noise_level[group_ids]  # [B, S]: the level of every token's group

        noised_inputs = torch.where(tokens_to_noise & noising_mask, self.diffusion_config.mask_token_id, input_ids)
        return noised_inputs, token_level


@dataclasses.dataclass
class MixedNoiser(Noiser):

    def __post_init__(self):
        self.noisers = []
        self.percentages = []
        for k, v in self.diffusion_config.noise_mix_params.items():
            self.noisers.append(NOISER_REGISTRY[k](self.diffusion_config))
            self.percentages.append(v)

    def __call__(self, batch: dict[str, torch.Tensor], noising_mask: torch.Tensor,
                 per_sample_noise_level=True, ctx: Optional[NoisingContext] = None):
        batch_size = noising_mask.shape[0]
        device = noising_mask.device

        if len(self.noisers) != len(self.percentages):
            raise ValueError("noisers and percentages must have the same length.")
        if batch_size == 0:
            return batch["input_ids"], torch.empty(noising_mask.shape, device=device)

        # Normalize percentages if they don't sum to 1.0
        perc = torch.tensor(self.percentages, dtype=torch.float, device=device)
        perc = perc / perc.sum()

        counts = torch.floor(perc * batch_size).long()
        remainder = batch_size - counts.sum().item()
        counts[-1] += remainder # So it's even

        # Pre-allocate outputs
        noised_inputs = torch.empty_like(batch["input_ids"])
        # Per token: the components that invert a copy return levels of that shape
        noise_levels = torch.empty(noising_mask.shape, dtype=torch.float, device=device)

        start = 0
        for noiser, cnt in zip(self.noisers, counts.tolist()):
            if cnt == 0:
                continue

            # The rows of a component are contiguous: slices are views, an index tensor
            # would copy every tensor of the batch, the images included
            rows = slice(start, start + cnt)
            sub_batch = {k: v[rows] for k, v in batch.items() if isinstance(v, torch.Tensor)}

            sub_noised, sub_noise = noiser(
                sub_batch, noising_mask[rows], per_sample_noise_level=per_sample_noise_level, ctx=ctx)
            noised_inputs[rows] = sub_noised
            noise_levels[rows] = sub_noise
            start += cnt

        return noised_inputs, noise_levels


NOISER_REGISTRY = {
    "uniform": UniformNoiser,
    "complementary": ComplementaryNoiser,
    "mix": MixedNoiser,
}

# Per-token noiser tag meaning "use the run's default noise strategy". Must stay
# negative: it doubles as the collator's padding value for `token_label_noiser`.
DEFAULT_NOISER_ID = -1


def validate_noise_type_spec(spec: str):
    """Check a per-dataset noise-type spec: a `NOISER_REGISTRY` name or 'mix[type:frac,...]'"""
    if spec.startswith("mix[") and spec.endswith("]"):
        try:
            parsed = {k: float(v) for k, v in (p.split(":") for p in spec[4:-1].split(","))}
        except ValueError:
            raise ValueError(f"Malformed mix spec {spec!r}, expected 'mix[type:frac,type:frac]'")
        bad = sorted(k for k in parsed if k not in NOISER_REGISTRY or k == "mix")
        if bad or not parsed:
            raise ValueError(f"Mix spec {spec!r} references invalid noise types {bad}")
    elif spec == "mix":
        raise ValueError("Per-dataset 'mix' needs explicit fractions, use 'mix[type:frac,...]'")
    elif spec not in NOISER_REGISTRY:
        raise ValueError(
            f"Unknown noise type {spec!r}, per-dataset noise types must be one of "
            f"{sorted(NOISER_REGISTRY)} or a parametrized 'mix[type:frac,...]'")


def build_noise_type_table(specs: Iterable[Optional[str]]) -> List[str]:
    """Stable table of per-dataset noise-type specs

    A token tagged with id `i` in `token_label_noiser` is noised with strategy
    `table[i]`; the table is sorted so the data pipeline and `PerDatasetNoiser` can
    derive identical ids independently from the same mixture config.
    """
    table = sorted({spec for spec in specs if spec is not None})
    for spec in table:
        validate_noise_type_spec(spec)
    return table


# The visual noiser registers itself into NOISER_REGISTRY; importing it here (its
# imports from this module are already defined at this point) keeps the registry
# complete for every consumer, including spec validation and the data pipeline's
# independently derived noise-type table
from fodi.diffusion import visual_noisers  # noqa: E402,F401  isort:skip


@dataclasses.dataclass
class PerDatasetNoiser(Noiser):
    """Routes tokens to per-dataset noising strategies.

    Datasets can tag their tokens with an index into `noise_type_table` in
    `batch["token_label_noiser"]` (see `WeightedDataset.noise_type` and
    `build_noise_type_table`); `DEFAULT_NOISER_ID` tags and untagged batches fall
    back to the strategy from `diffusion_config.noise_type`. Table entries may be
    parametrized 'mix[type:frac,...]' specs, so a dataset can e.g. keep the default
    complementary noiser for a fraction of its samples. Packing can put examples
    from different datasets in one row, so routing restricts each strategy's
    noising mask rather than splitting the batch by rows, and the returned noise
    level is per token instead of per row.
    """
    noise_type_table: Optional[Sequence[str]] = None

    def __post_init__(self):
        config = self.diffusion_config
        for name in [config.noise_type] + list(config.noise_mix_params or {}):
            if name not in NOISER_REGISTRY:
                raise NotImplementedError(f"Noise type {name!r} is not part of this release")
        self._noisers = {
            DEFAULT_NOISER_ID: NOISER_REGISTRY[self.diffusion_config.noise_type](self.diffusion_config)
        }

    def _get_noiser(self, noiser_id: int):
        noiser = self._noisers.get(noiser_id)
        if noiser is None:
            table = self.noise_type_table or []
            if not 0 <= noiser_id < len(table):
                raise ValueError(
                    f"Invalid noiser id {noiser_id} in token_label_noiser, the "
                    f"noise-type table has {len(table)} entries")
            spec = table[noiser_id]
            validate_noise_type_spec(spec)
            # replace() re-runs DiffusionConfig.__post_init__, which parses 'mix[...]'
            # specs into noise_type='mix' + noise_mix_params and validates the type
            sub_config = dataclasses.replace(
                self.diffusion_config, noise_type=spec, noise_mix_params=None)
            noiser = NOISER_REGISTRY[sub_config.noise_type](sub_config)
            self._noisers[noiser_id] = noiser
        return noiser

    def __call__(self, batch: dict[str, torch.Tensor], noising_mask: torch.Tensor,
                 per_sample_noise_level=True, ctx: Optional[NoisingContext] = None):
        noiser_ids = batch.get("token_label_noiser")
        if noiser_ids is None:
            return self._noisers[DEFAULT_NOISER_ID](
                batch, noising_mask, per_sample_noise_level=per_sample_noise_level, ctx=ctx)

        noised_inputs = batch["input_ids"]
        noise_level = torch.zeros_like(noising_mask, dtype=torch.float)
        for noiser_id in torch.unique(noiser_ids[noising_mask]).tolist():
            sub_mask = noising_mask & (noiser_ids == noiser_id)
            sub_noised, sub_level = self._get_noiser(noiser_id)(
                batch, sub_mask, per_sample_noise_level=per_sample_noise_level, ctx=ctx)
            noised_inputs = torch.where(sub_mask, sub_noised, noised_inputs)
            noise_level = torch.where(sub_mask, sub_level.to(noise_level.dtype), noise_level)
        return noised_inputs, noise_level

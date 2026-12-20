import pytest
import torch

from fodi.config import DiffusionConfig
from fodi.diffusion.noisers import (
    MASK_TOKEN_ID, NOISER_REGISTRY, PerDatasetNoiser, validate_noise_type_spec)
from fodi.diffusion.visual_noisers import (
    VISUAL_SCORE_FUNCTIONS, VisualNoiser,
    check_visual_noising_sources, config_uses_visual_noising, log_perplexity_ratio,
    spec_uses_visual_noising, visual_token_multipliers)
from fodi.preprocessing.text_preprocessor import SEC_NOISE_RESPONSE, SEC_PROMPT


def _config(noise_type="visual", level=0.5, num_noised_repetitions=2,
            visual_independent_copies=True, **kwargs):
    return DiffusionConfig(
        block_size=1,
        noise_lower_bound=level,
        noise_upper_bound=level,
        noise_type=noise_type,
        num_noised_repetitions=num_noised_repetitions,
        noise_level_shape="uniform",
        visual_independent_copies=visual_independent_copies,
        **kwargs,
    )


def _batch(loss_full, loss_blur, word_ids=None, num_prompt=2, num_copies=2):
    """One row: `num_prompt` prompt tokens, then `num_copies` noised copies of the
    response, all carrying the same stored loss
    columns (the pipeline copies an answer's labels into every noised repetition)"""
    n = len(loss_full)
    assert len(loss_blur) == n
    response = list(range(10, 10 + n))
    input_ids = torch.tensor([[1] * num_prompt + response * num_copies])
    section_types = torch.tensor([[SEC_PROMPT] * num_prompt + [
        SEC_NOISE_RESPONSE + copy for copy in range(num_copies) for _ in range(n)]])
    batch = {
        "input_ids": input_ids,
        "section_types": section_types,
        "token_label_loss_full": torch.tensor([[-1.0] * num_prompt + loss_full * num_copies]),
        "token_label_loss_blur": torch.tensor([[-1.0] * num_prompt + loss_blur * num_copies]),
    }
    if word_ids is not None:
        batch["token_label_word"] = torch.tensor([[-1] * num_prompt + word_ids * num_copies])
    return batch, section_types >= SEC_NOISE_RESPONSE


def _primary_rates(noiser, batch, noising_mask, n_draws=3000, seed=0):
    """Empirical masking rate of every position over repeated draws"""
    torch.manual_seed(seed)
    totals = torch.zeros(noising_mask.shape[1], dtype=torch.float)
    for _ in range(n_draws):
        noised, _ = noiser(batch, noising_mask)
        totals += (noised == MASK_TOKEN_ID)[0].float()
    return totals / n_draws


def test_log_ppl_ratio_is_the_loss_difference():
    full = torch.tensor([1.0, 2.0, 0.5])
    blur = torch.tensor([3.0, 2.0, 0.25])
    score = log_perplexity_ratio(full, blur)
    assert torch.allclose(score, blur - full)
    assert torch.allclose(score, torch.log(torch.exp(blur) / torch.exp(full)))
    assert VISUAL_SCORE_FUNCTIONS["log_ppl_ratio"] is log_perplexity_ratio


def test_token_multipliers_amplify_floor_cap_and_keep_unscored_neutral():
    batch = {
        # scores: +1 (grounded), -1 (image hurts), 0 (no difference), unscored, pad
        "token_label_loss_full": torch.tensor([[1.0, 2.0, 1.5, -1.0, -1.0]]),
        "token_label_loss_blur": torch.tensor([[2.0, 1.0, 1.5, 2.0, -1.0]]),
    }
    config = _config(visual_amplification=2.0, visual_min_multiplier=0.1, visual_max_multiplier=2.5)
    multipliers, scored = visual_token_multipliers(batch, config)
    assert torch.equal(scored, torch.tensor([[True, True, True, False, False]]))
    assert torch.allclose(multipliers, torch.tensor([[2.5, 0.1, 1.0, 1.0, 1.0]]))

    uncapped, _ = visual_token_multipliers(batch, _config(visual_amplification=2.0))
    assert uncapped[0, 0].item() == pytest.approx(3.0)


def test_visual_masks_grounded_tokens_more_often_and_keeps_expectation():
    # p = 0.3 over four tokens with multipliers [2, 1, 1, 1]: the base rate solves to
    # 0.3 * 4 / 5 = 0.24, so the grounded token masks at 0.48 and the rest at 0.24
    batch, noising_mask = _batch(loss_full=[1.0, 1.0, 1.0, 1.0], loss_blur=[2.0, 1.0, 1.0, 1.0])
    rates = _primary_rates(VisualNoiser(_config(level=0.7)), batch, noising_mask)
    assert rates[:2].sum() == 0  # prompt is never noised
    assert abs(rates[2] - 0.48) < 0.03
    assert abs(rates[3:6].mean() - 0.24) < 0.03
    assert abs(rates[2:6].mean() - 0.3) < 0.03


def test_visual_amplification_scales_the_boost():
    batch, noising_mask = _batch(loss_full=[1.0, 1.0, 1.0, 1.0], loss_blur=[2.0, 1.0, 1.0, 1.0])
    # amp 3: multipliers [4, 1, 1, 1], base 0.3 * 4 / 7, grounded token at 1.2 * 4 / 7
    rates = _primary_rates(
        VisualNoiser(_config(level=0.7, visual_amplification=3.0)), batch, noising_mask)
    assert abs(rates[2] - 1.2 * 4 / 7) < 0.03
    assert abs(rates[3:6].mean() - 0.3 * 4 / 7) < 0.03


def test_visual_negative_score_masks_less_often():
    # multipliers [0.5, 1, 1, 1]: base 0.3 * 4 / 3.5, the hurt token at half of that
    batch, noising_mask = _batch(loss_full=[1.5, 1.0, 1.0, 1.0], loss_blur=[1.0, 1.0, 1.0, 1.0])
    rates = _primary_rates(VisualNoiser(_config(level=0.7)), batch, noising_mask)
    base = 0.3 * 4 / 3.5
    assert abs(rates[2] - 0.5 * base) < 0.03
    assert abs(rates[3:6].mean() - base) < 0.03


def test_visual_min_multiplier_floors_hurt_tokens():
    # score -5 would give a negative multiplier; the floor keeps the token maskable
    batch, noising_mask = _batch(loss_full=[6.0, 1.0], loss_blur=[1.0, 1.0])
    rates = _primary_rates(
        VisualNoiser(_config(level=0.7, visual_min_multiplier=0.5)), batch, noising_mask)
    base = 0.3 * 2 / 1.5
    assert abs(rates[2] - 0.5 * base) < 0.03


def test_visual_max_multiplier_caps_the_boost():
    batch, noising_mask = _batch(loss_full=[1.0, 1.0], loss_blur=[9.0, 1.0])
    rates = _primary_rates(
        VisualNoiser(_config(level=0.7, visual_max_multiplier=2.0)), batch, noising_mask)
    base = 0.3 * 2 / 3
    assert abs(rates[2] - 2 * base) < 0.03
    assert abs(rates[3] - base) < 0.03


def test_visual_tokens_are_independent_units():
    # Per-token noising: two adjacent tokens of the same word do not have to agree
    batch, noising_mask = _batch(loss_full=[1.0, 1.0], loss_blur=[1.0, 1.0], word_ids=[0, 0])
    noiser = VisualNoiser(_config())
    torch.manual_seed(0)
    disagreements = 0
    for _ in range(200):
        noised, _ = noiser(batch, noising_mask)
        masked = noised == MASK_TOKEN_ID
        disagreements += int(masked[0, 2] != masked[0, 3])
    assert disagreements > 0


def test_text_only_examples_are_neutral():
    # The store writes loss_full into both columns for text-only examples: score 0
    batch = {
        "token_label_loss_full": torch.tensor([[0.7, 2.0]]),
        "token_label_loss_blur": torch.tensor([[0.7, 2.0]]),
    }
    multipliers, scored = visual_token_multipliers(batch, _config(visual_amplification=5.0))
    assert scored.all()
    assert torch.allclose(multipliers, torch.ones(1, 2))


def test_missing_store_channels_raise_a_pointer_to_label_sources():
    batch, noising_mask = _batch(loss_full=[1.0], loss_blur=[1.0])
    del batch["token_label_loss_blur"]
    with pytest.raises(ValueError, match="--label_sources visual_loss"):
        VisualNoiser(_config())(batch, noising_mask)


def test_unknown_score_is_rejected_at_construction():
    with pytest.raises(ValueError, match="Unknown visual score"):
        VisualNoiser(_config(visual_score="nope"))


def test_registered_and_routable():
    assert NOISER_REGISTRY["visual"] is VisualNoiser
    validate_noise_type_spec("visual")
    validate_noise_type_spec("mix[visual:0.5,complementary:0.5]")

    batch, noising_mask = _batch(loss_full=[1.0, 1.0], loss_blur=[2.0, 1.0], word_ids=[0, 1])
    batch["token_label_noiser"] = torch.zeros_like(batch["input_ids"])
    router = PerDatasetNoiser(_config("complementary"), noise_type_table=["visual"])
    noised, _ = router(batch, noising_mask)
    assert isinstance(router._noisers[0], VisualNoiser)
    assert noised.shape == batch["input_ids"].shape


def test_mix_sub_batches_keep_the_store_channels():
    batch, noising_mask = _batch(loss_full=[1.0, 1.0], loss_blur=[2.0, 1.0])
    batch = {k: v.repeat(4, 1) for k, v in batch.items()}
    noising_mask = noising_mask.repeat(4, 1)
    noiser = NOISER_REGISTRY["mix"](_config("mix[visual:0.5,complementary:0.5]"))
    assert isinstance(noiser.noisers[0], VisualNoiser)
    noised, noise_level = noiser(batch, noising_mask)
    assert noised.shape == batch["input_ids"].shape
    # Per token: the complementary component inverts a copy
    assert noise_level.shape == noising_mask.shape


def test_visual_without_independent_copies_is_refused():
    with pytest.raises(ValueError, match="num_noised_repetitions=2"):
        DiffusionConfig(
            block_size=1, noise_lower_bound=0.3, noise_upper_bound=0.8,
            noise_type="visual", num_noised_repetitions=1)
    with pytest.raises(NotImplementedError, match="visual_independent_copies"):
        VisualNoiser(_config(visual_independent_copies=False))


def test_independent_copies_mask_every_copy_at_the_visual_rates():
    # p = 0.7 with multiplier 1.5 (score 1, amplification 0.5) on the first of four tokens:
    # the base rate solves to 0.7 * 4 / 4.5 and nothing clamps. Both copies follow the
    # same rates instead of the second being the complement of the first
    grounded_to_neutral = 1.5
    batch, noising_mask = _batch(
        loss_full=[1.0, 1.0, 1.0, 1.0], loss_blur=[2.0, 1.0, 1.0, 1.0], word_ids=[0, 1, 2, 3])
    noiser = VisualNoiser(_config(level=0.3, visual_amplification=0.5))

    torch.manual_seed(0)
    _, noise_level = noiser(batch, noising_mask)
    assert noise_level.shape == noising_mask.shape
    assert torch.all(noise_level == 0.3)  # no copy reports the inverted level

    rates = _primary_rates(noiser, batch, noising_mask)
    assert rates[:2].sum() == 0
    for copy in (rates[2:6], rates[6:10]):
        assert abs(copy.mean() - 0.7) < 0.03
        assert abs(copy[0] / copy[1:].mean() - grounded_to_neutral) < 0.1


def test_independent_copies_draw_a_level_per_copy():
    # Two rows of three copies, eight tokens each (the first at multiplier 1.5, which
    # never clamps below p = 0.75): every (row, copy) draws its own level, reports it on
    # its tokens and masks at its own 1 - t, not at another copy's
    batch, noising_mask = _batch(
        loss_full=[1.0] * 8, loss_blur=[2.0] + [1.0] * 7, num_copies=3)
    batch = {k: v.repeat(2, 1) for k, v in batch.items()}
    noising_mask = noising_mask.repeat(2, 1)
    config = DiffusionConfig(
        block_size=1, noise_lower_bound=0.3, noise_upper_bound=0.75, noise_type="visual",
        num_noised_repetitions=3, noise_level_shape="uniform", visual_amplification=0.5,
        visual_independent_copies=True)
    noiser = VisualNoiser(config)

    torch.manual_seed(0)
    levels, fractions = [], []
    for _ in range(1000):
        noised, noise_level = noiser(batch, noising_mask)
        masked = (noised == MASK_TOKEN_ID).float()
        for row in range(2):
            for copy in range(3):
                span = slice(2 + 8 * copy, 10 + 8 * copy)
                copy_levels = noise_level[row, span]
                assert torch.all(copy_levels == copy_levels[0])
                levels.append(copy_levels[0])
                fractions.append(masked[row, span].mean())
    levels = torch.stack(levels).reshape(-1, 6)
    fractions = torch.stack(fractions).reshape(-1, 6)

    assert levels.min() < 0.35 and levels.max() > 0.7
    # Continuous draws: a copy agrees with its row's next copy or the next row's copy
    # only by chance
    assert (levels[:, 0] != levels[:, 1]).float().mean() > 0.95
    assert (levels[:, 0] != levels[:, 3]).float().mean() > 0.95

    expected = 1 - levels
    assert abs((fractions - expected).mean()) < 0.02
    own = torch.corrcoef(torch.stack([fractions[:, 0], expected[:, 0]]))[0, 1]
    other = torch.corrcoef(torch.stack([fractions[:, 0], expected[:, 1]]))[0, 1]
    assert own > 0.5 and abs(other) < 0.15


def test_independent_copies_are_not_complements():
    batch, noising_mask = _batch(loss_full=[1.0] * 4, loss_blur=[1.0] * 4)
    noiser = VisualNoiser(_config(visual_independent_copies=True))
    torch.manual_seed(0)
    complements = 0
    for _ in range(200):
        masked = noiser(batch, noising_mask)[0] == MASK_TOKEN_ID
        complements += int(torch.equal(masked[0, 2:6], ~masked[0, 6:10]))
    assert 0 < complements < 200  # four independent coin flips agree with the complement 1/16 of the time


def test_independent_copies_accept_any_repetition_count():
    config = _config(num_noised_repetitions=3, visual_independent_copies=True)
    assert config.num_noised_repetitions == 3

    # Three copies of four tokens, p = 0.3 with multipliers [2, 1, 1, 1]: every copy masks
    # the grounded token at 0.48 and the rest at 0.24
    batch, noising_mask = _batch(
        loss_full=[1.0, 1.0, 1.0, 1.0], loss_blur=[2.0, 1.0, 1.0, 1.0], num_copies=3)
    noiser = VisualNoiser(_config(level=0.7, num_noised_repetitions=3, visual_independent_copies=True))
    rates = _primary_rates(noiser, batch, noising_mask)
    for start in (2, 6, 10):
        assert abs(rates[start] - 0.48) < 0.03
        assert abs(rates[start + 1:start + 4].mean() - 0.24) < 0.03


def test_config_validates_the_visual_knobs():
    with pytest.raises(ValueError, match="visual_amplification"):
        _config(visual_amplification=-0.5)
    with pytest.raises(ValueError, match="visual_min_multiplier"):
        _config(visual_min_multiplier=0.0)
    with pytest.raises(ValueError, match="visual_min_multiplier"):
        _config(visual_min_multiplier=1.5)
    with pytest.raises(ValueError, match="visual_max_multiplier"):
        _config(visual_max_multiplier=0.5)
    _config(visual_amplification=0.0, visual_min_multiplier=1.0, visual_max_multiplier=1.0)


def test_spec_and_config_detection():
    assert spec_uses_visual_noising("visual")
    assert spec_uses_visual_noising("mix[complementary:0.5,visual:0.5]")
    assert not spec_uses_visual_noising("mix[uniform:0.5,complementary:0.5]")
    assert not spec_uses_visual_noising("uniform")
    assert not spec_uses_visual_noising(None)
    assert config_uses_visual_noising(_config("visual"))
    assert config_uses_visual_noising(_config("mix[visual:0.3,complementary:0.7]"))
    assert not config_uses_visual_noising(_config("complementary"))


def test_check_visual_noising_sources():
    # Nothing visual: any sources are fine
    check_visual_noising_sources(_config("complementary"), ["uniform", None], None)
    # Visual default strategy or a per-dataset spec without the store: refused
    with pytest.raises(ValueError, match="visual_loss"):
        check_visual_noising_sources(_config("visual"), [], None)
    with pytest.raises(ValueError, match="visual_loss"):
        check_visual_noising_sources(
            _config("complementary"), ["mix[visual:0.5,complementary:0.5]"], [])
    # Either of the per-model variants provides the columns
    for source in ["visual_loss", "visual_loss_8b"]:
        check_visual_noising_sources(_config("visual"), ["visual"], [source])
    check_visual_noising_sources(_config("mix[visual:0.5,complementary:0.5]"), [], ["visual_loss_8b"])


def _packed_batch(examples):
    """One row packing several `_batch` examples (subsegments 0, 1, ...), each with its
    own two prompt tokens and two noised copies"""
    parts = [_batch(full, blur) for full, blur in examples]
    batch = {k: torch.cat([p[0][k] for p in parts], dim=1) for k in parts[0][0]}
    batch["subsegment_ids"] = torch.cat(
        [torch.full_like(p[1], i, dtype=torch.long) for i, p in enumerate(parts)], dim=1)
    return batch, torch.cat([p[1] for p in parts], dim=1)


def test_boosted_tokens_are_paid_for_by_their_own_example():
    # Example A: four neutral tokens. Example B: one token at multiplier 3, three neutral.
    # A keeps the masked fraction 1 - t = 0.5 and B's neutral tokens pay for the boost
    # (0.5 / 1.5)
    neutral_rate, paying_rate = 0.5, 0.5 / 1.5
    batch, noising_mask = _packed_batch(
        [([1.0] * 4, [1.0] * 4), ([1.0] * 4, [3.0, 1.0, 1.0, 1.0])])
    noiser = VisualNoiser(_config(level=0.5))

    rates = _primary_rates(noiser, batch, noising_mask)
    a_first_copy, b_first_copy = rates[2:6], rates[12:16]
    assert abs(a_first_copy.mean() - neutral_rate) < 0.03
    assert abs(b_first_copy[1:].mean() - paying_rate) < 0.03
    assert b_first_copy[0] > 0.97  # 3 * 0.333: masked in every draw


def test_packed_examples_draw_their_own_level():
    batch, noising_mask = _packed_batch([([1.0] * 4, [1.0] * 4)] * 2)
    config = DiffusionConfig(
        block_size=1, noise_lower_bound=0.3, noise_upper_bound=0.8, noise_type="visual",
        num_noised_repetitions=2, noise_level_shape="uniform", visual_independent_copies=True)

    torch.manual_seed(0)
    differ = 0
    for _ in range(100):
        _, level = VisualNoiser(config)(batch, noising_mask)
        assert torch.all(level[0, 2:6] == level[0, 2]) and torch.all(level[0, 12:16] == level[0, 12])
        differ += int(level[0, 2] != level[0, 12])
    assert differ > 95

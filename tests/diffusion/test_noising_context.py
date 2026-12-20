import pytest
import torch

from fodi.config import DiffusionConfig
from fodi.diffusion.context import NoisingContext, derive_noising_seed
from fodi.diffusion.noisers import UniformNoiser
from fodi.preprocessing.text_preprocessor import SEC_NOISE_RESPONSE, SEC_PROMPT


def _config(noise_type="uniform", reps=1, shape="uniform"):
    return DiffusionConfig(
        block_size=1,
        noise_lower_bound=0.2,
        noise_upper_bound=0.8,
        noise_type=noise_type,
        num_noised_repetitions=reps,
        noise_level_shape=shape,
    )


def _packed_batch(n_rows=2):
    """Rows with 2 prompt tokens then two complementary copies of two 2-token words"""
    input_ids = torch.tensor([[1, 2, 10, 11, 12, 13, 20, 21, 22, 23]] * n_rows)
    section_types = torch.tensor([[
        SEC_PROMPT, SEC_PROMPT,
        SEC_NOISE_RESPONSE, SEC_NOISE_RESPONSE,
        SEC_NOISE_RESPONSE + 1, SEC_NOISE_RESPONSE + 1,
        SEC_NOISE_RESPONSE, SEC_NOISE_RESPONSE,
        SEC_NOISE_RESPONSE + 1, SEC_NOISE_RESPONSE + 1,
    ]] * n_rows)
    batch = {
        "input_ids": input_ids,
        "section_types": section_types,
        "token_label_word": torch.tensor([[-1, -1, 0, 0, 0, 0, 1, 1, 1, 1]] * n_rows),
    }
    noising_mask = section_types >= SEC_NOISE_RESPONSE
    return batch, noising_mask


def _ctx(seed, step=0, rank=0):
    generator = torch.Generator()
    generator.manual_seed(derive_noising_seed(seed, step, rank))
    return NoisingContext(global_step=step, generator=generator)


def test_derive_noising_seed():
    seed = derive_noising_seed(1234, 10, 0)
    assert 0 <= seed < 2 ** 63
    assert seed == derive_noising_seed(1234, 10, 0)
    # Any coordinate change gives a different stream, including adjacent steps
    assert len({derive_noising_seed(1234, step, 0) for step in range(100)}) == 100
    assert derive_noising_seed(1234, 10, 0) != derive_noising_seed(1234, 10, 1)
    assert derive_noising_seed(1234, 10, 0) != derive_noising_seed(1235, 10, 0)
    # (seed, step) and (step, seed) must not collide the way naive xor would
    assert derive_noising_seed(7, 8, 0) != derive_noising_seed(8, 7, 0)


@pytest.mark.parametrize("noise_type,reps", [
    ("uniform", 1), ("complementary", 2)])
def test_seeded_context_is_reproducible(noise_type, reps):
    from fodi.diffusion.noisers import NOISER_REGISTRY
    noiser = NOISER_REGISTRY[noise_type](_config(noise_type, reps=reps))
    batch, noising_mask = _packed_batch()

    noised_a, level_a = noiser(batch, noising_mask, ctx=_ctx(1234, step=3))
    noised_b, level_b = noiser(batch, noising_mask, ctx=_ctx(1234, step=3))
    assert torch.equal(noised_a, noised_b)
    assert torch.equal(level_a, level_b)

    # A fresh noiser instance replays the same stream (nothing hides on self)
    fresh = NOISER_REGISTRY[noise_type](_config(noise_type, reps=reps))
    noised_c, _ = fresh(batch, noising_mask, ctx=_ctx(1234, step=3))
    assert torch.equal(noised_a, noised_c)

    # Different step or rank gives a different stream
    others = [_ctx(1234, step=4), _ctx(1234, step=3, rank=1)]
    assert any(not torch.equal(noiser(batch, noising_mask, ctx=other)[0], noised_a)
               for other in others)


@pytest.mark.parametrize("noise_type,reps,shape", [
    ("uniform", 1, "uniform"),
    ("uniform", 1, "gaussian"),
    ("complementary", 2, "uniform"),
])
def test_ctx_without_generator_matches_legacy_global_stream(noise_type, reps, shape):
    """ctx=None and an unseeded ctx must both reproduce today's global-RNG draws"""
    from fodi.diffusion.noisers import NOISER_REGISTRY
    noiser = NOISER_REGISTRY[noise_type](_config(noise_type, reps=reps, shape=shape))
    batch, noising_mask = _packed_batch()

    torch.manual_seed(0)
    legacy_noised, legacy_level = noiser(batch, noising_mask)
    torch.manual_seed(0)
    ctx_noised, ctx_level = noiser(batch, noising_mask, ctx=NoisingContext(global_step=5))
    assert torch.equal(legacy_noised, ctx_noised)
    assert torch.equal(legacy_level, ctx_level)


def test_seeded_context_leaves_global_stream_untouched():
    noiser = UniformNoiser(_config())
    batch, noising_mask = _packed_batch()

    torch.manual_seed(7)
    expected = torch.rand(4)
    torch.manual_seed(7)
    noiser(batch, noising_mask, ctx=_ctx(1234))
    assert torch.equal(torch.rand(4), expected)


def test_rand_helpers():
    ctx = _ctx(99)
    a = ctx.rand(3, 4)
    assert a.shape == (3, 4) and a.dtype == torch.float
    b = ctx.rand_like(torch.zeros(2, 5, dtype=torch.long))
    assert b.shape == (2, 5) and b.dtype == torch.float
    # Same derived seed replays the same values
    assert torch.equal(_ctx(99).rand(3, 4), _ctx(99).rand(3, 4))


def test_diffusion_config_defaults_to_the_global_rng():
    assert _config().noising_seed is None

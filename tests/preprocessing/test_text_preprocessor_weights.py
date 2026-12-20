import numpy as np

from fodi.config import DiffusionConfig
from fodi.preprocessing.text_preprocessor import TextPreprocessorConfig


class FakeTokenizer:
    bos_token_id = 1
    eos_token_id = 2
    image_prompt_token_id = 200
    image_end_token_id = 201
    image_start_token_id = 202
    image_col_token_id = 203
    image_patch_token_id = 204
    image_low_res_token_id = 205

    def encode(self, text):
        return [10 + (ord(c) % 50) for c in text]


MESSAGES = ["what is this?", "a cat"]


def _build(loss_token_weighting, diffusion_config=None):
    cfg = TextPreprocessorConfig(
        loss_token_weighting=loss_token_weighting, diffusion_config=diffusion_config)
    return cfg.build_text_preprocessor(FakeTokenizer(), None)


def test_weighted_default_scales_loss_masks():
    out = _build("root_subsegments_root_tokens").tokenize_and_interleave(MESSAGES, [], weight=0.5)
    loss = out["loss_masks"][out["loss_masks"] > 0]
    n_loss = len(loss)
    assert n_loss > 0
    assert np.allclose(loss, 0.5 * 2 / np.sqrt(n_loss))


def test_uniform_ignores_weights():
    weighted = _build("root_subsegments_root_tokens").tokenize_and_interleave(MESSAGES, [], weight=0.5)
    uniform = _build("uniform").tokenize_and_interleave(MESSAGES, [], weight=0.5)
    assert np.array_equal(uniform["loss_masks"] > 0, weighted["loss_masks"] > 0)
    assert np.array_equal(uniform["input_tokens"], weighted["input_tokens"])
    assert np.all(uniform["loss_masks"][uniform["loss_masks"] > 0] == 1.0)


def test_none_still_honors_explicit_weights():
    out = _build(None).tokenize_and_interleave(MESSAGES, [], weight=0.5)
    assert np.all(out["loss_masks"][out["loss_masks"] > 0] == 0.5)


def test_uniform_keeps_diffusion_layout():
    diffusion_config = DiffusionConfig(
        block_size=4, noise_lower_bound=0.3, noise_upper_bound=0.8,
        noise_type="complementary", num_noised_repetitions=2)
    weighted = _build("root_subsegments_root_tokens", diffusion_config).tokenize_and_interleave(
        MESSAGES, [], weight=0.5)
    uniform = _build("uniform", diffusion_config).tokenize_and_interleave(
        MESSAGES, [], weight=0.5)
    assert np.array_equal(uniform["input_tokens"], weighted["input_tokens"])
    assert np.array_equal(uniform["section_types"], weighted["section_types"])
    assert np.array_equal(uniform["loss_masks"] > 0, weighted["loss_masks"] > 0)
    assert np.all(uniform["loss_masks"][uniform["loss_masks"] > 0] == 1.0)
    assert not np.all(weighted["loss_masks"][weighted["loss_masks"] > 0] == 1.0)

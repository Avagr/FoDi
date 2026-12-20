"""DiffusionTrainer-level integration: _prepare_diffusion_batch semantics and the
per-step noising context, without FSDP/optimizer machinery."""
import copy
import dataclasses
from types import SimpleNamespace

import pytest
import torch

from fodi.config import DiffusionConfig
from fodi.data.label_store import ColumnSpec
from fodi.diffusion.context import NoisingContext, derive_noising_seed
from fodi.diffusion.noisers import PerDatasetNoiser
from fodi.diffusion.utils import DiffusionTrainer, masked_token_loss_factor
from fodi.preprocessing.text_preprocessor import SEC_CLEAN_RESPONSE, SEC_NOISE_RESPONSE, SEC_PROMPT


def _stub_attention_bias(section_types, subsegment_ids, position_ids, dtype):
    seq_len = section_types.shape[1]
    return torch.zeros(section_types.shape[0], 1, seq_len, seq_len, dtype=dtype)


def _config(**kwargs):
    return DiffusionConfig(
        block_size=1, noise_lower_bound=0.3, noise_upper_bound=0.8,
        noise_type="complementary", num_noised_repetitions=2,
        noise_level_shape="uniform", **kwargs)


def _make_trainer(config):
    trainer = DiffusionTrainer.__new__(DiffusionTrainer)
    trainer.diffusion_config = config
    trainer.cfg = SimpleNamespace(seed=6198)
    trainer.global_step = 1
    trainer.device = torch.device("cpu")
    trainer.masking_logger = None
    trainer._batch_metrics = []
    trainer.attention_bias = _stub_attention_bias
    trainer.stored_columns = []
    trainer.model = SimpleNamespace(embedding_dtype=lambda: torch.float32)
    trainer.noiser = PerDatasetNoiser(config)
    trainer._noising_generator = None
    return trainer


def _word_batch(weight=0.5):
    """One row: 2 prompt tokens, then two 2-token words with complementary copies"""
    section_types = torch.tensor([[
        SEC_PROMPT, SEC_PROMPT,
        SEC_NOISE_RESPONSE, SEC_NOISE_RESPONSE,
        SEC_NOISE_RESPONSE + 1, SEC_NOISE_RESPONSE + 1,
        SEC_NOISE_RESPONSE, SEC_NOISE_RESPONSE,
        SEC_NOISE_RESPONSE + 1, SEC_NOISE_RESPONSE + 1,
    ]])
    input_ids = torch.tensor([[1, 2, 10, 11, 10, 11, 20, 21, 20, 21]])
    return {
        "input_ids": input_ids,
        "labels": input_ids.clone(),
        "loss_masks": (section_types >= SEC_NOISE_RESPONSE).float() * weight,
        "section_types": section_types,
        "subsegment_ids": torch.zeros(1, 10, dtype=torch.long),
        "token_label_word": torch.tensor([[-1, -1, 0, 0, 0, 0, 1, 1, 1, 1]]),
        "token_label_dataset": torch.zeros(1, 10, dtype=torch.long),
        "token_label_pos": torch.full((1, 10), 25),
    }


def test_prepare_matches_pre_refactor_semantics():
    """The factored-out noising block reproduces the old train_batch body exactly"""
    config = _config()
    trainer = _make_trainer(config)
    batch = _word_batch()
    reference = copy.deepcopy(batch)

    torch.manual_seed(0)
    prepared = trainer._prepare_diffusion_batch(batch)

    torch.manual_seed(0)
    noising_mask = reference["loss_masks"] > 0
    noised, level = PerDatasetNoiser(config)(reference, noising_mask)
    noised_positions = noised == config.mask_token_id
    expected_loss_masks = torch.where(
        noised_positions,
        reference["loss_masks"] * masked_token_loss_factor(level, config.loss_weight_form), 0.)

    assert torch.equal(prepared["input_ids"], noised)
    assert torch.allclose(prepared["loss_masks"], expected_loss_masks)
    assert "attention_bias" not in prepared
    assert len(trainer._batch_metrics) == 1
    assert "fraction_noised_tokens" in trainer._batch_metrics[0]


@pytest.mark.parametrize("level", [0.3, 0.8])
def test_loss_weights_follow_the_masking_probability_of_each_copy(level):
    per_token = 2.0
    config = dataclasses.replace(_config(), noise_lower_bound=level, noise_upper_bound=level)
    trainer = _make_trainer(config)
    batch = {k: v.repeat(4096, 1) for k, v in _word_batch(weight=0.5).items()}
    sections = batch["section_types"]
    noisable = batch["loss_masks"] > 0

    torch.manual_seed(0)
    prepared = trainer._prepare_diffusion_batch(batch)

    masked = prepared["input_ids"] == config.mask_token_id
    weights = prepared["loss_masks"]
    primary = masked & (sections == SEC_NOISE_RESPONSE)
    inverted = masked & (sections == SEC_NOISE_RESPONSE + 1)
    assert primary.any() and inverted.any()
    # The first copy is masked with probability 1 - t, the inverted one with t: 1 / p
    primary_factor, inverted_factor = 1 / (1 - level), 1 / level
    assert torch.allclose(weights[primary], torch.tensor(0.5 * primary_factor), rtol=1e-4)
    assert torch.allclose(weights[inverted], torch.tensor(0.5 * inverted_factor), rtol=1e-4)
    assert torch.all(weights[~masked] == 0)
    # So a row weighs the same whatever its noise level: every token is masked in one of
    # the copies and weighs `per_token` times its base weight in expectation
    expected = 0.5 * per_token * noisable.sum() / 2
    assert weights.sum().item() == pytest.approx(expected.item(), rel=0.05)


def test_loss_weight_form_is_validated():
    with pytest.raises(ValueError, match="loss_weight_form"):
        _config(loss_weight_form="elbo")
    with pytest.raises(NotImplementedError, match="loss_weight_form"):
        _config(loss_weight_form="odds")
    assert _config().loss_weight_form == "nelbo"


def test_label_coverage_is_the_share_of_answer_tokens_with_a_stored_value():
    trainer = _make_trainer(_config())
    trainer.stored_columns = [ColumnSpec("score", "float32"), ColumnSpec("vec", "int16", (2,), fill=-7)]
    trainer.eos_token_id = 21
    batch = _word_batch()
    # Tokens 2-5 belong to a matched answer; 6 and 8 to one without a stored unit, 7 and 9
    # are its EOS
    score = torch.tensor([[-1, -1, 0.5, 0.25, 0.5, 0.25, -1, -1, -1, -1]])
    batch["token_label_score"] = score
    batch["token_label_vec"] = torch.where(score[..., None] < 0, -7, 3).expand(1, 10, 2).to(torch.int16)

    trainer._prepare_diffusion_batch(batch)
    metrics, = trainer._batch_metrics
    assert metrics["label_coverage_score"] == pytest.approx(4 / 6)
    assert metrics["label_coverage_vec"] == pytest.approx(4 / 6)


def test_train_batch_noises_with_the_generator_of_its_step(monkeypatch):
    """train_batch seeds the generator from (noising_seed, step, rank) and prepares the batch"""
    from fodi.train.trainer import Trainer

    config = _config(noising_seed=777)
    trainer = _make_trainer(config)
    calls = {}

    def fake_super_train_batch(self, batch, compute_metrics):
        calls["batch"] = batch
        return torch.tensor(1.0)

    monkeypatch.setattr(Trainer, "train_batch", fake_super_train_batch)
    loss = trainer.train_batch(_word_batch(), compute_metrics=False)

    assert loss == 1.0
    # The device batch never carries the dense bias, see model_forward
    assert "attention_bias" not in calls["batch"]
    assert (calls["batch"]["input_ids"] == config.mask_token_id).any()

    generator = torch.Generator()
    generator.manual_seed(derive_noising_seed(777, trainer.global_step, 0))
    reference = _word_batch()
    noised, _ = PerDatasetNoiser(config)(
        reference, reference["loss_masks"] > 0, ctx=NoisingContext(generator=generator))
    assert torch.equal(calls["batch"]["input_ids"], noised)


def test_model_forward_builds_the_bias_per_micro_batch(monkeypatch):
    from fodi.train.trainer import Trainer

    trainer = _make_trainer(_config())
    # A layout the bias builder accepts: the copies mirror the positions of a clean response
    section_types = torch.tensor([[SEC_PROMPT] * 4 + [SEC_CLEAN_RESPONSE] * 2
                                  + [SEC_NOISE_RESPONSE] * 2 + [SEC_NOISE_RESPONSE + 1] * 2])
    row = {
        "input_ids": torch.tensor([[1, 2, 3, 4, 10, 11, 10, 11, 10, 11]]),
        "section_types": section_types,
        "subsegment_ids": torch.zeros(1, 10, dtype=torch.long),
        "position_ids": torch.tensor([[0, 1, 2, 3, 4, 5, 4, 5, 4, 5]]),
    }
    device_batch = {k: v.repeat(4, 1) for k, v in row.items()}
    micro_batches = [{k: v[i:i + 2] for k, v in device_batch.items()} for i in (0, 2)]
    seen = []

    def fake_super_model_forward(self, batch, compute_z_loss=False):
        seen.append(batch)
        return compute_z_loss

    monkeypatch.setattr(Trainer, "model_forward", fake_super_model_forward)
    assert [trainer.model_forward(mb, compute_z_loss=True) for mb in micro_batches] == [True, True]

    assert [batch["attention_bias"].shape for batch in seen] == [(2, 1, 10, 10)] * 2
    for micro_batch, batch in zip(micro_batches, seen):
        # The micro-batches outlive their forward pass, so they must not hold a bias
        assert "attention_bias" not in micro_batch
        assert all(batch[k] is v for k, v in micro_batch.items())

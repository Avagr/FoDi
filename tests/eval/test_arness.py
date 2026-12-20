"""AR-ness@k of block-diffusion decoding: the measures, what a random order inside blocks
scores, the way from `generate`'s passes to the metrics and the saved predictions, and
scripts/eval_arness.py (no model, data or GPU needed)"""
import importlib.util
import itertools
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fodi.config import DiffusionConfig
from fodi.eval.arness import decoding_order, global_arness, local_arness, random_order_arness
from fodi.eval.evaluators import SavePredictions
from fodi.eval.inf_evaluator import EvaluatorConfig, InfDatasetEvaluator
from fodi.eval.model_evaluator import ModelEvaluator
from fodi.models.model import BlockDiffusionModel, OLMoGenerateOutput
from fodi.models.molmo2.molmo2 import Molmo2Config

EOS = 2
SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "eval_arness.py"


@pytest.mark.parametrize("k", [1, 2, 5, 9])
def test_left_to_right_order_scores_one(k):
    # Also for k beyond the length: the prompt counts as decoded before the first step
    order = np.arange(6)
    assert local_arness(order, k) == 1
    assert global_arness(order, k) == 1


def test_measures_of_a_hand_checked_order():
    # Positions 0 1 2, then 4 and 5 ahead of 3
    order = np.array([0, 1, 2, 4, 5, 3])

    # Steps that continue the step before: 0 (after the prompt), 1, 2 and 5
    assert local_arness(order, 1) == pytest.approx(4 / 6)
    # Step 5 continues 4, but 4 did not continue 2
    assert local_arness(order, 2) == pytest.approx(3 / 6)
    # 4 and 5 are unmasked while 3, to their left, is still masked
    assert global_arness(order, 1) == pytest.approx(4 / 6)
    assert global_arness(order, 2) == 1


def test_right_to_left_order():
    order = np.array([4, 3, 2, 1, 0])

    assert local_arness(order, 1) == 0
    # The step with k positions left to unmask is the first to pick one of the k leftmost
    assert [global_arness(order, k) for k in (1, 2, 3, 5)] == pytest.approx([0.2, 0.4, 0.6, 1])


def test_decoding_order_ends_with_the_first_eos():
    unmask_pass = np.array([5, 3, 9, 7, 2, 1])

    # The two EoS after the first pad its block: unmasked first, not part of the response
    order = decoding_order(unmask_pass, np.array([8, 8, 8, EOS, EOS, EOS]), EOS)
    assert order.tolist() == [1, 0, 3, 2]
    # Without an EoS (the token budget ran out) every position counts
    order = decoding_order(unmask_pass, np.array([8] * 6), EOS)
    assert order.tolist() == [5, 4, 1, 0, 3, 2]


def test_decoding_order_rejects_several_tokens_per_pass():
    with pytest.raises(ValueError, match="one token per pass"):
        decoding_order(np.array([1, 1, 2, 3]), np.array([8, 8, 8, EOS]), EOS)


def test_random_order_scores_are_the_exact_expectation():
    block_size = 3
    blocks = [np.array(p) for p in itertools.permutations(range(block_size))]
    for k in range(1, 2 * block_size + 1):  # up to runs that cross two whole blocks
        # The steps of the third block, over every order of three blocks: far enough from
        # the prompt for every k here
        hits = 0.0
        for first, second, third in itertools.product(blocks, repeat=3):
            two_blocks = np.concatenate([first, block_size + second])
            three_blocks = np.concatenate([two_blocks, 2 * block_size + third])
            hits += local_arness(three_blocks, k) * len(three_blocks) \
                - local_arness(two_blocks, k) * len(two_blocks)
        expected_local = hits / (len(blocks) ** 3 * block_size)
        # A block's steps only depend on the block
        expected_global = np.mean([global_arness(block, k) for block in blocks])

        local, global_ = random_order_arness(block_size, k)
        assert local == pytest.approx(expected_local)
        assert global_ == pytest.approx(expected_global)


def test_random_order_scores_of_the_default_block_size():
    local, global_ = random_order_arness(8, 1)
    assert local == pytest.approx(57 / 512)
    assert global_ == pytest.approx(sum(1 / n for n in range(1, 9)) / 8)
    # Any of the 8 leftmost masked positions of a block of 8 is every step
    assert random_order_arness(8, 8)[1] == 1


class FakeTokenizer:
    eos_token_id = EOS
    adds_space = False

    def decode(self, ids):
        return " ".join(str(i) for i in ids)


class FakeModel:
    """`generate` returns the same tokens and unmasking passes for every batch"""

    def __init__(self, unmask_pass):
        self.unmask_pass = unmask_pass
        self.config = SimpleNamespace(build_tokenizer=FakeTokenizer)

    def generate(self, batch, **kwargs):
        token_ids = [np.array([5, 5, 5, EOS]) for _ in range(len(batch["input_ids"]))]
        return OLMoGenerateOutput(token_ids=token_ids, scores=None, unmask_pass=self.unmask_pass)


class FakeDiffusionModel(FakeModel, BlockDiffusionModel):
    pass


def run_eval(model):
    batch = dict(
        input_ids=torch.ones((3, 4), dtype=torch.long),
        # A padding row: its passes must not reach the metrics
        metadata=[{}, {}, {"valid": False}],
    )
    evaluator = InfDatasetEvaluator(
        label="caption_qa", dataloader=[batch], n_steps=None,
        evaluator=EvaluatorConfig(save_predictions=None, arness_ks=[1, 2]).build())
    return evaluator.run(model, torch.device("cpu"), torch.float32, is_distributed=False)


def test_metrics_are_the_mean_over_the_valid_examples():
    # Left to right, right to left, and a padding row that would raise if it were scored
    model = FakeDiffusionModel([np.array([1, 2, 3, 4]), np.array([4, 3, 2, 1]), np.array([1, 1, 1, 1])])

    metrics = run_eval(model)

    assert metrics["local_arness@1"] == pytest.approx((1 + 0) / 2)
    assert metrics["local_arness@2"] == pytest.approx((1 + 0) / 2)
    assert metrics["global_arness@1"] == pytest.approx((1 + 1 / 4) / 2)
    assert metrics["global_arness@2"] == pytest.approx((1 + 2 / 4) / 2)


def test_a_model_without_passes_raises():
    with pytest.raises(ValueError, match="DiffusionMolmo2"):
        run_eval(FakeModel(None))


@pytest.mark.parametrize("save", [True, False])
def test_passes_are_saved_with_the_predictions_only_on_request(tmp_path, save):
    predictions = dict(
        predictions=[np.array([5, EOS])],
        prompts=[np.array([1, 4])],
        unmask_pass=[np.array([2, 1])],
    )
    SavePredictions(str(tmp_path), save_unmask_pass=save, log_examples=0, table=0)(
        [{}], predictions, FakeTokenizer())

    [row] = json.loads((tmp_path / "predictions.json").read_text())
    if save:
        assert row["unmask_pass"] == [2, 1]
    else:
        assert "unmask_pass" not in row


@pytest.fixture
def script(monkeypatch):
    """scripts/eval_arness.py with checkpoints whose diffusion config has the mask id in
    their name and a `ModelEvaluator.run` that records the evaluators it was called on"""
    spec = importlib.util.spec_from_file_location("eval_arness", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "prepare_torchrun_environment", lambda: None)
    monkeypatch.setattr(module, "select_checkpoint", lambda checkpoint: checkpoint)

    def load_model_config(checkpoint):
        model_cfg = Molmo2Config()
        model_cfg.mm_preprocessor.diffusion_config = DiffusionConfig(
            block_size=4, noise_lower_bound=0.3, noise_upper_bound=0.8, noise_type="uniform",
            mask_token_id=int(checkpoint.split("mask")[1].split("/")[0]))
        return model_cfg
    monkeypatch.setattr(module, "load_model_config", load_model_config)

    module.runs = []
    module.metrics = {
        "local_arness@1": 0.75, "local_arness@3": 0.5,
        "global_arness@1": 0.875, "global_arness@3": 1.0,
    }

    def run(evaluator):
        module.runs.append(evaluator)
        return {f"caption_qa/{k}": v for k, v in module.metrics.items()}
    monkeypatch.setattr(ModelEvaluator, "run", run)
    return module


def test_script_decodes_every_checkpoint_one_token_per_pass(script, monkeypatch, capsys):
    checkpoints = ["mask7/step100", "mask9/step200"]
    monkeypatch.setattr(sys, "argv", ["eval_arness.py", *checkpoints, "--ks=1,3", "--seed=5"])
    script.main()

    assert len(script.runs) == 2
    for evaluator, mask_id in zip(script.runs, [7, 9]):
        evaluation = evaluator.config.evaluations[0]
        assert evaluation.data.dataset == "caption_qa"
        assert evaluation.data.split == "all"
        assert evaluation.remasking.remasking_type == "top_k"
        assert evaluation.remasking.top_k == 1
        assert evaluation.remasking.mask_id == mask_id
        assert evaluation.generative_evaluator.arness_ks == [1, 3]
        assert evaluator.config.seed == 5  # pass-through overrides reach the EvalConfig
    # The eval name keeps the results apart from eval_molmo2.py's own top-1 captions, which
    # have no unmasking passes
    assert [os.path.basename(e.get_save_dir(e.config.evaluations[0])) for e in script.runs] == [
        "predictions-ck100-caption_qa-all-top_1-arness",
        "predictions-ck200-caption_qa-all-top_1-arness",
    ]

    table = [line.split() for line in capsys.readouterr().out.splitlines()[-4:]]
    assert table[0] == ["checkpoint", "block", "local@1", "local@3", "global@1", "global@3"]
    assert table[1:3] == [
        [checkpoint, "4", "0.750", "0.500", "0.875", "1.000"] for checkpoint in checkpoints]
    floors = [random_order_arness(4, k) for k in (1, 3)]
    assert table[3] == ["random", "order", "inside", "every", "block", "4"] + [
        f"{value:.3f}" for value in [floors[0][0], floors[1][0], floors[0][1], floors[1][1]]]


def test_script_rejects_cached_results_without_the_requested_ks(script, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["eval_arness.py", "mask7/step100", "--ks=1,2"])
    with pytest.raises(ValueError, match="--overwrite"):
        script.main()


def test_script_rejects_k_below_one(script, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["eval_arness.py", "mask7/step100", "--ks=0,1"])
    with pytest.raises(SystemExit):
        script.main()
    assert not script.runs

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fodi.config import DiffusionConfig
from fodi.diffusion.diffusion_molmo2 import DiffusionMolmo2
from fodi.diffusion.remaskers import ThresholdRemasker, TopKRemasker
from fodi.models.model import OLMoOutput
from fodi.preprocessing.text_preprocessor import SEC_BOS, SEC_PROMPT

BLOCK_SIZE = 4
N_LAYERS = 2
VOCAB_SIZE = 20
MASK = VOCAB_SIZE - 1
EOS = 2
TOK = 8
PROMPT_LEN = 6  # (6 - 1) % 4 == 1, so the first block starts with one prompt token


class StubDiffusionModel:
    """Duck-typed stand-in for DiffusionMolmo2 inside `generate`: every forward pass
    returns logits whose argmax is `schedule[block_idx][sample_idx]` at all positions.
    With k == BLOCK_SIZE the sampler unmasks a whole block per pass, so the call
    index equals the block index."""

    def __init__(self, schedule):
        self.schedule = schedule
        self.calls = 0
        self.bias_shapes = []
        self.diffusion_config = DiffusionConfig(
            block_size=BLOCK_SIZE, noise_lower_bound=0.3, noise_upper_bound=0.8,
            noise_type="uniform", mask_token_id=MASK)
        self.config = SimpleNamespace(llm=SimpleNamespace(n_layers=N_LAYERS))
        self.transformer = SimpleNamespace(
            wte=SimpleNamespace(embedding=torch.zeros(1, dtype=torch.float32))
        )

    def embedding_dtype(self):
        return torch.float32

    def __call__(self, input_ids, attention_bias=None, position_ids=None, kv_cache=None,
                 num_last_logits=None, **kwargs):
        batch_size = input_ids.shape[0]
        total_len = kv_cache.length + input_ids.shape[1]
        assert attention_bias.shape[3] == total_len
        assert attention_bias.shape[2] in (input_ids.shape[1], total_len)
        self.bias_shapes.append(tuple(attention_bias.shape))
        block_tokens = self.schedule[min(self.calls, len(self.schedule) - 1)]
        self.calls += 1
        assert self.calls < 100, "generate does not terminate"

        logits = torch.zeros(batch_size, num_last_logits, VOCAB_SIZE)
        for i, token in enumerate(block_tokens):
            logits[i, :, token] = 5.0
        return OLMoOutput(logits=logits, attn_key_values=None, hidden_states=None)


class RampStubDiffusionModel(StubDiffusionModel):
    """Sample 0 is the more confident the later the position, sample 1 the earlier"""

    def __call__(self, input_ids, num_last_logits=None, **kwargs):
        output = super().__call__(input_ids, num_last_logits=num_last_logits, **kwargs)
        ramp = torch.arange(num_last_logits, dtype=torch.float32)
        output.logits[0, :, TOK] += ramp
        output.logits[1, :, TOK] -= ramp
        return output


def make_batch():
    input_ids = torch.full((2, PROMPT_LEN), 5, dtype=torch.long)
    input_ids[:, 0] = 1  # BoS
    # Sample 0's prompt ends with an EoS-valued token, which lands inside the first
    # generated block and must not count as a generated EoS
    input_ids[0, -1] = EOS
    section_types = torch.full((2, PROMPT_LEN), SEC_PROMPT, dtype=torch.long)
    section_types[:, 0] = SEC_BOS
    return {
        "input_ids": input_ids,
        "section_types": section_types,
        "subsegment_ids": torch.zeros((2, PROMPT_LEN), dtype=torch.long),
        "position_ids": torch.arange(PROMPT_LEN, dtype=torch.long)[None, :].repeat(2, 1),
    }


def run_generate(schedule, max_steps=16, k=BLOCK_SIZE, sampler=None):
    stub = StubDiffusionModel(schedule)
    if sampler is None:
        sampler = TopKRemasker(k=k, eos_id=EOS, mask_id=MASK)
    output = DiffusionMolmo2.generate(stub, make_batch(), max_steps=max_steps, sampler=sampler)
    return stub, output


def test_stops_once_every_sample_has_eos():
    # Sample 1 finishes in block 1, sample 0 in block 2 (where sample 1 emits no EoS,
    # so its earlier EoS must be remembered across blocks)
    stub, output = run_generate([(TOK, TOK), (TOK, EOS), (EOS, TOK)])

    assert stub.calls == 3  # blocks 0-2, not the max of 5
    assert output.token_ids[0].tolist() == [TOK] * 3 + [TOK] * 4 + [EOS] * 4
    assert output.token_ids[1].tolist() == [TOK] * 3 + [EOS] * 4 + [TOK] * 4


def test_prompt_tail_eos_does_not_stop_generation():
    # Sample 0's prompt-tail EoS sits in block 0; if it were counted as generated,
    # generation would stop after block 1 (both samples "have" EoS) instead of block 2
    stub, _ = run_generate([(TOK, TOK), (TOK, EOS), (EOS, TOK)])
    assert stub.calls == 3


def test_runs_to_max_steps_without_eos():
    stub, output = run_generate([(TOK, TOK)], max_steps=16)

    assert stub.calls == 16 // BLOCK_SIZE + 1
    assert all(len(ids) == stub.calls * BLOCK_SIZE - 1 for ids in output.token_ids)


@pytest.mark.parametrize("sampler", [
    TopKRemasker(k=1, eos_id=EOS, mask_id=MASK),
    ThresholdRemasker(threshold=0.85, k=1, eos_id=EOS, mask_id=MASK),
])
def test_a_model_that_prefers_the_mask_token_terminates(sampler):
    # Sample 0's most likely token is MASK at every position; writing it back would
    # leave the position masked and the block unfinished forever
    stub, output = run_generate([(MASK, TOK)], max_steps=8, sampler=sampler)

    assert stub.calls <= (8 // BLOCK_SIZE + 1) * BLOCK_SIZE
    assert all(MASK not in ids.tolist() for ids in output.token_ids)
    assert output.token_ids[1].tolist() == [TOK] * 11


def test_bias_shapes_per_block():
    # After the prefill the bias holds only the rows for the (finished block, new masked
    # block) query positions, over the keys written so far
    stub, _ = run_generate([(TOK, TOK), (TOK, EOS), (EOS, TOK)])
    assert stub.bias_shapes == [(2, 1, 9, 9), (2, 1, 8, 13), (2, 1, 8, 17)]


def test_midblock_passes():
    # k=2 needs two sampling passes per block, exercising the mid-block passes that see only
    # the current (still masked) block's rows
    stub, output = run_generate([(TOK, TOK)], max_steps=8, k=2)

    assert stub.calls == 6  # 2 passes per block, 3 blocks (max_steps // BLOCK_SIZE + 1)
    assert stub.bias_shapes == [
        (2, 1, 9, 9),  # prefill
        (2, 1, 4, 9),  # mid-block of block 0
        (2, 1, 8, 13),  # first pass after block 0 finished
        (2, 1, 4, 13),
        (2, 1, 8, 17),
        (2, 1, 4, 17),
    ]
    assert all(ids.tolist() == [TOK] * 11 for ids in output.token_ids)


def test_unmasked_per_pass_leaves_out_the_blocks_after_a_rows_eos():
    # Sample 1 ends in block 1, but the batch decodes block 2 for sample 0; a batch of one
    # would have stopped, so the block is not counted for sample 1
    _, output = run_generate([(TOK, TOK), (TOK, EOS), (EOS, TOK)])

    assert output.unmasked_per_pass[0].tolist() == [3, 4, 4]
    assert output.unmasked_per_pass[1].tolist() == [3, 4]


def test_unmasked_per_pass_leaves_out_a_rows_finished_block():
    # Sample 0 clears the threshold everywhere and finishes each block in one pass; sample 1
    # prefers MASK, has no allowed token above it and unmasks one position per pass, so the
    # batch waits for it while sample 0's block is already finished
    sampler = ThresholdRemasker(threshold=0.85, k=1, eos_id=EOS, mask_id=MASK)
    stub, output = run_generate([(TOK, MASK)], max_steps=8, sampler=sampler)

    assert stub.calls == 3 + 4 + 4
    assert output.unmasked_per_pass[0].tolist() == [3, 4, 4]
    assert output.unmasked_per_pass[1].tolist() == [1] * 11
    assert [counts.sum() for counts in output.unmasked_per_pass] == [len(ids) for ids in output.token_ids]


def test_unmask_pass_orders_the_generated_tokens():
    # One token per pass: sample 0 fills every block from its last position to its first,
    # sample 1 from its first to its last. The first block starts with one prompt token
    stub = RampStubDiffusionModel([(TOK, TOK)])
    sampler = TopKRemasker(k=1, eos_id=EOS, mask_id=MASK)
    output = DiffusionMolmo2.generate(stub, make_batch(), max_steps=8, sampler=sampler)

    assert stub.calls == 3 + 4 + 4
    assert output.unmask_pass[0].argsort().tolist() == [2, 1, 0, 6, 5, 4, 3, 10, 9, 8, 7]
    assert output.unmask_pass[1].argsort().tolist() == list(range(11))


def test_unmask_pass_is_shared_by_the_tokens_of_one_pass():
    # Sample 0 unmasks a whole block in the block's first pass and waits for sample 1,
    # which unmasks one position per pass
    sampler = ThresholdRemasker(threshold=0.85, k=1, eos_id=EOS, mask_id=MASK)
    _, output = run_generate([(TOK, MASK)], max_steps=8, sampler=sampler)

    _, block_of_pass = np.unique(output.unmask_pass[0], return_inverse=True)
    assert block_of_pass.tolist() == [0] * 3 + [1] * 4 + [2] * 4
    assert len(set(output.unmask_pass[1].tolist())) == 11
    # The passes are those of the batch: sample 0's second block comes with the first token
    # of sample 1's second block
    assert output.unmask_pass[0][3] == output.unmask_pass[1][3:7].min()

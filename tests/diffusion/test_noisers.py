import numpy as np
import torch

from fodi.config import DiffusionConfig
from fodi.data.dynamic_packer import EXAMPLE_SUBSEGMENT_INCREMENT
from fodi.diffusion.noisers import MASK_TOKEN_ID, ComplementaryNoiser, UniformNoiser
from fodi.preprocessing.text_preprocessor import (
    SEC_NOISE_RESPONSE, SEC_PROMPT, TextPreprocessorConfig, noised_runs)

EOS = 2


class FakeTokenizer:
    bos_token_id = 1
    eos_token_id = EOS
    image_prompt_token_id = 200
    image_end_token_id = 201
    image_start_token_id = 202
    image_col_token_id = 203
    image_patch_token_id = 204
    image_low_res_token_id = 205

    def encode(self, text):
        return [10 + (ord(c) % 50) for c in text]


def make_batch(rows):
    """Collate rows of examples that are packed into one sequence each, padded with -1"""
    keys = ["input_tokens", "target_tokens", "loss_masks", "section_types",
            "subsegment_ids", "position_ids"]
    packed = []
    for examples in rows:
        row = {k: [] for k in keys}
        for example_ix, example in enumerate(examples):
            for k in keys:
                values = example[k]
                if k == "subsegment_ids":
                    values = values + example_ix * EXAMPLE_SUBSEGMENT_INCREMENT
                row[k].append(values)
        packed.append({k: np.concatenate(v) for k, v in row.items()})

    seq_len = max(len(row["input_tokens"]) for row in packed)
    batch = {}
    for k in keys:
        padded = [np.pad(row[k], [0, seq_len - len(row[k])], constant_values=-1) for row in packed]
        batch[k] = torch.as_tensor(np.stack(padded))
    batch["input_ids"] = batch.pop("input_tokens").long()
    batch["labels"] = batch.pop("target_tokens").long()
    return batch


def test_the_inverted_copy_reports_its_own_noise_level():
    primary, secondary = [SEC_NOISE_RESPONSE] * 3, [SEC_NOISE_RESPONSE + 1] * 3
    section_types = torch.tensor([
        primary + secondary,
        # The collator cut the second copy: nothing is inverted in this row
        primary + secondary[:2] + [-1],
    ])
    batch = {
        "input_ids": torch.full_like(section_types, 10),
        "section_types": section_types,
    }
    noising_mask = section_types >= SEC_NOISE_RESPONSE
    config = DiffusionConfig(
        block_size=1, noise_lower_bound=0.8, noise_upper_bound=0.8, noise_type="complementary",
        num_noised_repetitions=2)

    noised, noise_level = ComplementaryNoiser(config)(batch, noising_mask)

    # A token is masked with probability 1 - level: 0.2 in the first copy, which leaves
    # 0.8 for the copy that is masked wherever the first one is not
    assert torch.allclose(noise_level[0], torch.tensor([0.8] * 3 + [0.2] * 3))
    assert torch.allclose(noise_level[1, :5], torch.tensor([0.8] * 5))
    masked = noised == MASK_TOKEN_ID
    assert torch.equal(masked[0, :3], ~masked[0, 3:])


def test_complementary_copies_are_complementary_turn_by_turn():
    """On a three-turn conversation every turn's second copy is masked exactly where its
    first copy is not; a row cut inside its last copies falls back to independent noise"""
    config = DiffusionConfig(
        block_size=4, noise_lower_bound=0.5, noise_upper_bound=0.5,
        noise_type="complementary", num_noised_repetitions=2)
    preprocessor = TextPreprocessorConfig(diffusion_config=config).build_text_preprocessor(
        FakeTokenizer(), None)
    batch = make_batch([[preprocessor.tokenize_and_interleave(
        ["hi", "a cat", "and that?", "a big dog", "why?", "because"], [np.array([204, 204, 204])])]])
    noising_mask = batch["loss_masks"] > 0
    torch.manual_seed(0)
    noised, level = ComplementaryNoiser(config)(batch, noising_mask)
    masked = noised == config.mask_token_id
    sections = batch["section_types"][0].numpy()
    copies = noised_runs(sections, np.ones(len(sections), dtype=bool))
    assert len(copies) == 6
    for (first_start, first_end), (second_start, second_end) in zip(copies[::2], copies[1::2]):
        first, second = slice(first_start, first_end), slice(second_start, second_end)
        assert torch.equal(masked[0, first], ~masked[0, second] & noising_mask[0, second])
        assert torch.all(level[0, first] == 0.5) and torch.all(level[0, second] == 0.5)
    assert masked[0, noising_mask[0]].sum() == noising_mask[0].sum() // 2

    # Cut inside the last turn's second copy: the copy counts of the row differ, so
    # nothing is inverted and every copy reports the row's level
    cut = {k: v[:, :-3] for k, v in batch.items()}
    torch.manual_seed(0)
    noised, level = ComplementaryNoiser(config)(cut, cut["loss_masks"] > 0)
    masked = noised == config.mask_token_id
    first_start, first_end = copies[0]
    second_start, second_end = copies[1]
    assert not torch.equal(masked[0, first_start:first_end], ~masked[0, second_start:second_end])
    assert torch.all(level == 0.5)


def test_uniform_draws_a_level_per_copy_of_every_example():
    # One row: a prompt, then two packed examples (subsegments 0 and 7) of two noised
    # copies with eight tokens each. Every (example, copy) draws its own level t,
    # reports it on its tokens and masks each of them at its own 1 - t; the copies
    # are independent draws, not complements
    copy_a, copy_b = [SEC_NOISE_RESPONSE] * 8, [SEC_NOISE_RESPONSE + 1] * 8
    section_types = torch.tensor([[SEC_PROMPT] * 2 + (copy_a + copy_b) * 2])
    batch = {
        "input_ids": torch.full_like(section_types, 10),
        "section_types": section_types,
        "subsegment_ids": torch.tensor([[0] * 18 + [7] * 16], dtype=torch.int32),
    }
    noising_mask = section_types >= SEC_NOISE_RESPONSE
    noiser = UniformNoiser(DiffusionConfig(
        block_size=1, noise_lower_bound=0.2, noise_upper_bound=0.8, noise_type="uniform",
        num_noised_repetitions=2))
    # The spans of (example a, copy 1), (a, 2), (b, 1), (b, 2)
    spans = [slice(2 + 8 * i, 10 + 8 * i) for i in range(4)]

    torch.manual_seed(0)
    levels, fractions, complements = [], [], 0
    for _ in range(1000):
        noised, level = noiser(batch, noising_mask)
        masked = (noised == MASK_TOKEN_ID).float()
        assert not masked[0, :2].any()
        for span in spans:
            assert torch.all(level[0, span] == level[0, span.start])
        levels.append(torch.stack([level[0, span.start] for span in spans]))
        fractions.append(torch.stack([masked[0, span].mean() for span in spans]))
        complements += int(torch.equal(masked[0, spans[0]], 1 - masked[0, spans[1]]))
    levels, fractions = torch.stack(levels), torch.stack(fractions)

    assert levels.min() < 0.25 and levels.max() > 0.75
    # Continuous draws: the copies of an example, or the two examples, agree only by chance
    assert (levels[:, 0] != levels[:, 1]).float().mean() > 0.95
    assert (levels[:, 0] != levels[:, 2]).float().mean() > 0.95
    assert complements < 100
    assert abs((fractions - (1 - levels)).mean()) < 0.02
    own = torch.corrcoef(torch.stack([fractions[:, 0], 1 - levels[:, 0]]))[0, 1]
    other = torch.corrcoef(torch.stack([fractions[:, 0], 1 - levels[:, 1]]))[0, 1]
    assert own > 0.5 and abs(other) < 0.15

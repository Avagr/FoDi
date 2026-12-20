"""The diffusion layout of multi-turn conversations (`tokenize_message`): every assistant
turn is padded to the block grid and followed by its noised copies, a prompt for inference
pads its history without copies, and a conversation that does not fit loses whole turns"""
import numpy as np
import pytest

from fodi.config import DiffusionConfig
from fodi.preprocessing.text_preprocessor import (
    SEC_BOS, SEC_CLEAN_RESPONSE, SEC_MULTIMODAL, SEC_NOISE_RESPONSE, SEC_PROMPT,
    TextPreprocessorConfig)
from tests.preprocessing.test_stored_token_labels import FakeTokenizer

BLOCK = 4
EOS = FakeTokenizer.eos_token_id
IMAGE = [np.array([202, 204, 204, 204, 201])]
TWO_TURNS = ["what is this?", "a cat", "and that?", "a big dog"]
THREE_TURNS = TWO_TURNS + ["why?", "because"]


class MarkerTokenizer(FakeTokenizer):
    """`#` is the image marker"""

    def encode(self, text):
        return [self.image_prompt_token_id if c == "#" else 10 + ord(c) % 50 for c in text]


def preprocess(messages, mm_tokens=(), max_seq_len=None, tokenizer=None, **config):
    preprocessor = TextPreprocessorConfig(
        diffusion_config=DiffusionConfig(
            block_size=BLOCK, noise_lower_bound=0.3, noise_upper_bound=0.8,
            noise_type="complementary", num_noised_repetitions=2),
        **config).build_text_preprocessor(tokenizer or FakeTokenizer(), max_seq_len)
    return preprocessor.tokenize_and_interleave(messages, [np.array(x) for x in mm_tokens])


def runs(sections):
    """`(section type, start, end)` of the maximal runs of equal section type"""
    out = []
    start = 0
    for i in range(1, len(sections) + 1):
        if i == len(sections) or sections[i] != sections[start]:
            out.append((int(sections[start]), start, i))
            start = i
    return out


def assert_same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        assert np.array_equal(a[k], b[k]), k


def test_every_turn_is_padded_to_the_grid_and_followed_by_its_copies():
    out = preprocess(TWO_TURNS)
    sections, tokens, positions, loss = (
        out[k] for k in ["section_types", "input_tokens", "position_ids", "loss_masks"])
    P, R, N0, N1 = SEC_PROMPT, SEC_CLEAN_RESPONSE, SEC_NOISE_RESPONSE, SEC_NOISE_RESPONSE + 1
    assert [section for section, _, _ in runs(sections)] == [SEC_BOS, P, R, N0, N1, P, R, N0, N1]

    text_count = 0
    for section, start, end in runs(sections):
        if section == SEC_BOS:
            continue
        if section < SEC_NOISE_RESPONSE:
            text_count += end - start
        if section == R:
            # The response ends on the block grid: its EOS followed by EOS padding
            assert text_count % BLOCK == 0
            assert tokens[end - 1] == EOS
            assert np.all(loss[start:end] == 0)
        if section >= SEC_NOISE_RESPONSE:
            # A copy repeats the clean tokens right before the copies of its turn, with
            # their positions; the prompt tail that completes the first block has no loss
            length = end - start
            clean_end = start if section == N0 else start - length
            clean = slice(clean_end - length, clean_end)
            assert tokens[start:end].tolist() == tokens[clean].tolist()
            assert positions[start:end].tolist() == positions[clean].tolist()
            assert (loss[start:end] > 0).tolist() == (sections[clean] == R).tolist()
            assert length % BLOCK == 0
    # The first answer plus its EOS is 6 tokens after 13 prompt tokens: padded by one to two
    # blocks, copied with the prompt tail that opens its first block; the second answer plus
    # its EOS is 10 tokens after 9 prompt tokens: padded by one to three blocks
    assert [(end - start) for section, start, end in runs(sections) if section >= SEC_NOISE_RESPONSE] == [8, 8, 12, 12]
    assert np.all(loss[sections < SEC_NOISE_RESPONSE] == 0)
    # The clean text is numbered consecutively, the copies take no positions of their own
    clean = sections < SEC_NOISE_RESPONSE
    assert positions[clean][1:].tolist() == list(range(int(clean.sum()) - 1))


def test_three_turns_with_an_image():
    out = preprocess(THREE_TURNS, IMAGE)
    sections, positions = out["section_types"], out["position_ids"]
    assert sum(section == SEC_NOISE_RESPONSE for section, _, _ in runs(sections)) == 3
    # BoS and the five image tokens take the first positions, the clean text continues
    assert positions[:6].tolist() == list(range(6))
    clean_text = (sections == SEC_PROMPT) | (sections == SEC_CLEAN_RESPONSE)
    assert positions[clean_text].tolist() == list(range(6, 6 + int(clean_text.sum())))
    for section, start, end in runs(sections):
        if section >= SEC_NOISE_RESPONSE:
            # A copy carries the positions of the last clean tokens in front of it
            last_clean = positions[:start][clean_text[:start]]
            assert positions[start:end].tolist() == last_clean[-(end - start):].tolist()


def test_a_prompt_for_inference_pads_its_history_without_copies():
    training = preprocess(TWO_TURNS, IMAGE)
    prompt = preprocess(TWO_TURNS[:3], IMAGE)
    sections = prompt["section_types"]
    assert not (sections >= SEC_NOISE_RESPONSE).any()
    assert not prompt["loss_masks"].any()
    # The history answer is context (prompt typed) and padded to the block grid
    assert set(sections.tolist()) == {SEC_BOS, SEC_MULTIMODAL, SEC_PROMPT}
    first_answer_end = 1 + len(IMAGE[0]) + len("what is this?") + len("a cat") + 1
    assert prompt["input_tokens"][first_answer_end - 1:first_answer_end + 1].tolist() == [EOS, EOS]
    # It is the clean text of the training row up to the second answer, token for token
    clean = training["section_types"] < SEC_NOISE_RESPONSE
    for key in ["input_tokens", "position_ids"]:
        assert prompt[key].tolist() == training[key][clean][:len(prompt[key])].tolist()
    assert training["section_types"][clean][len(prompt["input_tokens"])] == SEC_CLEAN_RESPONSE


def test_last_message_loss_only_keeps_the_last_turn_layout():
    """The regime checkpoints before the per-turn copies were trained with: the earlier
    answers are unpadded context, only the last one has copies, in training and in prompts"""
    out = preprocess(["q1", "first", "q2", "second answer"], last_message_loss_only=True)
    n_context = len("q1") + len("first") + 1 + len("q2")
    assert out["section_types"].tolist() == (
        [SEC_BOS] + [SEC_PROMPT] * n_context + [SEC_CLEAN_RESPONSE] * 14
        + [SEC_NOISE_RESPONSE] * 16 + [SEC_NOISE_RESPONSE + 1] * 16)
    prompt = preprocess(["q1", "first", "q2"], last_message_loss_only=True)
    assert prompt["section_types"].tolist() == [SEC_BOS] + [SEC_PROMPT] * n_context


@pytest.mark.parametrize("mm_tokens", [(), IMAGE], ids=["text_only", "image"])
def test_a_turn_whose_copies_do_not_fit_is_dropped_with_the_turns_after_it(mm_tokens):
    """The image tokens count against the budget like the text"""
    two, three = preprocess(TWO_TURNS, mm_tokens), preprocess(THREE_TURNS, mm_tokens)
    n_two, n_three = len(two["input_tokens"]), len(three["input_tokens"])
    assert n_three > n_two
    # Exactly enough room for three turns, one token short of it, enough for two
    assert_same(preprocess(THREE_TURNS, mm_tokens, max_seq_len=n_three), three)
    assert_same(preprocess(THREE_TURNS, mm_tokens, max_seq_len=n_three - 1), two)
    assert_same(preprocess(THREE_TURNS, mm_tokens, max_seq_len=n_two), two)


def test_the_first_turn_is_kept_even_if_it_does_not_fit():
    """Left to the collator, which cuts the row and drops it when no copy token fits"""
    assert_same(preprocess(TWO_TURNS[:2], max_seq_len=5), preprocess(TWO_TURNS[:2]))


def test_a_tree_branch_counts_the_earlier_branches_against_the_budget():
    full = preprocess([TWO_TURNS, ["why", "because", "sure?", "yes"]], IMAGE)
    cut = preprocess([TWO_TURNS, ["why", "because", "sure?", "yes"]], IMAGE,
                     max_seq_len=len(full["input_tokens"]) - 1)
    assert_same(cut, preprocess([TWO_TURNS, ["why", "because"]], IMAGE))


def test_an_image_after_a_copy_is_rejected():
    with pytest.raises(ValueError, match="image comes after a noised copy"):
        preprocess(["#what is this?", "a cat", "and #that?", "a big dog"], IMAGE + IMAGE,
                   tokenizer=MarkerTokenizer())

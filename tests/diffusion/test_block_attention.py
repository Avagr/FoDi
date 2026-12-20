"""`multimodal_dialogue_block_causal` against brute-force statements of the attention rule,
on layouts of the real text preprocessor: single- and multi-turn conversations, message
trees, images, packed rows, rows cut by the collator, prompts laid out for decoding and
random layouts"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fodi.config import DiffusionConfig
from fodi.data.dynamic_packer import EXAMPLE_SUBSEGMENT_INCREMENT
from fodi.diffusion.utils import (
    DiffusionTrainer, MultimodalBlockAttentionBias, clean_counterparts,
    multimodal_dialogue_block_causal)
from fodi.preprocessing.text_preprocessor import (
    SEC_BOS, SEC_CLEAN_RESPONSE, SEC_MULTIMODAL, SEC_NOISE_RESPONSE, SEC_PROMPT,
    TextPreprocessorConfig, build_subsegment_pos_ids)
from tests.preprocessing.test_stored_token_labels import FakeTokenizer

BLOCK_SIZE = 4
CONFIG = DiffusionConfig(
    block_size=BLOCK_SIZE, noise_lower_bound=0.3, noise_upper_bound=0.8,
    noise_type="complementary", num_noised_repetitions=2)
IMAGE = [np.array([202, 204, 204, 204, 201])]
QUESTION = "what is this?"  # 13 tokens, so its last one opens the first response block
FOLLOW_UP = "and that?"  # 9 tokens after a block boundary, so its last one opens a block too
KEYS = ["section_types", "subsegment_ids", "position_ids", "loss_masks"]


def preprocess(messages, mm_tokens=(), last_message_loss_only=False, num_noised_repetitions=2):
    config = CONFIG
    if num_noised_repetitions != 2:  # complementary noising needs exactly two copies
        config = DiffusionConfig(
            block_size=BLOCK_SIZE, noise_lower_bound=0.3, noise_upper_bound=0.8,
            noise_type="uniform", num_noised_repetitions=num_noised_repetitions)
    preprocessor = TextPreprocessorConfig(
        diffusion_config=config, last_message_loss_only=last_message_loss_only,
    ).build_text_preprocessor(FakeTokenizer(), None)
    out = preprocessor.tokenize_and_interleave(messages, list(mm_tokens))
    return {k: out[k] for k in KEYS}


def pack(*examples):
    row = {k: np.concatenate([example[k] for example in examples]) for k in examples[0]}
    row["subsegment_ids"] = np.concatenate([
        example["subsegment_ids"] + i * EXAMPLE_SUBSEGMENT_INCREMENT
        for i, example in enumerate(examples)])
    return row


def image_after_the_first_text_tokens(example, n_text=3):
    """The hf_vlm chat format: the image follows the header of the user turn, not BoS"""
    sections = example["section_types"]
    image = np.flatnonzero(sections == SEC_MULTIMODAL)
    text = np.flatnonzero((sections != SEC_MULTIMODAL) & (sections != SEC_BOS))
    order = np.concatenate([[0], text[:n_text], image, text[n_text:]])
    return {k: v[order] for k, v in example.items()}


LAYOUTS = {
    "prompt_tail_in_the_first_block": lambda: preprocess([QUESTION, "a cat"]),
    "prompt_ends_on_a_block_boundary": lambda: preprocess(["what is!", "a cat"]),
    "image": lambda: preprocess([QUESTION, "a cat"], IMAGE),
    "message_tree": lambda: preprocess(
        [[QUESTION, "a cat"], ["and that", "a big dog"], ["why", "because it is"]], IMAGE),
    # Every assistant turn has its noised copies right after it
    "multi_turn": lambda: preprocess([QUESTION, "a cat", FOLLOW_UP, "a big dog"], IMAGE),
    "three_turns_text_only": lambda: preprocess(
        ["hi", "a cat", FOLLOW_UP, "a big dog", "why?", "because"]),
    "multi_turn_without_a_second_prompt": lambda: preprocess([QUESTION, "a cat", "", "a dog"]),
    "tree_of_conversations": lambda: preprocess(
        [[QUESTION, "a cat", FOLLOW_UP, "a dog"], ["why", "because", "sure?", "yes"]], IMAGE),
    # `last_message_loss_only`: the first response is unpadded context without copies
    "last_turn_only": lambda: preprocess(
        [QUESTION, "a cat", FOLLOW_UP, "a big dog"], IMAGE, last_message_loss_only=True),
    "one_copy": lambda: preprocess(
        [QUESTION, "a cat", FOLLOW_UP, "a big dog"], IMAGE, num_noised_repetitions=1),
    "three_copies": lambda: preprocess(
        [QUESTION, "a cat", FOLLOW_UP, "a big dog"], num_noised_repetitions=3),
    "packed": lambda: pack(
        preprocess([QUESTION, "a cat"], IMAGE),
        preprocess([["what is!", "a big dog"], [QUESTION, "a cat"]], IMAGE),
        preprocess(["text only", "yes"]),
        preprocess([QUESTION, "a cat", FOLLOW_UP, "a big dog", "why?", "because"], IMAGE)),
    "image_inside_the_text": lambda: pack(
        image_after_the_first_text_tokens(preprocess([QUESTION, "a cat"], IMAGE)),
        image_after_the_first_text_tokens(preprocess([QUESTION, "a big dog"], IMAGE)),
        image_after_the_first_text_tokens(preprocess(["why", "because"], IMAGE), n_text=1),
        image_after_the_first_text_tokens(
            preprocess([QUESTION, "a cat", FOLLOW_UP, "a big dog"], IMAGE))),
}


def expected_mask(row):
    """Who sees whom, stated token by token

    - Everything sees the BoS and the image of its example.
    - Clean text is block causal within its conversation.
    - A token of a noised copy stands for the clean token with its position id. It sees the
      clean text of the blocks before that token's block, and the tokens of its own copy
      that stand for the same block. Nothing else sees a noised token.
    """
    sections, subsegments, positions = (
        row[k].tolist() for k in ["section_types", "subsegment_ids", "position_ids"])
    n = len(sections)
    is_clean_text = [s in (SEC_PROMPT, SEC_CLEAN_RESPONSE) for s in sections]
    is_noised = [s >= SEC_NOISE_RESPONSE for s in sections]

    block = [None] * n
    for subsegment in set(subsegments):
        clean = [i for i in range(n) if is_clean_text[i] and subsegments[i] == subsegment]
        block_of_position = {positions[i]: rank // BLOCK_SIZE for rank, i in enumerate(clean)}
        for i in range(n):
            if subsegments[i] == subsegment and (is_clean_text[i] or is_noised[i]):
                block[i] = block_of_position[positions[i]]

    mask = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(n):
            if subsegments[i] // EXAMPLE_SUBSEGMENT_INCREMENT != \
                    subsegments[j] // EXAMPLE_SUBSEGMENT_INCREMENT:
                continue
            if sections[j] == SEC_BOS:
                mask[i, j] = True
            elif sections[j] == SEC_MULTIMODAL:
                mask[i, j] = sections[i] != SEC_BOS
            elif block[i] is None or subsegments[i] != subsegments[j]:
                continue
            elif is_noised[i]:
                if is_noised[j]:
                    mask[i, j] = sections[i] == sections[j] and block[i] == block[j]
                else:
                    mask[i, j] = block[j] < block[i]
            else:
                mask[i, j] = is_clean_text[j] and block[j] <= block[i]
    return mask


def as_batch(rows):
    """The rows padded with -1 to one length, as tensors"""
    seq_len = max(len(row["section_types"]) for row in rows)
    return {k: torch.as_tensor(np.stack([
        np.pad(row[k], [0, seq_len - len(row[k])], constant_values=-1) for row in rows]))
        for k in ["section_types", "subsegment_ids", "position_ids"]}


def build_mask(rows):
    """The builder's mask of every row of a batch padded with -1, without the padding"""
    batch = as_batch(rows)
    masks = multimodal_dialogue_block_causal(
        batch["section_types"], batch["subsegment_ids"], batch["position_ids"], BLOCK_SIZE).numpy()
    return [mask[:len(row["section_types"]), :len(row["section_types"])]
            for mask, row in zip(masks, rows)]


@pytest.mark.parametrize("layout", LAYOUTS)
def test_mask_follows_the_rule(layout):
    row = LAYOUTS[layout]()
    mask, = build_mask([row])
    assert np.array_equal(mask, expected_mask(row))


def test_rows_of_a_batch_do_not_affect_each_other():
    rows = [layout() for layout in LAYOUTS.values()]
    for row, mask in zip(rows, build_mask(rows)):
        assert np.array_equal(mask, expected_mask(row))


# --------------------------------------------------------------------------- turn by turn


def conversation_turns(sections, indices):
    """The turns of the conversation at `indices` (one subsegment, in order): per turn the
    indices of its clean text (prompt, response, padding) and the index ranges of its copies.
    A clean run (prompt or response) starts a new turn once the current turn has a response
    or copies; a response run after a prompt run, or a prompt run split by an image, extends
    the current turn."""
    turns = []
    run_start = 0
    for i in range(1, len(indices) + 1):
        if i < len(indices) and sections[indices[i]] == sections[indices[run_start]] \
                and indices[i] == indices[i - 1] + 1:
            continue
        run = list(indices[run_start:i])
        run_start = i
        section = sections[run[0]]
        if section >= SEC_NOISE_RESPONSE:
            turns[-1]["copies"].append(run)
        elif not turns or turns[-1]["copies"] or turns[-1]["response"]:
            turns.append({"clean": run, "copies": [], "response": section == SEC_CLEAN_RESPONSE})
        else:
            turns[-1]["clean"] += run
            turns[-1]["response"] |= section == SEC_CLEAN_RESPONSE
    return turns


@pytest.mark.parametrize("layout", LAYOUTS)
def test_turns_see_only_their_history(layout):
    """Stated per turn, independently of blocks and position ids: a copy is seen by nothing
    but itself; a copy and the clean text of a turn see every clean token of the earlier
    turns and none of the later ones; a copy never sees its own clean version or a later
    clean token of its turn"""
    row = LAYOUTS[layout]()
    mask, = build_mask([row])
    sections, subsegments, positions = (row[k] for k in ["section_types", "subsegment_ids", "position_ids"])
    text = (sections == SEC_PROMPT) | (sections == SEC_CLEAN_RESPONSE) | (sections >= SEC_NOISE_RESPONSE)
    copies_checked = 0
    for subsegment in np.unique(subsegments[text]):
        turns = conversation_turns(sections, np.flatnonzero(text & (subsegments == subsegment)))
        for k, turn in enumerate(turns):
            earlier = [i for t in turns[:k] for i in t["clean"]]
            later = [i for t in turns[k + 1:] for i in t["clean"]]
            own = np.array(turn["clean"])
            for copy in turn["copies"]:
                others = np.ones(len(sections), dtype=bool)
                others[copy] = False
                assert not mask[others][:, copy].any(), "something outside a copy sees it"
                for i in copy:
                    assert mask[i, earlier].all(), "a copy misses an earlier turn"
                    assert not mask[i, later].any(), "a copy sees a later turn"
                    assert not mask[i, own[positions[own] >= positions[i]]].any(), \
                        "a copy sees its clean version or a later token of its turn"
                copies_checked += 1
            for i in turn["clean"]:
                assert mask[i, earlier].all(), "clean text misses an earlier turn"
                assert not mask[i, later].any(), "clean text sees a later turn"
    assert copies_checked >= 2


def random_conversation(rng, n_turns, shortest_first_prompt):
    def text(shortest, longest):
        return "".join(rng.choice(list("abcdefgh ?!"), rng.integers(shortest, longest + 1)))

    messages = []
    for turn in range(n_turns):
        messages.append(text(shortest_first_prompt if turn == 0 else 0, 9))
        messages.append(text(1, 9))
    return messages


def random_row(rng):
    """One or two packed examples, each a conversation of up to three turns or a tree of
    two such conversations, with or without an image (in the Molmo2 or the hf_vlm place),
    and possibly cut by the collator"""
    examples = []
    for _ in range(rng.integers(1, 3)):
        image = IMAGE if rng.random() < 0.5 else ()
        if rng.random() < 0.3:
            branches = [random_conversation(rng, rng.integers(1, 4), shortest_first_prompt=1)
                        for _ in range(2)]
            example = preprocess(branches, image)
        elif image and rng.random() < 0.3:
            # The image after the 3 header tokens of the user turn: the first prompt has to
            # keep it out of the prompt tail (at most 3 tokens) that the copies mirror
            example = image_after_the_first_text_tokens(preprocess(
                random_conversation(rng, rng.integers(1, 4), shortest_first_prompt=6), image))
        else:
            example = preprocess(
                random_conversation(rng, rng.integers(1, 4), shortest_first_prompt=rng.integers(0, 2)),
                image)
        examples.append(example)
    row = pack(*examples)
    if rng.random() < 0.5:
        length = int(rng.integers(1, len(row["section_types"]) + 1))
        row = {k: v[:length] for k, v in row.items()}
    return row


def test_random_layouts_follow_the_rule():
    rng = np.random.default_rng(0)
    rows = [random_row(rng) for _ in range(48)]
    for start in range(0, len(rows), 6):
        batch = rows[start:start + 6]
        for row, mask in zip(batch, build_mask(batch)):
            assert np.array_equal(mask, expected_mask(row)), row["section_types"]


@pytest.mark.parametrize("layout", [
    "prompt_tail_in_the_first_block", "message_tree", "multi_turn", "three_turns_text_only",
    "tree_of_conversations", "multi_turn_without_a_second_prompt"])
def test_a_row_cut_anywhere_does_not_leak(layout):
    """The collator cuts rows that are too long, anywhere: inside a copy, between the copies
    of a turn, inside a later turn's prompt or response"""
    row = LAYOUTS[layout]()
    expected = expected_mask(row)
    cuts = [{k: v[:length] for k, v in row.items()} for length in range(1, len(row["section_types"]))]
    # Next to a row that has all of its copies
    masks = build_mask(cuts + [LAYOUTS["prompt_ends_on_a_block_boundary"]()])
    for cut, mask in zip(cuts, masks):
        length = len(cut["section_types"])
        assert np.array_equal(mask, expected[:length, :length]), length


# --------------------------------------------------------------------------- decoding


def decode_row(prompt, decode_block_type):
    """A prompt as `generate` lays it out for its first pass: the text after BoS and image
    is completed to a whole block with MASK slots, typed `decode_block_type` with the
    prompt tail that shares the block"""
    n_text = int(np.sum(prompt["section_types"] != SEC_MULTIMODAL)) - 1
    slots = BLOCK_SIZE - n_text % BLOCK_SIZE
    row = {k: np.concatenate([v, np.full(slots, v[-1] if k != "position_ids" else 0)])
           for k, v in prompt.items()}
    row["position_ids"][-slots:] = prompt["position_ids"].max() + 1 + np.arange(slots)
    row["section_types"][-BLOCK_SIZE:] = decode_block_type
    return row


@pytest.mark.parametrize("mm_tokens", [(), IMAGE])
def test_the_first_decoded_block_is_a_noised_copy_without_a_clean_version(mm_tokens):
    """Under the block rule the block sees the same whether it is typed PROMPT or NOISED (so
    `generate` can always type it NOISED)"""
    prompt = preprocess([QUESTION], mm_tokens)
    as_prompt = decode_row(prompt, SEC_PROMPT)
    as_noised = decode_row(prompt, SEC_NOISE_RESPONSE)
    assert np.array_equal(*build_mask([as_prompt, as_noised]))


def visible_keys(row, mask_row):
    """What a query sees, as (kind, position) pairs that identify a token across layouts"""
    sections = row["section_types"]
    kinds = np.where(sections == SEC_BOS, 0, np.where(sections == SEC_MULTIMODAL, 1, 2))
    return {(int(k), int(p)) for k, p in zip(kinds[mask_row], row["position_ids"][mask_row])}


@pytest.mark.parametrize("mm_tokens", [(), IMAGE])
def test_a_multi_turn_prompt_decodes_its_next_turn_like_the_training_copy(mm_tokens):
    """The prompt `[q1, a1, q2]` laid out for the first pass of `generate` attends like the
    first block of the copies of `a2` does in training on `[q1, a1, q2, a2]`: the answer in
    the history is padded to the block grid in both, so the positions agree and the block
    sees exactly the tokens the copy saw"""
    training = preprocess([QUESTION, "a cat", FOLLOW_UP, "a big dog"], mm_tokens)
    prompt = preprocess([QUESTION, "a cat", FOLLOW_UP], mm_tokens)
    assert not (prompt["section_types"] >= SEC_NOISE_RESPONSE).any()
    assert not prompt["loss_masks"].any()
    decoding = decode_row(prompt, SEC_NOISE_RESPONSE)
    training_mask, decoding_mask = build_mask([training, decoding])

    sections = training["section_types"]
    first_copies = np.flatnonzero(sections == SEC_NOISE_RESPONSE)
    second_copy = first_copies[first_copies > np.flatnonzero(sections == SEC_NOISE_RESPONSE + 1)[0]]
    first_block = second_copy[:BLOCK_SIZE]
    n_before = len(decoding["section_types"]) - BLOCK_SIZE
    for i, j in zip(first_block, range(n_before, n_before + BLOCK_SIZE)):
        assert training["position_ids"][i] == decoding["position_ids"][j]
        assert visible_keys(training, training_mask[i]) == visible_keys(decoding, decoding_mask[j])
    # The tokens before the block attend like the clean text of the training row
    clean_prefix = np.flatnonzero(sections < SEC_NOISE_RESPONSE)[:n_before]
    for i, j in zip(clean_prefix, range(n_before)):
        assert training["position_ids"][i] == decoding["position_ids"][j]
        assert visible_keys(training, training_mask[i]) == visible_keys(decoding, decoding_mask[j])


# --------------------------------------------------------------------------- positions


def test_copies_mirror_the_response_in_front_of_them():
    P, R, N0, N1 = SEC_PROMPT, SEC_CLEAN_RESPONSE, SEC_NOISE_RESPONSE, SEC_NOISE_RESPONSE + 1
    sections = np.array([P, P, R, R, N0, N0, N1, N1, P, R, R, N0, N0, N1, N1], dtype=np.int32)
    positions = build_subsegment_pos_ids(np.zeros(len(sections), dtype=np.int32), sections)
    assert positions.tolist() == [0, 1, 2, 3, 2, 3, 2, 3, 4, 5, 6, 5, 6, 5, 6]
    # Per subsegment: a tree branch restarts the count and mirrors its own responses
    subsegments = np.array([0] * 8 + [1] * 7, dtype=np.int32)
    positions = build_subsegment_pos_ids(subsegments, sections)
    assert positions.tolist() == [0, 1, 2, 3, 2, 3, 2, 3, 0, 1, 2, 1, 2, 1, 2]


def test_a_copy_longer_than_the_clean_text_in_front_of_it_is_rejected():
    sections = np.array([SEC_PROMPT, SEC_NOISE_RESPONSE, SEC_NOISE_RESPONSE], dtype=np.int32)
    with pytest.raises(ValueError, match="mirrors the response in front of it"):
        build_subsegment_pos_ids(np.zeros(3, dtype=np.int32), sections)


def test_clean_counterparts_are_the_clean_tokens_with_the_same_position():
    row = LAYOUTS["multi_turn"]()
    batch = as_batch([row])
    clean, exists = clean_counterparts(
        batch["section_types"], batch["subsegment_ids"], batch["position_ids"])
    assert exists.all()
    sections, positions = row["section_types"], row["position_ids"]
    for i in range(len(sections)):
        j = int(clean[0, i])
        if sections[i] >= SEC_NOISE_RESPONSE:
            assert j < i and sections[j] in (SEC_PROMPT, SEC_CLEAN_RESPONSE)
            assert positions[j] == positions[i]
        else:
            assert j == i
    # The block `generate` decodes has no clean version
    decoding = as_batch([decode_row(preprocess([QUESTION]), SEC_NOISE_RESPONSE)])
    _, exists = clean_counterparts(
        decoding["section_types"], decoding["subsegment_ids"], decoding["position_ids"])
    assert exists[0, :-BLOCK_SIZE].all() and not exists[0, -BLOCK_SIZE:].any()


def test_the_trainer_rejects_a_copy_without_a_clean_version():
    """A copy with the wrong positions (the bug of the old per-turn layout) would stand for
    its own block and see the response it copies; the trainer refuses the batch instead"""
    trainer = DiffusionTrainer.__new__(DiffusionTrainer)
    trainer.attention_bias = MultimodalBlockAttentionBias(CONFIG)
    trainer.model = SimpleNamespace(embedding_dtype=lambda: torch.float32)
    batch = as_batch([LAYOUTS["multi_turn"]()])
    seq_len = batch["section_types"].shape[1]
    assert trainer._attention_kwargs(batch)["attention_bias"].shape == (1, 1, seq_len, seq_len)
    batch["position_ids"][batch["section_types"] >= SEC_NOISE_RESPONSE] += 1
    with pytest.raises(ValueError, match="no clean version"):
        trainer._attention_kwargs(batch)

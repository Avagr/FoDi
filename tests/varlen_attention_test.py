"""The flash-attn varlen plan of `fodi/nn/varlen_attention.py` reproduces Molmo2's dense
attention rule for packed rows, message trees, image blocks and padding, in all three
`bi_directional_attn` modes; on CPU through the SDPA reference path"""
import numpy as np
import pytest
import torch

from fodi.data.dynamic_packer import EXAMPLE_SUBSEGMENT_INCREMENT
from fodi.nn import varlen_attention as va
from fodi.nn.llm import LlmConfig, OLMoSequentialBlock
from fodi.preprocessing.text_preprocessor import ATTEND_ALL_SUBSEGMENT_ID
from fodi.torch_util import BufferCache

PATCH, FRAME_START, LOW_RES_START = 200, 201, 202
IMAGE_TOKENS = [PATCH, FRAME_START, LOW_RES_START]
FRAME_STARTS = [FRAME_START, LOW_RES_START]
MODES = [None, "image_tokens", "within_image"]


# ----------------------------------------------------------------------------- layouts


def _image_block(rng, seg, start=LOW_RES_START):
    n = rng.randint(1, 5)
    return [start] + [PATCH] * n, [seg] * (n + 1)


def _text(rng, seg, lo=1, hi=4):
    n = rng.randint(lo, hi)
    return list(rng.randint(1, 50, size=n)), [seg] * n


def _single_conversation(rng, n_images=1):
    """BOS (ATTEND_ALL), then per image an image block and text, all subsegment 0 (vision
    tokens take the id of the token after BOS in `tokenize_and_interleave`)"""
    ids, seg = [7], [ATTEND_ALL_SUBSEGMENT_ID]
    for _ in range(n_images):
        for part in (_image_block(rng, 0), _text(rng, 0)):
            ids += part[0]
            seg += part[1]
    return ids, seg


def _text_only(rng):
    ids, seg = [7], [ATTEND_ALL_SUBSEGMENT_ID]
    t = _text(rng, 0, 2, 6)
    return ids + t[0], seg + t[1]


def _tree(rng, n_branches, branch_images=False):
    """BOS + image block with ATTEND_ALL, then branch k with subsegment k; optionally a
    branch carries its own image block (not produced by the preprocessor, but the rule
    must hold for it too)"""
    ids, seg = [7], [ATTEND_ALL_SUBSEGMENT_ID]
    block = _image_block(rng, ATTEND_ALL_SUBSEGMENT_ID)
    ids += block[0]
    seg += block[1]
    for k in range(n_branches):
        t = _text(rng, k, 1, 5)
        ids += t[0]
        seg += t[1]
        if branch_images and rng.random() < 0.5:
            block = _image_block(rng, k, start=FRAME_START)
            ids += block[0]
            seg += block[1]
            t = _text(rng, k)
            ids += t[0]
            seg += t[1]
    return ids, seg


def _example(rng):
    kind = rng.randint(0, 5)
    if kind == 0:
        return _text_only(rng)
    if kind == 1:
        return _single_conversation(rng, n_images=1)
    if kind == 2:
        return _single_conversation(rng, n_images=2)
    if kind == 3:
        return _tree(rng, rng.randint(1, 4))
    return _tree(rng, rng.randint(2, 4), branch_images=True)


def random_batch(seed, batch_size=3, max_examples=3, seq_len=None, ones_row=False):
    """`(input_ids, subsegment_ids)` `[B, S]` int64 with -1 padding: packed examples with
    the packer's subsegment offsets, right padded to the longest row (or `seq_len`)"""
    rng = np.random.RandomState(seed)
    rows = []
    for b in range(batch_size):
        ids, seg = [], []
        for ex in range(rng.randint(1, max_examples + 1)):
            e_ids, e_seg = _example(rng)
            ids += e_ids
            seg += [s + ex * EXAMPLE_SUBSEGMENT_INCREMENT for s in e_seg]
        if ones_row and b == 0:
            seg = [1] * len(ids)  # the collator's backfill for rows without subsegments
        rows.append((ids, seg))
    S = seq_len or max(len(ids) for ids, _ in rows) + rng.randint(0, 3)
    input_ids = np.full((batch_size, S), -1, dtype=np.int64)
    subsegment_ids = np.full((batch_size, S), -1, dtype=np.int64)
    for b, (ids, seg) in enumerate(rows):
        input_ids[b, :len(ids)] = ids
        subsegment_ids[b, :len(seg)] = seg
    return input_ids, subsegment_ids


def brute_force_mask(input_ids, subsegment_ids, mode):
    """The rule of `Molmo2.forward`, written as loops"""
    ids = np.asarray(input_ids)
    B, S = ids.shape
    seg = None if subsegment_ids is None else np.asarray(subsegment_ids)
    out = np.zeros((B, S, S), dtype=bool)
    for b in range(B):
        frame = np.cumsum(np.isin(ids[b], FRAME_STARTS))
        for i in range(S):
            for j in range(S):
                if ids[b, j] == -1:
                    continue
                img_i, img_j = ids[b, i] in IMAGE_TOKENS, ids[b, j] in IMAGE_TOKENS
                bidir = img_i and img_j
                if mode == "within_image":
                    bidir = bidir and frame[j] <= frame[i]
                if mode is not None and seg is not None:
                    bidir = bidir and (seg[b, i] // EXAMPLE_SUBSEGMENT_INCREMENT
                                       == seg[b, j] // EXAMPLE_SUBSEGMENT_INCREMENT)
                if mode is None:
                    bidir = False
                allowed = j <= i or bidir
                if seg is not None:
                    allowed = allowed and seg[b, i] <= seg[b, j]
                out[b, i, j] = allowed
    return torch.from_numpy(out)


def _layout(input_ids, subsegment_ids):
    return va.layout_from_ids(input_ids, subsegment_ids, IMAGE_TOKENS, FRAME_STARTS)


def _dense(input_ids, subsegment_ids, mode):
    valid, seg, img, frame = _layout(input_ids, subsegment_ids)
    tt = lambda x: None if x is None else torch.from_numpy(np.asarray(x))
    return va.build_attention_mask(tt(valid), tt(seg), tt(img), tt(frame), mode)


# ----------------------------------------------------------------------------- tests


def test_constants_match_packer():
    assert va.EXAMPLE_SUBSEGMENT_INCREMENT == EXAMPLE_SUBSEGMENT_INCREMENT


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("seed", range(6))
def test_dense_rule_matches_brute_force(mode, seed):
    input_ids, subsegment_ids = random_batch(seed, batch_size=2)
    assert torch.equal(_dense(input_ids, subsegment_ids, mode), brute_force_mask(input_ids, subsegment_ids, mode))
    assert torch.equal(_dense(input_ids, None, mode), brute_force_mask(input_ids, None, mode))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("seed", range(12))
def test_plan_matches_dense_mask(mode, seed):
    input_ids, subsegment_ids = random_batch(seed, ones_row=seed % 3 == 0)
    for seg in (subsegment_ids, None):
        valid, seg_a, img, frame = _layout(input_ids, seg)
        plan = va.build_varlen_plan(valid, seg_a, img, frame, mode)
        dense = _dense(input_ids, seg, mode)
        got = va.plan_to_dense_mask(plan)
        v = torch.from_numpy(valid)
        assert torch.equal(got[v], dense[v]), (mode, seed)
        assert not got[~v].any()
        assert plan.num_queries == int(valid.sum())
        # Documents cover every valid query once, keys are ordered, every key is valid
        flat_q = (plan.q_b * plan.seq_len + plan.q_t).numpy()
        assert np.array_equal(np.sort(flat_q), np.flatnonzero(valid.reshape(-1)))
        assert valid.reshape(-1)[(plan.k_b * plan.seq_len + plan.k_t).numpy()].all()
        causal, bidir = plan.groups
        assert causal.q_start == 0 and causal.q_end == bidir.q_start and bidir.q_end == plan.num_queries
        assert causal.k_end == bidir.k_start and bidir.k_end == plan.num_keys
        if mode is None:
            assert bidir.n_docs == 0


def test_plan_edge_cases():
    # One row, one run, a length that is no multiple of anything
    ids = np.array([[7] + [3] * 36])
    seg = np.array([[ATTEND_ALL_SUBSEGMENT_ID] + [0] * 36])
    plan = va.build_varlen_plan(*_layout(ids, seg), mode="image_tokens")
    assert plan.groups[0].n_docs == 2 and plan.groups[1].n_docs == 0
    assert torch.equal(va.plan_to_dense_mask(plan), _dense(ids, seg, "image_tokens"))
    # A row that is only padding contributes nothing
    ids = np.array([[7, 3, 3, -1], [-1, -1, -1, -1]])
    plan = va.build_varlen_plan(*_layout(ids, None), mode=None)
    assert plan.num_queries == 3 and plan.groups[1].n_docs == 0
    assert torch.equal(va.plan_to_dense_mask(plan)[0, :3], _dense(ids, None, None)[0, :3])
    assert not va.plan_to_dense_mask(plan)[1].any()
    # Only image tokens: one bidirectional document per example
    ids = np.array([[LOW_RES_START, PATCH, PATCH, LOW_RES_START, PATCH]])
    seg = np.array([[0, 0, 0, EXAMPLE_SUBSEGMENT_INCREMENT, EXAMPLE_SUBSEGMENT_INCREMENT]])
    plan = va.build_varlen_plan(*_layout(ids, seg), mode="image_tokens")
    assert plan.groups[0].n_docs == 0 and plan.groups[1].n_docs == 2
    assert torch.equal(va.plan_to_dense_mask(plan), _dense(ids, seg, "image_tokens"))
    with pytest.raises(NotImplementedError):
        va.build_varlen_plan(*_layout(ids, seg), mode="everything")
    with pytest.raises(ValueError):
        va.build_varlen_plan(ids != -1, seg, None, None, mode="image_tokens")


def test_reference_bottom_right_alignment():
    """A causal document with more keys than queries: the flash-attn docstring example
    (seqlen_q=2, seqlen_k=5 -> rows 1 1 1 1 0 / 1 1 1 1 1)"""
    torch.manual_seed(0)
    q = torch.randn(2, 2, 8)
    k = torch.randn(5, 1, 8)
    v = torch.randn(5, 1, 8)
    group = va.VarlenGroup(True, 0, 2, 0, 5, torch.tensor([0, 2], dtype=torch.int32),
                           torch.tensor([0, 5], dtype=torch.int32), 2, 5)
    out = va._reference_group(q, k, v, group)
    mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None],
        attn_mask=mask, enable_gqa=True)[0].transpose(0, 1)
    torch.testing.assert_close(out, expected)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("seed", range(4))
def test_varlen_attention_matches_masked_sdpa(mode, seed):
    input_ids, subsegment_ids = random_batch(seed)
    valid, seg, img, frame = _layout(input_ids, subsegment_ids)
    plan = va.build_varlen_plan(valid, seg, img, frame, mode)
    dense = _dense(input_ids, subsegment_ids, mode)
    B, S = input_ids.shape
    nh, n_kv, hd = 4, 2, 8
    torch.manual_seed(seed)
    q = torch.randn(B, nh, S, hd)
    k = torch.randn(B, n_kv, S, hd)
    v = torch.randn(B, n_kv, S, hd)
    got = va.varlen_attention(q, k, v, plan).view(B, S, nh, hd)
    expected = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, attn_mask=dense[:, None], enable_gqa=True).transpose(1, 2)
    vmask = torch.from_numpy(valid)
    torch.testing.assert_close(got[vmask], expected[vmask], atol=1e-5, rtol=1e-4)
    assert not got[~vmask].any()
    with pytest.raises(RuntimeError, match="flash-attn"):
        va.varlen_attention(q, k, v, plan, use_flash=True)
    with pytest.raises(ValueError):
        va.varlen_attention(q[:, :, :-1], k, v, plan)


def _block():
    torch.manual_seed(0)
    config = LlmConfig(d_model=64, n_heads=4, n_kv_heads=2, max_sequence_length=256)
    block = OLMoSequentialBlock(0, config, BufferCache())
    block.eval()
    return block


@pytest.mark.parametrize("mode", MODES)
def test_block_plan_matches_dense_bias(mode):
    """A transformer block gives the same output from the dense bias and from the plan"""
    block = _block()
    input_ids, subsegment_ids = random_batch(mode is None and 3 or 5, batch_size=2)
    valid, seg, img, frame = _layout(input_ids, subsegment_ids)
    plan = va.build_varlen_plan(valid, seg, img, frame, mode)
    dense = _dense(input_ids, subsegment_ids, mode)
    bias = torch.where(dense[:, None], 0.0, torch.finfo(torch.float32).min)
    B, S = input_ids.shape
    torch.manual_seed(1)
    x = torch.randn(B, S, 64)
    position_ids = torch.arange(S)[None].repeat(B, 1)
    with torch.no_grad():
        out_bias, _ = block(x, attention_bias=bias, position_ids=position_ids)
        out_plan, _ = block(x, position_ids=position_ids, attn_plan=plan)
    vmask = torch.from_numpy(valid)
    torch.testing.assert_close(out_plan[vmask], out_bias[vmask], atol=1e-5, rtol=1e-4)

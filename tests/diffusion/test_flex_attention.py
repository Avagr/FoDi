"""`attention_bias_type='flex'` (docs/flex_attention.md): the block-diffusion rule as a
flex-attention `mask_mod` against the dense builder, the tile lists of the `BlockMask` as the
fused kernel reads them, flex attention against SDPA with the dense bias through a real block
and a real `DiffusionMolmo2`, and the trainer handing the model a `BlockMask`. CPU only: eager
`flex_attention` is the unfused reference and ignores the tile lists, so the fused kernel and
its backward are checked on the GPU box"""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, create_mask, noop_mask

from fodi.diffusion.diffusion_molmo2 import DiffusionMolmo2
from fodi.diffusion.utils import (
    ATTENTION_BIAS_REGISTRY, DiffusionTrainer, FlexBlockAttentionMask, MultimodalBlockAttentionBias,
    block_diffusion_mask_mod, block_layout, multimodal_dialogue_block_causal)
from fodi.models.molmo2.molmo2 import Molmo2Config
from fodi.nn.llm import LlmConfig
from tests.attention_bias_test import D_MODEL, N_HEADS, N_KV_HEADS, make_block
from tests.diffusion.test_block_attention import (
    BLOCK_SIZE, CONFIG, IMAGE, LAYOUTS, as_batch, preprocess, random_row)

VOCAB = 256


def dense_mask(batch):
    return multimodal_dialogue_block_causal(
        batch["section_types"], batch["subsegment_ids"], batch["position_ids"], BLOCK_SIZE)


def rule_inputs(batch):
    return batch["section_types"], batch["subsegment_ids"], batch["position_ids"], torch.float32


def mask_mod_as_dense(batch):
    """The mask_mod evaluated at every (query, key) pair, `(B, S, S)`"""
    layout = block_layout(
        batch["section_types"], batch["subsegment_ids"], batch["position_ids"], BLOCK_SIZE)
    batch_size, seq_len = batch["section_types"].shape
    return create_mask(block_diffusion_mask_mod(layout), batch_size, 1, seq_len,
                       seq_len, device="cpu")[:, 0]


def test_mask_mod_matches_the_dense_rule_on_every_layout():
    for name, build in LAYOUTS.items():
        batch = as_batch([build()])
        assert torch.equal(mask_mod_as_dense(batch), dense_mask(batch)), name
    # All layouts as one right-padded batch: padding sees nothing and is seen by nothing
    batch = as_batch([build() for build in LAYOUTS.values()])
    assert torch.equal(mask_mod_as_dense(batch), dense_mask(batch))


def test_mask_mod_matches_the_dense_rule_on_random_layouts():
    rng = np.random.default_rng(0)
    rows = [random_row(rng) for _ in range(24)]
    for start in range(0, len(rows), 6):
        batch = as_batch(rows[start:start + 6])
        assert torch.equal(mask_mod_as_dense(batch), dense_mask(batch))


def tiles_as_dense(block_mask: BlockMask):
    """The element-level mask the fused kernel computes from a BlockMask, `(B, S, S)`, and
    the `(B, tiles, tiles)` grid of its full tiles: a full tile is all True without evaluating
    the mask_mod, a partial tile is the mask_mod, a tile in neither list is skipped"""
    batch_size, _, q_len, kv_len = block_mask.shape
    tile_q, tile_kv = block_mask.BLOCK_SIZE
    n_q, n_kv = -(-q_len // tile_q), -(-kv_len // tile_kv)

    def grid(num_blocks, indices):
        tiles = torch.zeros(batch_size, n_q, n_kv, dtype=torch.bool)
        if num_blocks is not None:
            for b in range(batch_size):
                for q in range(n_q):
                    tiles[b, q, indices[b, 0, q, :num_blocks[b, 0, q]]] = True
        return tiles

    def per_element(tiles):
        return tiles.repeat_interleave(tile_q, 1)[:, :q_len].repeat_interleave(tile_kv, 2)[:, :, :kv_len]

    partial = grid(block_mask.kv_num_blocks, block_mask.kv_indices)
    full = grid(block_mask.full_kv_num_blocks, block_mask.full_kv_indices)
    assert not (partial & full).any()
    mask_mod = create_mask(block_mask.mask_mod, batch_size, 1, q_len, kv_len, device="cpu")[:, 0]
    return (mask_mod & per_element(partial)) | per_element(full), full


def test_the_tiles_of_the_block_mask_reproduce_the_dense_rule():
    """What the fused kernel reads: a response long enough for full 128-token tiles (clean
    text attending the clean blocks before it), next to a packed row of partial ones"""
    batch = as_batch([preprocess(["q" * 30, "r" * 400], IMAGE), LAYOUTS["packed"]()])
    block_mask = FlexBlockAttentionMask(CONFIG)(*rule_inputs(batch))
    rebuilt, full = tiles_as_dense(block_mask)
    assert full.any(), "no full tile, the long row is too short to test them"
    assert torch.equal(rebuilt, dense_mask(batch))


def test_a_block_attends_the_same_under_the_block_mask_and_the_dense_bias():
    """Through a real block with grouped-query heads: the registry's BlockMask gives the
    output of SDPA with the dense bias at every valid query. A padding query sees nothing:
    flex returns zeros there, the dense bias the mean of the values, and no loss lands on it"""
    batch = as_batch([LAYOUTS["packed"](), LAYOUTS["multi_turn"]()])
    dense = MultimodalBlockAttentionBias(CONFIG)(*rule_inputs(batch))
    block_mask = ATTENTION_BIAS_REGISTRY["flex"](CONFIG)(*rule_inputs(batch))
    assert isinstance(block_mask, BlockMask)
    assert block_mask.shape == (2, 1, *batch["section_types"].shape[1:] * 2)

    block = make_block()
    torch.manual_seed(0)
    x = torch.randn(*batch["section_types"].shape, D_MODEL)
    with torch.no_grad():
        with_bias = block(x, attention_bias=dense)[0]
        with_mask = block(x, block_mask=block_mask)[0]
    valid = batch["section_types"] != -1
    assert torch.allclose(with_mask[valid], with_bias[valid], atol=1e-5)
    assert torch.isfinite(with_mask).all()


def tiny_model(config, monkeypatch):
    """A `DiffusionMolmo2` of two real blocks and no vision backbone, with weights large
    enough for the attention pattern to show in the logits; the constructor only needs the
    tokenizer for the special token ids, which a stub provides like the fake tokenizer of the
    layout tests"""
    monkeypatch.setattr(Molmo2Config, "build_tokenizer", lambda self: SimpleNamespace(
        encode=lambda text: list(range(200, 200 + len(text.split())))))
    llm = LlmConfig(
        d_model=D_MODEL, n_heads=N_HEADS, n_kv_heads=N_KV_HEADS, n_layers=2,
        max_sequence_length=512, vocab_size=VOCAB, embedding_size=VOCAB)
    model = DiffusionMolmo2(Molmo2Config(llm=llm, vision_backbone=None), config)
    torch.manual_seed(1)
    for parameter in model.parameters():
        parameter.data.normal_(0, 0.3)
    return model.eval()


def test_the_forward_gives_the_same_logits_under_the_block_mask(monkeypatch):
    batch = as_batch([LAYOUTS["packed"](), LAYOUTS["multi_turn"]()])
    valid = batch["section_types"] != -1
    torch.manual_seed(2)
    inputs = dict(  # ordinary vocabulary ids, below the stub's special tokens
        input_ids=torch.randint(1, 200, batch["section_types"].shape).masked_fill(~valid, -1),
        position_ids=batch["position_ids"])
    model = tiny_model(CONFIG, monkeypatch)
    dense = MultimodalBlockAttentionBias(CONFIG)(*rule_inputs(batch))
    block_mask = FlexBlockAttentionMask(CONFIG)(*rule_inputs(batch))
    batch_size, seq_len = batch["section_types"].shape
    everything = create_block_mask(noop_mask, batch_size, None, seq_len, seq_len, device="cpu")
    with torch.no_grad():
        with_bias = model(attention_bias=dense, **inputs).logits
        with_mask = model(block_mask=block_mask, **inputs).logits
        unmasked = model(block_mask=everything, **inputs).logits
    assert torch.allclose(with_mask[valid], with_bias[valid], atol=1e-4)
    assert torch.isfinite(with_mask).all()
    assert not torch.allclose(unmasked[valid], with_bias[valid], atol=1e-2), "the mask has no effect"

    with pytest.raises(AssertionError, match="not both"):
        model(attention_bias=dense, block_mask=block_mask, **inputs)
    with pytest.raises(AssertionError, match="not both"):
        model(**inputs)


def test_the_trainer_hands_the_model_a_block_mask():
    trainer = DiffusionTrainer.__new__(DiffusionTrainer)
    trainer.attention_bias = FlexBlockAttentionMask(CONFIG)
    trainer.model = SimpleNamespace(embedding_dtype=lambda: torch.float32)
    batch = as_batch([LAYOUTS["multi_turn"]()])
    kwargs = trainer._attention_kwargs(batch)
    assert list(kwargs) == ["block_mask"]
    seq_len = batch["section_types"].shape[1]
    assert kwargs["block_mask"].shape == (1, 1, seq_len, seq_len)

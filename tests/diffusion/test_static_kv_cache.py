"""The static KV cache of block-diffusion decoding (docs/decode_performance.md): keys and
values written in place after the committed prefix instead of concatenated on every pass.
The passes `generate` makes (prefill, block pass, block start, block pass) give the same
logits through `kv_cache` as through the concatenated `past_key_values`, on a real tiny
model, and `generate` itself runs on it"""
import dataclasses

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import fodi.diffusion.diffusion_molmo2 as diffusion_molmo2
from fodi.diffusion.cuda_graphs import CudaGraphs
from fodi.diffusion.remaskers import ThresholdRemasker, TopKRemasker
from fodi.diffusion.utils import MultimodalBlockAttentionBias
from fodi.nn.llm import StaticKVCache
from fodi.preprocessing.text_preprocessor import SEC_BOS, SEC_NOISE_RESPONSE, SEC_PROMPT
from tests.diffusion.test_block_attention import BLOCK_SIZE, CONFIG
from tests.diffusion.test_flex_attention import VOCAB, tiny_model

MASK = VOCAB - 1
EOS = 2
TINY_CONFIG = dataclasses.replace(CONFIG, mask_token_id=MASK)


def test_update_writes_the_prepared_slots_and_commit_keeps_a_prefix():
    cache = StaticKVCache(n_layers=2, capacity=6, device=torch.device("cpu"))
    k = torch.arange(4.).view(1, 1, 4, 1)
    cache.prepare(4)
    keys, values = cache.update(0, k, -k)
    assert torch.equal(keys, k) and torch.equal(values, -k)
    assert cache.keys[1] is None, "only the written layer is allocated"

    cache.commit(2)  # the last two tokens are rewritten by the next update
    cache.prepare(3, window=6)  # a wider window shows the zero-filled slots beyond
    keys, values = cache.update(0, k[:, :, :3] + 10, -k[:, :, :3])
    assert keys[0, 0, :, 0].tolist() == [0, 1, 10, 11, 12, 0]
    assert values[0, 0, :, 0].tolist() == [0, -1, 0, -1, -2, 0]
    assert cache.keys[0].shape == (1, 1, 6, 1), "the buffer keeps its capacity"

    cache.commit(3)
    with pytest.raises(AssertionError, match="do not fit"):
        cache.prepare(2)
    with pytest.raises(AssertionError, match="not prepared"):
        cache.update(0, k[:, :, :2], k[:, :, :2])


def prompt_batch(prompt_lengths):
    """Rows of BoS + prompt tokens padded to the block grid with MASK and left-padded to a
    common length, laid out as `generate` lays out its first pass: the last block of each
    row (prompt tail plus MASK slots) is the noised block"""
    rows = []
    for length in prompt_lengths:
        padding = BLOCK_SIZE - (length - 1) % BLOCK_SIZE
        rows.append(dict(
            input_ids=[1] + [10 + i for i in range(length - 1)] + [MASK] * padding,
            section_types=[SEC_BOS] + [SEC_PROMPT] * (length - 1 - BLOCK_SIZE + padding)
                          + [SEC_NOISE_RESPONSE] * BLOCK_SIZE,
            position_ids=list(range(length + padding))))
    width = max(len(row["input_ids"]) for row in rows)
    batch = {key: torch.full((len(rows), width), -1, dtype=torch.long)
             for key in ("input_ids", "section_types", "position_ids")}
    for i, row in enumerate(rows):
        for key, values in row.items():
            batch[key][i, width - len(values):] = torch.tensor(values)
    batch["subsegment_ids"] = torch.where(batch["section_types"] == -1, -1, 0)
    return batch


@pytest.mark.parametrize("padding", [0, 5])
def test_the_cached_passes_match_the_concatenated_key_values(padding, monkeypatch):
    """`padding`: slots beyond the written ones that the cached passes attend over under a
    bias of `finfo.min`, as a CUDA graph's rounded-up window does"""
    model = tiny_model(TINY_CONFIG, monkeypatch)
    bias_fn = MultimodalBlockAttentionBias(TINY_CONFIG)
    batch = prompt_batch([7, 12])  # a prompt tail of 2 and of 3 tokens in the first block
    ids, pos = batch["input_ids"], batch["position_ids"]
    bias = bias_fn(batch["section_types"], batch["subsegment_ids"], pos, dtype=torch.float32)
    batch_size, width = ids.shape
    cache = StaticKVCache(model.config.llm.n_layers, capacity=width + 2 * BLOCK_SIZE + padding,
                          device=ids.device)

    def passes_match(input_ids, attention_bias, position_ids, past):
        window = cache.length + input_ids.shape[1] + padding
        cache.prepare(input_ids.shape[1], window)
        padded_bias = torch.full((*attention_bias.shape[:3], window), torch.finfo(torch.float32).min)
        padded_bias[..., :attention_bias.shape[3]] = attention_bias
        with torch.no_grad():
            reference = model(input_ids=input_ids, attention_bias=attention_bias,
                              position_ids=position_ids, past_key_values=past, use_cache=True,
                              num_last_logits=BLOCK_SIZE)
            cached = model(input_ids=input_ids, attention_bias=padded_bias,
                           position_ids=position_ids, kv_cache=cache, num_last_logits=BLOCK_SIZE)
        assert cached.attn_key_values is None
        assert torch.allclose(cached.logits, reference.logits, atol=1e-5)
        return reference.attn_key_values

    # The prefill, then the prompt stays and the masked block is rewritten
    kv = passes_match(ids, bias, pos, None)
    kv = [(k[:, :, :width - BLOCK_SIZE], v[:, :, :width - BLOCK_SIZE]) for k, v in kv]
    cache.commit(width - BLOCK_SIZE)

    # A block pass with one token unmasked
    block_ids, block_pos, block_bias = ids[:, -BLOCK_SIZE:].clone(), pos[:, -BLOCK_SIZE:], bias[:, :, -BLOCK_SIZE:]
    block_ids[:, -1] = 7
    passes_match(block_ids, block_bias, block_pos, kv)

    # The block start: the finished block rerun as clean context plus the new masked block,
    # under the bias rows `generate` builds; the finished block is committed afterwards
    finished = torch.full_like(block_ids, 8)
    start_ids = torch.cat([finished, torch.full_like(block_ids, MASK)], dim=1)
    start_pos = torch.cat([block_pos, block_pos + BLOCK_SIZE], dim=1)
    start_bias = torch.full((batch_size, 1, 2 * BLOCK_SIZE, width + BLOCK_SIZE),
                            torch.finfo(torch.float32).min)
    start_bias[:, :, BLOCK_SIZE:, :width] = block_bias
    start_bias[:, :, BLOCK_SIZE:, width:] = 0
    start_bias[:, :, :BLOCK_SIZE, :width] = block_bias
    kv = passes_match(start_ids, start_bias, start_pos, kv)
    kv = [(k[:, :, :width], v[:, :, :width]) for k, v in kv]
    cache.commit(BLOCK_SIZE)
    assert cache.length == width

    # A pass of the second block
    second_ids = torch.full_like(block_ids, MASK)
    second_ids[:, 0] = 9
    passes_match(second_ids, start_bias[:, :, -BLOCK_SIZE:], block_pos + BLOCK_SIZE, kv)
    assert cache.length == width, "a block pass commits nothing"


def raw_prompts(lengths):
    """Right-padded prompts of BoS and `length - 1` tokens, as the collator hands them to
    `generate`"""
    prompts = {key: torch.full((len(lengths), max(lengths)), -1, dtype=torch.long)
               for key in ("input_ids", "section_types", "position_ids")}
    for i, length in enumerate(lengths):
        prompts["input_ids"][i, :length] = torch.tensor([1] + [10 + j for j in range(length - 1)])
        prompts["section_types"][i, :length] = torch.tensor([SEC_BOS] + [SEC_PROMPT] * (length - 1))
        prompts["position_ids"][i, :length] = torch.arange(length)
    prompts["subsegment_ids"] = torch.where(prompts["section_types"] == -1, -1, 0)
    return prompts


def test_generate_runs_on_a_real_model(monkeypatch):
    model = tiny_model(TINY_CONFIG, monkeypatch)
    lengths = [7, 12]
    output = model.generate(
        raw_prompts(lengths), max_steps=2 * BLOCK_SIZE,
        sampler=TopKRemasker(k=1, eos_id=EOS, mask_id=MASK))

    for token_ids, length in zip(output.token_ids, lengths):
        # Whole blocks, the first one shared with the prompt tail
        prompt_tail = (length - 1) % BLOCK_SIZE
        assert len(token_ids) % BLOCK_SIZE == (BLOCK_SIZE - prompt_tail) % BLOCK_SIZE
        assert (token_ids != MASK).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graphs need a GPU")
@pytest.mark.parametrize("weights", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("remasker", ["top_k", "threshold"])
def test_generate_decodes_the_same_probabilities_with_cuda_graphs(weights, remasker, monkeypatch):
    """What the remasker sees, pass by pass, under bf16 autocast as in the evals: replayed
    graphs against the same passes run eagerly over the same rounded-up windows (replay
    exactness), and those against the exact windows (padding exactness). The window step
    is shrunk so that several graphs per pass kind are captured and the capacity cap is
    reached; the budget makes the loop run to the end, EOS aside"""
    monkeypatch.setattr(diffusion_molmo2, "KEY_WINDOW_STEP", 8)
    model = tiny_model(TINY_CONFIG, monkeypatch).cuda().to(weights)
    prompts = {key: value.cuda() for key, value in raw_prompts([7, 12, 9]).items()}

    def decode(**kwargs):
        if remasker == "top_k":
            sampler = TopKRemasker(k=1, eos_id=EOS, mask_id=MASK)
        else:
            sampler = ThresholdRemasker(threshold=0.5, eos_id=EOS, mask_id=MASK, k=1)
        seen, sample = [], sampler.sample

        def recording_sample(block_ids, probabilities):
            seen.append(probabilities.clone())
            return sample(block_ids, probabilities)

        sampler.sample = recording_sample
        # The evals run the dense bias on the cuDNN backend (math is disabled under
        # torchrun); force it here too, or the math kernel would be tested instead
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION), torch.autocast("cuda", dtype=torch.bfloat16):
            output = model.generate(prompts, max_steps=6 * BLOCK_SIZE, sampler=sampler, **kwargs)
        return seen, [row.tolist() for row in output.token_ids]

    graphed_probabilities, graphed_tokens = decode()
    monkeypatch.setattr(CudaGraphs, "run", lambda self, key, fn: fn().clone())  # eager, same windows
    padded_probabilities, padded_tokens = decode()
    exact_probabilities, exact_tokens = decode(cuda_graphs=False)

    assert len(graphed_probabilities) == len(padded_probabilities) == len(exact_probabilities) > 8
    assert graphed_tokens == padded_tokens == exact_tokens
    assert all(torch.equal(a, b) for a, b in zip(graphed_probabilities, padded_probabilities)), \
        "a replayed graph differs from the eager pass"
    assert all(torch.equal(a, b) for a, b in zip(padded_probabilities, exact_probabilities)), \
        "a rounded-up window differs from the exact one"

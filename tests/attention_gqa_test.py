from types import SimpleNamespace

import torch
import torch.nn.functional as F

from fodi.nn.llm import OLMoBlock


def make_qkv_mask(dtype=torch.float32):
    torch.manual_seed(0)
    batch, q_heads, kv_heads, q_len, k_len, head_dim = 2, 8, 2, 5, 13, 16
    q = torch.randn(batch, q_heads, q_len, head_dim, dtype=dtype)
    k = torch.randn(batch, kv_heads, k_len, head_dim, dtype=dtype)
    v = torch.randn(batch, kv_heads, k_len, head_dim, dtype=dtype)
    mask = torch.zeros(batch, 1, q_len, k_len, dtype=dtype)
    mask[:, :, :, :3] = torch.finfo(dtype).min
    return q, k, v, mask


def sdpa_reference(q, k, v, mask):
    n_rep = q.size(1) // k.size(1)
    k = k.repeat_interleave(n_rep, dim=1, output_size=q.size(1))
    v = v.repeat_interleave(n_rep, dim=1, output_size=q.size(1))
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask)


def test_olmo_block_sdpa_gqa_matches_repeat_interleave():
    q, k, v, mask = make_qkv_mask()
    stub = SimpleNamespace()
    out = OLMoBlock._scaled_dot_product_attention(stub, q, k, v, attn_mask=mask)
    torch.testing.assert_close(out, sdpa_reference(q, k, v, mask))


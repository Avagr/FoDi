import torch

from fodi.nn.llm import LlmConfig, OLMoSequentialBlock
from fodi.torch_util import BufferCache

BATCH = 2
D_MODEL = 64
N_HEADS = 4
N_KV_HEADS = 2
HEAD_DIM = D_MODEL // N_HEADS


def make_block():
    torch.manual_seed(0)
    config = LlmConfig(
        d_model=D_MODEL,
        n_heads=N_HEADS,
        n_kv_heads=N_KV_HEADS,
    )
    block = OLMoSequentialBlock(0, config, BufferCache())
    block.eval()
    return block


def test_query_row_bias_matches_full_square_bias():
    """A bias holding only the query positions' rows must attend identically to the full
    (key_len, key_len) bias it was sliced from."""
    block = make_block()
    past_len, q_len = 12, 8
    key_len = past_len + q_len

    torch.manual_seed(1)
    q = torch.randn(BATCH, q_len, N_HEADS * HEAD_DIM)
    k = torch.randn(BATCH, q_len, N_KV_HEADS * HEAD_DIM)
    v = torch.randn(BATCH, q_len, N_KV_HEADS * HEAD_DIM)
    layer_past = (
        torch.randn(BATCH, N_KV_HEADS, past_len, HEAD_DIM),
        torch.randn(BATCH, N_KV_HEADS, past_len, HEAD_DIM),
    )

    visible = torch.rand(BATCH, 1, key_len, key_len) > 0.5
    visible[..., 0] = True  # no fully-masked query rows
    full_bias = torch.where(visible, 0.0, torch.finfo(torch.float32).min)

    with torch.no_grad():
        out_full, _ = block.attention(q, k, v, attention_bias=full_bias, layer_past=layer_past)
        out_rows, _ = block.attention(
            q, k, v, attention_bias=full_bias[:, :, -q_len:], layer_past=layer_past
        )

    torch.testing.assert_close(out_rows, out_full)

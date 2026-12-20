"""Local and global AR-ness@k of a decoding order: how close masked-diffusion decoding is to
left-to-right decoding (DiffuCoder, arxiv.org/abs/2506.20639, §4.1 and appendix A.2;
docs/arness.md)"""
from math import factorial

import numpy as np


def decoding_order(unmask_pass: np.ndarray, token_ids: np.ndarray, eos_id: int) -> np.ndarray:
    """The positions of a response in the order they were unmasked, from the forward pass
    that unmasked each generated token (`OLMoGenerateOutput.unmask_pass`). The response ends
    with its first EoS: the padding that fills the rest of that block and the blocks the row
    received while its batch finished are left out"""
    if len(np.unique(unmask_pass)) != len(unmask_pass):
        raise ValueError(
            "A forward pass unmasked several tokens: AR-ness is defined for a decoding order "
            "with one token per pass (top-k remasking with k = 1)")
    eos = np.flatnonzero(token_ids == eos_id)
    end = eos[0] + 1 if len(eos) else len(token_ids)
    return np.argsort(unmask_pass[:end])


def local_arness(order: np.ndarray, k: int) -> float:
    """Fraction of steps whose position and those of the k steps before it are consecutive
    and increasing: next-token prediction k times in a row. The prompt counts as decoded
    left to right before the first step, so a left-to-right order scores 1 for every k"""
    steps = np.concatenate([np.arange(-k, 0), order])
    is_next_token = np.diff(steps) == 1
    return float(np.lib.stride_tricks.sliding_window_view(is_next_token, k).all(axis=1).mean())


def global_arness(order: np.ndarray, k: int) -> float:
    """Fraction of steps that unmask one of the k leftmost positions still masked"""
    # Row i, column j: the position of step j is left of the position of step i. The
    # positions still masked at step i are those of the later steps, above the diagonal
    is_left = order[None, :] < order[:, None]
    masked_to_the_left = np.triu(is_left, 1).sum(axis=1)
    return float((masked_to_the_left < k).mean())


def random_order_arness(block_size: int, k: int) -> tuple[float, float]:
    """(local, global) AR-ness@k expected of a uniformly random order inside every block with
    the blocks in order, for a long response of whole blocks: what block-wise decoding scores
    by its block structure alone"""
    def in_order(n):
        """Probability that n given steps of a block unmask n given positions in a given order"""
        return factorial(block_size - n) / factorial(block_size)

    local = 0.0
    for step in range(1, block_size + 1):  # the step's rank inside its block
        if step > k:
            # The k + 1 steps are inside the block: any of its runs of k + 1 positions
            local += (block_size - k) * in_order(k + 1)
        else:
            # The block's first steps unmask its first positions, the steps before them end
            # the text before it in order: whole blocks, then the last positions of one more
            whole_blocks, rest = divmod(k + 1 - step, block_size)
            local += in_order(step) * in_order(block_size) ** whole_blocks * in_order(rest)
    still_masked = range(1, block_size + 1)
    return (local / block_size,
            sum(min(k, n) / n for n in still_masked) / block_size)

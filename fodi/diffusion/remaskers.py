from dataclasses import dataclass

import torch

@dataclass
class RemaskingConfig:
    top_k: int
    """Tokens unmasked per pass under `top_k`, the least under `threshold`"""
    threshold: float
    eos_id: int
    mask_id: int
    remasking_type: str = "top_k"

    def __post_init__(self):
        if self.top_k < 1:
            raise ValueError(f"top_k must be at least 1, got {self.top_k}")

    def tag(self) -> str:
        """The part of a predictions directory name that tells this setting's results from
        others: `top_<k>` for top-k remasking (the runs before 2026-11-09 wrote `top_k`, with
        k = 1), otherwise the remasking type; the other fields are only checked against the
        cached metrics"""
        if self.remasking_type == "top_k":
            return f"top_{self.top_k}"
        return self.remasking_type



class Remasker:
    eos_id: int
    mask_id: int

    def finished_block(self, block_ids: torch.Tensor) -> bool:
        raise NotImplementedError

    def sample(self, block_ids: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError



class TopKRemasker(Remasker):

    def __init__(self, k: int, eos_id: int, mask_id: int):
        self.k = k
        self.eos_id = eos_id
        self.mask_id = mask_id

    def finished_block(self, block_ids: torch.Tensor) -> bool:
        is_masked = (block_ids == self.mask_id)
        return not is_masked.any()

    def sample(self, block_ids: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = block_ids.shape
        is_masked = (block_ids == self.mask_id)

        max_logits, best_tokens_per_pos = logits.max(dim=-1)
        max_logits_at_masks = max_logits.masked_fill(~is_masked, float('-inf'))

        k_actual = min(self.k, seq_len)
        topk_vals, topk_pos = max_logits_at_masks.topk(k_actual, dim=-1)

        batch_idx = torch.arange(batch_size, device=block_ids.device)
        topk_tokens = best_tokens_per_pos[batch_idx[:, None], topk_pos]

        # For batch elements with < k masked positions, topk_vals == -inf at the extras;
        # write back the original value at those slots so scatter is a no-op.
        valid = topk_vals != float('-inf')
        fill_tokens = torch.where(valid, topk_tokens, block_ids[batch_idx[:, None], topk_pos])
        res = block_ids.clone().scatter_(1, topk_pos, fill_tokens)
        return res


class ThresholdRemasker(Remasker):

    def __init__(self, threshold: float, k: int, eos_id: int, mask_id: int):
        self.threshold = threshold
        self.k = k
        self.eos_id = eos_id
        self.mask_id = mask_id

    def finished_block(self, block_ids: torch.Tensor) -> bool:
        is_masked = (block_ids == self.mask_id)
        return not is_masked.any()

    def sample(self, block_ids: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = block_ids.shape
        is_masked = (block_ids == self.mask_id)

        max_logits, best_tokens_per_pos = logits.max(dim=-1)
        max_logits_at_masks = max_logits.masked_fill(~is_masked, float('-inf'))

        threshold_select = is_masked & (max_logits >= self.threshold)

        # Per-sample fallback: if fewer than k positions clear the threshold,
        # unmask the k most-confident masked positions for that sample instead.
        k_actual = min(self.k, seq_len)
        topk_vals, topk_pos = max_logits_at_masks.topk(k_actual, dim=-1)
        topk_select = torch.zeros_like(is_masked)
        valid = topk_vals != float('-inf')
        topk_select.scatter_(1, topk_pos, valid)

        use_fallback = threshold_select.sum(dim=-1) < k_actual
        final_select = torch.where(use_fallback.unsqueeze(-1), topk_select, threshold_select)

        return torch.where(final_select, best_tokens_per_pos, block_ids)

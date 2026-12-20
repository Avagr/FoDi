"""Exact flash-attn varlen attention for the Molmo2 masking rule

`Molmo2.forward` expresses "which token may attend to which" as a dense `[B, 1, S, S]` bias
built from padding, causality, packing / message-tree subsegments and optional bidirectional
image blocks. An explicit bias rules out the flash kernel (SDPA falls back to the
mem-efficient or math kernels) and costs O(B S^2) memory that every layer re-casts.

This module maps the same rule onto `flash_attn_varlen_func`, which runs a batch of
independent variable-length "documents" (all queries concatenated, all keys concatenated,
`cu_seqlens` offsets), each either fully visible or causal. The rule (`build_attention_mask`
is the tensor transliteration of `Molmo2.forward`): query `i` sees key `j` iff

    valid[j] and seg[i] <= seg[j] and (j <= i or bidir[i, j]), with
    bidir[i, j] = img[i] and img[j] and example[i] == example[j] [and frame[j] <= frame[i]]

(`example = seg // EXAMPLE_SUBSEGMENT_INCREMENT`; the frame term only for
`bi_directional_attn == "within_image"`). Per row, the valid tokens are cut into maximal runs
of equal `(seg, img, frame)` and every run becomes one document (`build_varlen_plan`):

- a text run (or every run when there is no bidirectional mode) sees every earlier token
  with `seg >= its own` plus itself causally: a *causal* document whose keys are those prefix
  tokens followed by the run. flash-attn aligns the causal mask to the bottom-right corner
  when a document has more keys than queries, so query `i` of the run sees all prefix keys
  plus run keys `0..i`, exactly the rule;
- an image run sees the same prefix plus every image token of its example (before or after
  it; in `within_image` mode only those of its own or an earlier frame), all fully visible: a
  *non-causal* document. Every query of the run has that same key set because the run is
  maximal in `(seg, img, frame)`.

Per layer (`varlen_attention`) the q/k/v rows of all documents are gathered (shared prefixes
are duplicated per document, a few MB), the kernel runs once over the causal documents and
once over the non-causal ones, and the outputs are scattered back. Padding queries are
dropped (their outputs are zero; the dense path leaves them unmasked, but nothing reads
them). A pure-torch reference (`use_flash=False`) runs the same documents through SDPA for
CPUs and tests; `plan_to_dense_mask` turns a plan back into the dense rule for checking.
"""
import dataclasses
from typing import List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

try:
    from flash_attn import flash_attn_varlen_func  # type: ignore
except ImportError:  # pragma: no cover - depends on the environment
    flash_attn_varlen_func = None

# `fodi.data.dynamic_packer.EXAMPLE_SUBSEGMENT_INCREMENT`, kept local so that `fodi.nn` does
# not import `fodi.data` (the tests check the two are equal)
EXAMPLE_SUBSEGMENT_INCREMENT = 100000
BIDIR_MODES = (None, "image_tokens", "within_image")


def flash_varlen_available() -> bool:
    return flash_attn_varlen_func is not None


# ----------------------------------------------------------------------------- the rule


def build_attention_mask(
        valid: torch.Tensor,
        seg: Optional[torch.Tensor],
        img: Optional[torch.Tensor],
        frame: Optional[torch.Tensor],
        mode: Optional[str],
        causal: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """`[B, S, S]` bool, `mask[b, i, j]` = query `i` may attend key `j`; the exact rule of
    `Molmo2.forward` (padding masks keys only, causal, optional bidirectional image blocks
    restricted to one packed example, subsegment ordering)

    :param valid: `[B, S]` bool, non-padding tokens (keys); or already a `[B, 1, S]` /
        `[B, S, S]` key mask
    :param seg: `[B, S]` subsegment ids, or None (a single segment per row)
    :param img: `[B, S]` bool, image tokens (needed for a bidirectional mode)
    :param frame: `[B, S]` frame index (cumulative count of frame-start tokens, needed for
        `within_image`)
    :param mode: `bi_directional_attn`: None, "image_tokens" or "within_image"
    :param causal: `[1, S, S]` lower-triangular bool to reuse (built here otherwise)
    """
    if mode not in BIDIR_MODES:
        raise NotImplementedError(mode)
    S = valid.shape[-1]
    if causal is None:
        causal = torch.tril(torch.ones(S, S, dtype=torch.bool, device=valid.device))[None]
    mask = valid[:, None, :] if valid.ndim == 2 else valid
    if mode is None:
        mask = mask & causal
    else:
        if img is None:
            raise ValueError(f"{mode} needs the image token mask")
        bidir = img[:, :, None] & img[:, None, :]
        if mode == "within_image":
            if frame is None:
                raise ValueError("within_image needs the frame ids")
            bidir = bidir & (frame[:, None, :] <= frame[:, :, None])  # frame[j] <= frame[i]
        if seg is not None:
            example = seg // EXAMPLE_SUBSEGMENT_INCREMENT
            bidir = bidir & (example[:, None, :] == example[:, :, None])
        mask = mask & (causal | bidir)
    if seg is not None:
        mask = mask & (seg[:, :, None] <= seg[:, None, :])  # seg[i] <= seg[j]
    return mask


def layout_from_ids(input_ids, subsegment_ids, image_token_ids: Sequence[int],
                    frame_start_ids: Sequence[int]):
    """`(valid, seg, img, frame)` numpy arrays for `build_varlen_plan` from a padded
    (`-1`) `[B, S]` batch of token ids, the way `Molmo2.forward` derives them"""
    ids = np.asarray(input_ids)
    valid = ids != -1
    img = np.isin(ids, np.asarray(list(image_token_ids), dtype=ids.dtype))
    frame = np.cumsum(np.isin(ids, np.asarray(list(frame_start_ids), dtype=ids.dtype)), axis=-1)
    seg = None if subsegment_ids is None else np.asarray(subsegment_ids)
    return valid, seg, img, frame


# ----------------------------------------------------------------------------- the plan


@dataclasses.dataclass
class VarlenGroup:
    """The documents of one kernel call: rows `[q_start, q_end)` of the plan's query index
    and `[k_start, k_end)` of its key index, delimited by `cu_seqlens_*`"""
    causal: bool
    q_start: int
    q_end: int
    k_start: int
    k_end: int
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int

    @property
    def n_docs(self) -> int:
        return int(self.cu_seqlens_q.numel()) - 1

    def to(self, device) -> "VarlenGroup":
        return dataclasses.replace(
            self, cu_seqlens_q=self.cu_seqlens_q.to(device), cu_seqlens_k=self.cu_seqlens_k.to(device))


@dataclasses.dataclass
class VarlenPlan:
    """Which rows of a `[B, S]` batch attend to which, as flash-attn varlen documents

    `q_b/q_t` and `k_b/k_t` are the row and position of every query / key of every document,
    causal documents first (`groups[0]`) then the bidirectional ones (`groups[1]`).
    """
    batch_size: int
    seq_len: int
    q_b: torch.Tensor
    q_t: torch.Tensor
    k_b: torch.Tensor
    k_t: torch.Tensor
    groups: Tuple[VarlenGroup, VarlenGroup]

    @property
    def num_queries(self) -> int:
        return int(self.q_b.numel())

    @property
    def num_keys(self) -> int:
        return int(self.k_b.numel())

    def to(self, device) -> "VarlenPlan":
        return dataclasses.replace(
            self, q_b=self.q_b.to(device), q_t=self.q_t.to(device), k_b=self.k_b.to(device),
            k_t=self.k_t.to(device), groups=tuple(g.to(device) for g in self.groups))


def _make_group(causal: bool, q_start: int, k_start: int, docs: List[Tuple[np.ndarray, np.ndarray]]):
    lq = np.array([len(q) for q, _ in docs], dtype=np.int64)
    lk = np.array([len(k) for _, k in docs], dtype=np.int64)
    cu_q = torch.from_numpy(np.concatenate([[0], np.cumsum(lq)]).astype(np.int32))
    cu_k = torch.from_numpy(np.concatenate([[0], np.cumsum(lk)]).astype(np.int32))
    return VarlenGroup(causal, q_start, q_start + int(lq.sum()), k_start, k_start + int(lk.sum()),
                       cu_q, cu_k, int(lq.max()) if len(lq) else 0, int(lk.max()) if len(lk) else 0)


def build_varlen_plan(valid, seg=None, img=None, frame=None, mode: Optional[str] = None) -> VarlenPlan:
    """The documents reproducing `build_attention_mask(valid, seg, img, frame, mode)`;
    numpy in, torch (CPU) out. See the module docstring for the construction."""
    if mode not in BIDIR_MODES:
        raise NotImplementedError(mode)
    valid = np.asarray(valid, dtype=bool)
    B, S = valid.shape
    seg = np.zeros((B, S), dtype=np.int64) if seg is None else np.asarray(seg).astype(np.int64)
    if mode is not None:
        if img is None:
            raise ValueError(f"{mode} needs the image token mask")
        img = np.asarray(img, dtype=bool)
        if mode == "within_image":
            if frame is None:
                raise ValueError("within_image needs the frame ids")
            frame = np.asarray(frame).astype(np.int64)
    causal_docs: List[Tuple[np.ndarray, np.ndarray]] = []
    bidir_docs: List[Tuple[np.ndarray, np.ndarray]] = []
    for b in range(B):
        pos = np.flatnonzero(valid[b])
        n = len(pos)
        if n == 0:
            continue
        s = seg[b, pos]
        if mode is None:
            key = s[:, None]
            im = None
            fr = None
        else:
            im = img[b, pos]
            # Text tokens do not split at frame boundaries (only image runs need the frame)
            fr = frame[b, pos] * im if mode == "within_image" else np.zeros(n, dtype=np.int64)
            key = np.stack([s, im.astype(np.int64), fr], -1)
        change = np.any(key[1:] != key[:-1], axis=-1)
        starts = np.concatenate([[0], np.flatnonzero(change) + 1])
        ends = np.concatenate([starts[1:], [n]])
        example = s // EXAMPLE_SUBSEGMENT_INCREMENT
        base = b * S
        for a, e in zip(starts, ends):
            sv = s[a]
            prefix = np.flatnonzero(s[:a] >= sv)
            run = np.arange(a, e)
            if im is not None and im[a]:
                later = (s[a:] >= sv) & im[a:] & (example[a:] == example[a])
                if mode == "within_image":
                    later &= fr[a:] <= fr[a]
                keys = np.concatenate([prefix, a + np.flatnonzero(later)])
                bidir_docs.append((base + pos[run], base + pos[keys]))
            else:
                causal_docs.append((base + pos[run], base + pos[np.concatenate([prefix, run])]))

    def _cat(arrays, dtype=np.int64):
        return np.concatenate(arrays).astype(dtype) if arrays else np.zeros(0, dtype=dtype)

    q_index = _cat([q for q, _ in causal_docs] + [q for q, _ in bidir_docs])
    k_index = _cat([k for _, k in causal_docs] + [k for _, k in bidir_docs])
    expected = np.flatnonzero(valid.reshape(-1))
    if not np.array_equal(np.sort(q_index), expected):
        raise RuntimeError("Every valid token must be the query of exactly one document")
    causal_group = _make_group(True, 0, 0, causal_docs)
    bidir_group = _make_group(False, causal_group.q_end, causal_group.k_end, bidir_docs)
    return VarlenPlan(
        B, S,
        q_b=torch.from_numpy(q_index // S), q_t=torch.from_numpy(q_index % S),
        k_b=torch.from_numpy(k_index // S), k_t=torch.from_numpy(k_index % S),
        groups=(causal_group, bidir_group))


def plan_to_dense_mask(plan: VarlenPlan) -> torch.Tensor:
    """`[B, S, S]` bool: the attention pattern a plan encodes (padding queries: all False)"""
    B, S = plan.batch_size, plan.seq_len
    mask = np.zeros((B, S, S), dtype=bool)
    q_b, q_t, k_b, k_t = (x.cpu().numpy() for x in (plan.q_b, plan.q_t, plan.k_b, plan.k_t))
    for group in plan.groups:
        cu_q, cu_k = group.cu_seqlens_q.cpu().numpy(), group.cu_seqlens_k.cpu().numpy()
        for d in range(group.n_docs):
            qs, qe = group.q_start + cu_q[d], group.q_start + cu_q[d + 1]
            ks, ke = group.k_start + cu_k[d], group.k_start + cu_k[d + 1]
            lq, lk = qe - qs, ke - ks
            rows = q_t[qs:qe]
            cols = k_t[ks:ke]
            b = q_b[qs]
            assert np.all(q_b[qs:qe] == b) and np.all(k_b[ks:ke] == b)
            allowed = np.ones((lq, lk), dtype=bool)
            if group.causal:
                allowed = (np.arange(lk)[None, :] - (lk - lq)) <= np.arange(lq)[:, None]
            mask[b, rows[:, None], cols[None, :]] |= allowed
    return torch.from_numpy(mask)


# ----------------------------------------------------------------------------- attention


def _reference_group(qg: torch.Tensor, kg: torch.Tensor, vg: torch.Tensor, group: VarlenGroup) -> torch.Tensor:
    """SDPA over the documents of one group: `qg [Nq, nh, hd]`, `kg/vg [Nk, n_kv, hd]`"""
    out = torch.empty_like(qg)
    gqa = qg.shape[1] != kg.shape[1]
    cu_q, cu_k = group.cu_seqlens_q.tolist(), group.cu_seqlens_k.tolist()
    for d in range(group.n_docs):
        qs, qe, ks, ke = cu_q[d], cu_q[d + 1], cu_k[d], cu_k[d + 1]
        qd = qg[qs:qe].transpose(0, 1)[None]  # [1, nh, Lq, hd]
        kd = kg[ks:ke].transpose(0, 1)[None]
        vd = vg[ks:ke].transpose(0, 1)[None]
        mask = None
        if group.causal:
            lq, lk = qe - qs, ke - ks
            i = torch.arange(lq, device=qg.device)[:, None]
            j = torch.arange(lk, device=qg.device)[None, :]
            mask = (j - (lk - lq)) <= i  # bottom-right aligned, like flash-attn
        kwargs = dict(enable_gqa=True) if gqa else {}
        o = F.scaled_dot_product_attention(qd, kd, vd, attn_mask=mask, **kwargs)
        out[qs:qe] = o[0].transpose(0, 1)
    return out


def varlen_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, plan: VarlenPlan,
                     use_flash: Optional[bool] = None) -> torch.Tensor:
    """Attention over the documents of `plan`; `q [B, nh, T, hd]`, `k/v [B, n_kv, T, hd]`
    (the layout after RoPE in `OLMoBlock.attention`) -> `[B, T, nh * hd]`, zero rows for
    the tokens that are the query of no document (padding)

    `use_flash`: None picks flash-attn when it is importable, the tensors are on CUDA and
    bf16/fp16, else the SDPA reference.
    """
    B, nh, T, hd = q.shape
    if plan.batch_size != B or plan.seq_len != T:
        raise ValueError(f"Plan for {plan.batch_size}x{plan.seq_len}, tensors are {B}x{T}")
    if use_flash is None:
        use_flash = flash_varlen_available() and q.is_cuda and q.dtype in (torch.bfloat16, torch.float16)
    elif use_flash and not flash_varlen_available():
        raise RuntimeError("flash-attn is not installed")
    q_rows = q.transpose(1, 2)[plan.q_b, plan.q_t]  # [Nq, nh, hd], one gather, contiguous
    k_rows = k.transpose(1, 2)[plan.k_b, plan.k_t]
    v_rows = v.transpose(1, 2)[plan.k_b, plan.k_t]
    out = q.new_zeros(B, T, nh, hd)
    for group in plan.groups:
        if group.n_docs == 0:
            continue
        qg = q_rows[group.q_start:group.q_end]
        kg = k_rows[group.k_start:group.k_end]
        vg = v_rows[group.k_start:group.k_end]
        if use_flash:
            og = flash_attn_varlen_func(
                qg, kg, vg, group.cu_seqlens_q, group.cu_seqlens_k, group.max_seqlen_q,
                group.max_seqlen_k, causal=group.causal)
        else:
            og = _reference_group(qg, kg, vg, group)
        out[plan.q_b[group.q_start:group.q_end], plan.q_t[group.q_start:group.q_end]] = og.to(out.dtype)
    return out.view(B, T, nh * hd)

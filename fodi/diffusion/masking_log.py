"""Per-dataset log of how diffusion noising masked a handful of training examples"""
import logging
from typing import Dict, List, Optional, Sequence

import torch

from fodi.data.dynamic_packer import EXAMPLE_SUBSEGMENT_INCREMENT
from fodi.diffusion.noisers import DEFAULT_NOISER_ID
from fodi.io import write_file
from fodi.preprocessing.text_preprocessor import SEC_CLEAN_RESPONSE, SEC_NOISE_RESPONSE, SEC_PROMPT

log = logging.getLogger("train")

MASK_OPEN, MASK_CLOSE = "⟦", "⟧"
SPAN_BREAK = " ‖ "
PROMPT_TAIL_CHARS = 300


def render_masked_tokens(token_ids: Sequence[int], masked: Sequence[bool], positions: Sequence[int],
                         decode_token, eos_token_id: int) -> str:
    """Decoded tokens with runs of masked tokens wrapped in ⟦ ⟧

    Non-adjacent `positions` (e.g. the responses of a multi-annotated example) are
    separated by ‖; EOS tokens (answer end and block padding) print as <eos>.
    """
    pieces = []
    in_mask = False
    previous_position = None
    for token_id, is_masked, position in zip(token_ids, masked, positions):
        if previous_position is not None and position != previous_position + 1:
            if in_mask:
                pieces.append(MASK_CLOSE)
                in_mask = False
            pieces.append(SPAN_BREAK)
        previous_position = position
        if is_masked and not in_mask:
            pieces.append(MASK_OPEN)
            in_mask = True
        elif not is_masked and in_mask:
            pieces.append(MASK_CLOSE)
            in_mask = False
        pieces.append("<eos>" if token_id == eos_token_id else decode_token(token_id))
    if in_mask:
        pieces.append(MASK_CLOSE)
    return "".join(pieces)


class MaskingSampleLogger:
    """Writes noised training examples per dataset to `<output_dir>/<dataset>.txt`

    Each entry shows the prompt tail, the clean response and both noised copies with
    the masked spans marked, plus the noising spec and noise level, so one can check
    what a dataset's noising strategy actually masks. Examples are attributed to
    datasets through the `token_label_dataset` tags (see `DeterministicDataset`), so
    packed rows mixing datasets are handled. Training data is shuffled, so the first
    examples seen are a random sample; collection stops once every dataset has
    `samples_per_dataset` entries. Files are rewritten on every addition (works for
    remote save folders); a resumed run starts its files over.
    """

    def __init__(self, tokenizer, dataset_names: Sequence[str], noise_type_table: Sequence[str],
                 default_noise_type: str, mask_token_id: int, output_dir: str,
                 samples_per_dataset: int):
        self.tokenizer = getattr(tokenizer, "tokenizer", tokenizer)  # the HF tokenizer
        self.eos_token_id = tokenizer.eos_token_id
        self.dataset_names = list(dataset_names)
        self.noise_type_table = list(noise_type_table)
        self.default_noise_type = default_noise_type
        self.mask_token_id = mask_token_id
        self.output_dir = output_dir
        self.samples_per_dataset = samples_per_dataset
        self.samples: Dict[str, List[str]] = {name: [] for name in self.dataset_names}
        self._decode_cache: Dict[int, str] = {}
        self.failed = False

    @property
    def done(self) -> bool:
        return all(len(v) >= self.samples_per_dataset for v in self.samples.values())

    def _decode_token(self, token_id: int) -> str:
        text = self._decode_cache.get(token_id)
        if text is None:
            text = self.tokenizer.decode([token_id])
            self._decode_cache[token_id] = text
        return text

    def _noise_spec(self, noiser_id: Optional[int]) -> str:
        if noiser_id is None or noiser_id == DEFAULT_NOISER_ID:
            return self.default_noise_type
        if 0 <= noiser_id < len(self.noise_type_table):
            return self.noise_type_table[noiser_id]
        return f"noiser_id={noiser_id}"

    def log_batch(self, batch: Dict[str, torch.Tensor], noised_inputs: torch.Tensor,
                  noise_level: torch.Tensor, step: int):
        """Record examples from a noised batch (`batch["input_ids"]` must still be clean)"""
        if self.failed or self.done:
            return
        dataset_ids = batch.get("token_label_dataset")
        if dataset_ids is None:
            return
        try:
            self._log_batch(batch, dataset_ids, noised_inputs, noise_level, step)
        except Exception:  # diagnostics must never take the run down
            log.exception("Masking sample logging failed, disabling it")
            self.failed = True

    def _wanted_dataset_ids(self, dataset_ids: torch.Tensor) -> List[int]:
        present = torch.unique(dataset_ids[dataset_ids >= 0]).tolist()
        return [i for i in present
                if i < len(self.dataset_names)
                and len(self.samples[self.dataset_names[i]]) < self.samples_per_dataset]

    def _log_batch(self, batch, dataset_ids, noised_inputs, noise_level, step):
        wanted = self._wanted_dataset_ids(dataset_ids)
        if not wanted:
            return
        wanted_tensor = torch.tensor(wanted, device=dataset_ids.device, dtype=dataset_ids.dtype)
        rows = torch.unique(torch.nonzero(torch.isin(dataset_ids, wanted_tensor))[:, 0]).tolist()

        input_ids = batch["input_ids"]
        section_types = batch["section_types"]
        subsegment_ids = batch.get("subsegment_ids")
        noiser_ids = batch.get("token_label_noiser")
        if noise_level.dim() == 1 or noise_level.shape[1] == 1:
            noise_level = noise_level.reshape(-1, 1).expand_as(input_ids)
        masked = noised_inputs == self.mask_token_id
        # The noised copies mirror whole blocks, which can include the tail of the
        # prompt before the response start; those mirrored tokens are never masked and
        # carry no loss (or noise level), so the response stats must exclude them
        noisable = batch["loss_masks"] > 0

        for row in rows:
            row_ids = input_ids[row].cpu()
            row_sections = section_types[row].cpu()
            row_datasets = dataset_ids[row].cpu()
            row_masked = masked[row].cpu()
            row_noise = noise_level[row].cpu()
            row_noisable = noisable[row].cpu()
            row_noisers = noiser_ids[row].cpu() if noiser_ids is not None else None
            if subsegment_ids is not None:
                example_ids = torch.div(subsegment_ids[row].cpu(), EXAMPLE_SUBSEGMENT_INCREMENT,
                                        rounding_mode="floor")
            else:
                example_ids = torch.zeros_like(row_datasets)
            for example in torch.unique(example_ids[row_datasets >= 0]).tolist():
                in_example = (example_ids == example) & (row_datasets >= 0)
                dataset_id = int(row_datasets[in_example][0])
                if dataset_id not in wanted:
                    continue
                name = self.dataset_names[dataset_id]
                if len(self.samples[name]) >= self.samples_per_dataset:
                    continue
                entry = self._render_example(
                    row_ids, row_sections, row_masked, row_noise, row_noisers, row_noisable,
                    in_example, name, step)
                if entry is None:
                    continue
                self.samples[name].append(entry)
                self._write(name)
                if len(self.samples[name]) >= self.samples_per_dataset:
                    log.info(f"Collected {self.samples_per_dataset} masking samples for {name}")
        if self.done:
            log.info(f"Masking samples for every dataset written to {self.output_dir}")

    def _render_example(self, ids, sections, masked, noise, noiser_ids, noisable, in_example, name, step):
        primary = in_example & (sections == SEC_NOISE_RESPONSE) & noisable
        secondary = in_example & (sections == SEC_NOISE_RESPONSE + 1) & noisable
        if not primary.any():
            return None
        clean = in_example & (sections == SEC_CLEAN_RESPONSE)
        prompt = in_example & (sections == SEC_PROMPT)  # image tokens are SEC_MULTIMODAL, so excluded

        def render(selection, with_masks, eos_token_id=self.eos_token_id):
            positions = torch.nonzero(selection)[:, 0].tolist()
            token_ids = ids[positions].tolist()
            flags = masked[positions].tolist() if with_masks else [False] * len(positions)
            return render_masked_tokens(token_ids, flags, positions, self._decode_token, eos_token_id)

        first_primary = int(torch.nonzero(primary)[0, 0])
        spec = self._noise_spec(int(noiser_ids[first_primary]) if noiser_ids is not None else None)
        # Chat-format prompts legitimately contain the EOS token, so decode it verbatim there
        prompt_text = render(prompt, with_masks=False, eos_token_id=None).replace("\n", "\\n")[-PROMPT_TAIL_CHARS:]
        primary_frac = masked[primary].float().mean().item()
        secondary_frac = masked[secondary].float().mean().item() if secondary.any() else float("nan")
        lines = [
            f"=== step {step} | dataset={name} | noise_type={spec} | "
            f"noise_level={noise[first_primary].item():.3f} | "
            f"masked primary={primary_frac:.0%} secondary={secondary_frac:.0%} "
            f"({int(primary.sum())} response tokens per copy)",
            f"prompt (tail): ...{prompt_text}",
            f"clean    : {render(clean, with_masks=False)}",
            f"primary  : {render(primary, with_masks=True)}",
            f"secondary: {render(secondary, with_masks=True)}",
        ]
        return "\n".join(lines) + "\n"

    def _write(self, name: str):
        header = (f"# Masking samples for dataset {name}: masked spans are wrapped in "
                  f"{MASK_OPEN} {MASK_CLOSE}, <eos> marks answer-end / block-padding tokens, "
                  f"{SPAN_BREAK.strip()} separates non-adjacent response spans\n\n")
        write_file(self.output_dir, f"{name}.txt", header + "\n".join(self.samples[name]),
                   save_overwrite=True)

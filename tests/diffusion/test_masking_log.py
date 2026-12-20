import numpy as np
import torch

from fodi.data.dataset import DeterministicDataset
from fodi.data.dynamic_packer import EXAMPLE_SUBSEGMENT_INCREMENT
from fodi.diffusion.masking_log import MaskingSampleLogger, render_masked_tokens
from fodi.preprocessing.text_preprocessor import (
    SEC_CLEAN_RESPONSE, SEC_MULTIMODAL, SEC_NOISE_RESPONSE, SEC_PROMPT)

EOS = 99
MASK = 1000


class FakeTokenizer:
    eos_token_id = EOS

    def decode(self, ids):
        return "".join(chr(ord("a") + i) for i in ids)


def test_render_masked_tokens_marks_runs_breaks_and_eos():
    text = render_masked_tokens(
        [0, 1, 2, EOS, 3, 4], [True, True, False, False, True, False], [0, 1, 2, 3, 7, 8],
        lambda token_id: FakeTokenizer().decode([token_id]), EOS)
    assert text == "⟦ab⟧c<eos> ‖ ⟦" + chr(ord("a") + 3) + "⟧" + chr(ord("a") + 4)


def _packed_row():
    """One row packing a 'psg' example (2-token response) and an 'okvqa' example"""
    #            prompt   clean   primary  secondary | prompt clean primary secondary
    input_ids = [[5, 6, 0, 1, 0, 1, 0, 1, 7, 2, 3, 2, 3, 2, 3]]
    sections = [[SEC_PROMPT, SEC_MULTIMODAL, SEC_CLEAN_RESPONSE, SEC_CLEAN_RESPONSE,
                 SEC_NOISE_RESPONSE, SEC_NOISE_RESPONSE,
                 SEC_NOISE_RESPONSE + 1, SEC_NOISE_RESPONSE + 1,
                 SEC_PROMPT, SEC_CLEAN_RESPONSE, SEC_CLEAN_RESPONSE,
                 SEC_NOISE_RESPONSE, SEC_NOISE_RESPONSE,
                 SEC_NOISE_RESPONSE + 1, SEC_NOISE_RESPONSE + 1]]
    second = EXAMPLE_SUBSEGMENT_INCREMENT
    batch = {
        "input_ids": torch.tensor(input_ids),
        "section_types": torch.tensor(sections),
        "subsegment_ids": torch.tensor([[0] * 8 + [second] * 7]),
        "token_label_dataset": torch.tensor([[1] * 8 + [0] * 7], dtype=torch.int32),
        "token_label_noiser": torch.tensor([[0] * 8 + [-1] * 7], dtype=torch.int32),
    }
    # The first token of each psg copy mirrors the prompt tail (block alignment):
    # it is inside the noised sections but carries no loss and no noise level
    loss = (batch["section_types"] >= SEC_NOISE_RESPONSE).float()
    loss[0, 4] = 0.0
    loss[0, 6] = 0.0
    batch["loss_masks"] = loss
    noised = batch["input_ids"].clone()
    noised[0, 5] = MASK   # primary copy of psg: its one noisable token masked
    noised[0, 11:13] = MASK  # okvqa primary fully masked
    noise_level = torch.full((1, 15), 0.4) * loss
    return batch, noised, noise_level


def test_logger_writes_one_file_per_dataset(tmp_path):
    logger = MaskingSampleLogger(
        FakeTokenizer(), ["okvqa", "psg"], ["json"], default_noise_type="complementary",
        mask_token_id=MASK, output_dir=str(tmp_path), samples_per_dataset=1)
    batch, noised, noise_level = _packed_row()
    logger.log_batch(batch, noised, noise_level, step=3)
    assert logger.done

    psg = (tmp_path / "psg.txt").read_text()
    # Level and stats come from the noisable tokens, skipping the prompt-mirror ones
    assert "step 3 | dataset=psg | noise_type=json | noise_level=0.400" in psg
    assert "clean    : ab" in psg
    assert "primary  : ⟦b⟧" in psg
    assert "secondary: b" in psg
    assert "masked primary=100% secondary=0% (1 response tokens per copy)" in psg
    assert "prompt (tail): ...f" in psg  # the image token is left out

    okvqa = (tmp_path / "okvqa.txt").read_text()
    assert "noise_type=complementary" in okvqa
    assert "primary  : ⟦cd⟧" in okvqa
    assert "secondary: cd" in okvqa

    # Quota reached: further batches change nothing
    logger.log_batch(batch, noised, noise_level, step=4)
    assert "step 4" not in (tmp_path / "psg.txt").read_text()


def test_logger_ignores_untagged_batches(tmp_path):
    logger = MaskingSampleLogger(
        FakeTokenizer(), ["psg"], [], "complementary", MASK, str(tmp_path), samples_per_dataset=2)
    batch, noised, noise_level = _packed_row()
    del batch["token_label_dataset"]
    logger.log_batch(batch, noised, noise_level, step=0)
    assert not list(tmp_path.iterdir())
    assert not logger.done


def test_deterministic_dataset_tags_dataset_id():
    class Source:
        def __len__(self):
            return 1

        def get(self, item, rng):
            return {"input_tokens": np.array([1, 2, 3])}

    item = DeterministicDataset(Source(), None, seed=0, noiser_id=2, dataset_id=7)[0]
    assert np.array_equal(item["token_label_dataset"], [7, 7, 7])
    assert np.array_equal(item["token_label_noiser"], [2, 2, 2])
    assert "token_label_dataset" not in DeterministicDataset(Source(), None, seed=0)[0]

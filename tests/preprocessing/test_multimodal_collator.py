from types import SimpleNamespace

import numpy as np
import torch

from fodi import tokenizer
from fodi.preprocessing.multimodal_collator import MMCollator


def example(int_dtype, n=6):
    return {
        "input_tokens": np.arange(1, n + 1, dtype=int_dtype),
        "target_tokens": np.arange(1, n + 1, dtype=int_dtype),
        "loss_masks": np.ones(n, dtype=np.float32),
        "subsegment_ids": np.zeros(n, dtype=int_dtype),
        "section_types": np.ones(n, dtype=int_dtype),
        "position_ids": np.arange(n, dtype=int_dtype),
    }


def test_the_batch_dtypes_do_not_depend_on_the_example_that_leads_it():
    # Text-only examples carry int32 section types where examples with images carry int64:
    # the compiled blocks would recompile for every order the batches come in
    special_tokens = {t: 300 + i for i, t in enumerate([
        tokenizer.IM_END_TOKEN, tokenizer.IM_START_TOKEN, tokenizer.IM_COL_TOKEN,
        tokenizer.IMAGE_LOW_RES_TOKEN, tokenizer.IMAGE_PATCH_TOKEN])}
    collator = MMCollator(special_tokens, {"tokens": SimpleNamespace(shape=[8])}, pad="to_max")
    int32_first = collator([example(np.int32), example(np.int64)])
    int64_first = collator([example(np.int64), example(np.int32)])
    for key in ["input_ids", "labels", "subsegment_ids", "section_types", "position_ids"]:
        assert int32_first[key].dtype == torch.int64, key
        assert int64_first[key].dtype == torch.int64, key
        assert torch.equal(int32_first[key][0], int64_first[key][1]), key
    assert int32_first["loss_masks"].dtype == torch.float32
    assert int32_first["section_types"][0].tolist() == [1] * 6 + [-1] * 2

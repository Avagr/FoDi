"""The `visual_loss` source: blur, the alignment stub, packing and the scoring loop, on CPU
with a stub dataset, preprocessor and model (no data, no GPU, no downloads)"""
import functools
import importlib.util
import json
import math
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fodi import tokenizer as tok
from fodi.data.dynamic_packer import EXAMPLE_SUBSEGMENT_INCREMENT, pack
from fodi.data.label_sources import get_label_source
from fodi.data.label_store import LabelStore, digest_text
from fodi.data.label_store_build import store_meta
from fodi.nn import varlen_attention as va
from fodi.preprocessing.multimodal_collator import MMCollator
from fodi.preprocessing.preprocessor_utils import TensorSpec
from fodi.preprocessing.text_preprocessor import TextPreprocessorConfig
from tests.preprocessing.test_stored_token_labels import FakeTokenizer

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "build_visual_loss_store.py"

# start, two patches, end (the FakeTokenizer's image special ids)
VISION = np.array([202, 204, 204, 201])
SPECIAL_IDS = np.array([201, 202, 203, 204, 205])
VOCAB = 300


@pytest.fixture(scope="module")
def vl():
    # Registered under its own name so DataLoader workers can pickle its classes back
    # (the script itself runs as `__main__`, which workers resolve on their own)
    if str(SCRIPT.parent) not in sys.path:
        sys.path.insert(0, str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("build_visual_loss_store", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _text_preprocessor(**kwargs):
    return TextPreprocessorConfig(**kwargs).build_text_preprocessor(FakeTokenizer(), None)


def _sequence(vl, tp, messages, slot_by_text, vision=VISION):
    stub = vl.SlotLabels({digest_text(t): s for t, s in slot_by_text.items()})
    return tp.tokenize_and_interleave(messages, [] if vision is None else [vision], stored_labels=stub)


def _mask(vl, out):
    return vl.score_mask_from_labels(torch.from_numpy(out[vl.UNIT_TOK_KEY])[None])[0].numpy()


@pytest.mark.parametrize("name", ["visual_loss", "visual_loss_8b"])
def test_registry(name):
    source = get_label_source(name)
    assert [c.name for c in source.columns] == ["loss_full", "loss_blur"]
    assert all(c.dtype == "float32" and c.fill == -1 and c.shape == () for c in source.columns)
    assert f"--source {name}" in source.description


def test_blur_radius(vl):
    assert vl.blur_radius_for(640, 426) == pytest.approx(40.0)
    assert vl.blur_radius_for(426, 640) == pytest.approx(40.0)
    assert vl.blur_radius_for(1280, 852) == pytest.approx(80.0)
    assert vl.blur_radius_for(1920, 1080) == pytest.approx(40 * math.sqrt(1920 * 1080 / (640 * 426)))
    assert vl.blur_radius_for(640, 426, radius=10, ref_size=(320, 213)) == pytest.approx(20.0)
    assert 0 < vl.blur_radius_for(8, 8) < 1
    assert vl.parse_size("640x426") == (640, 426) and vl.parse_size("1024X768") == (1024, 768)
    for bad in ["640", "640x", "0x10", "ax10"]:
        with pytest.raises(ValueError):
            vl.parse_size(bad)


def test_blur_image(vl):
    image = np.random.RandomState(0).randint(0, 256, size=(64, 96, 3)).astype(np.uint8)
    out = vl.blur_image(image)
    assert out.shape == image.shape and out.dtype == np.uint8
    assert not np.shares_memory(out, image)
    # Colour statistics survive, the structure does not
    assert np.abs(out.mean((0, 1)) - image.mean((0, 1))).max() < 3
    assert out.var() < image.var() / 10
    with pytest.raises(ValueError):
        vl.blur_image(image.astype(np.float32))


def test_load_and_blur(vl):
    from PIL import Image
    image = np.random.RandomState(1).randint(0, 256, size=(32, 48, 3)).astype(np.uint8)
    def blur(x):
        return np.zeros_like(x)

    full, blurred = vl.load_and_blur({"image": Image.fromarray(image), "question": "q"}, blur)
    assert np.array_equal(full["image"], image) and full["question"] == "q"
    assert blurred["image"].shape == image.shape and blurred["image"].max() == 0
    full, blurred = vl.load_and_blur({"image": [image, image], "images": [image]}, blur)
    assert len(full["image"]) == 2 and len(blurred["images"]) == 1 and blurred["image"][1].max() == 0
    assert vl.load_and_blur({"question": "text only"}, blur) == ({"question": "text only"}, None)
    with pytest.raises(NotImplementedError):
        vl.load_and_blur({"video": "x.mp4"}, blur)


def test_lazy_hf_images(vl):
    import datasets
    from PIL import Image
    from fodi.preprocessing.image_preprocessor import dummy_image_like, load_image

    pixels = _image(3)
    hf = datasets.Dataset.from_dict({"image": [Image.fromarray(pixels)], "q": ["what"]})
    hf = hf.cast_column("image", datasets.Image())
    assert isinstance(hf[0]["image"], Image.Image)  # decoded eagerly by default

    class _Wrapper:
        def __init__(self):
            self.dataset = hf
            self.data = [1, 2]  # not an HF dataset, left alone

        def get(self, idx, rng):
            return {"image": self.dataset[idx]["image"], "question": self.dataset[idx]["q"]}

    wrapper = _Wrapper()
    assert vl.disable_hf_image_decoding(wrapper) == ["dataset.image"]
    assert vl.disable_hf_image_decoding(wrapper) == []  # idempotent
    raw = wrapper.get(0, None)
    assert isinstance(raw["image"], dict) and raw["image"]["bytes"]
    item = vl.lazy_images(raw)
    lazy = item["image"]
    assert isinstance(lazy, Image.Image) and item["question"] == "what"
    # The replay only needs the size (no decode); the real load gives the original pixels
    assert dummy_image_like(lazy).shape == pixels.shape
    assert np.array_equal(load_image(lazy), pixels)
    full, blur = vl.load_and_blur(item, vl.blur_image)
    assert np.array_equal(full["image"], pixels) and blur["image"].shape == pixels.shape
    # Path-only dicts become paths, other values pass through
    assert vl.lazy_image({"bytes": None, "path": "/x.png"}) == "/x.png"
    assert vl.lazy_images({"image": [pixels], "images": [{"bytes": None, "path": "p"}]})["images"] == ["p"]
    assert vl.disable_hf_image_decoding(_Dataset()) == []


def _corrupt_exif_png() -> bytes:
    """A valid PNG whose EXIF chunk is garbage: PIL's `getexif()` raises SyntaxError"""
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(_image(4)).save(buf, "PNG", exif=b"\x00\x08\x00\x05\x01\x00\x00\x03")
    return buf.getvalue()


def test_corrupt_exif_header_only_size(tmp_path):
    import io
    from PIL import Image
    from fodi.preprocessing.image_preprocessor import dummy_image_like, image_size, load_image
    data = _corrupt_exif_png()
    with pytest.raises(SyntaxError):
        Image.open(io.BytesIO(data)).getexif()
    # The size replay and the real load agree, as `load_image` never failed on it
    assert image_size(Image.open(io.BytesIO(data))) == (32, 48)
    assert dummy_image_like(Image.open(io.BytesIO(data))).shape == (32, 48, 3)
    assert load_image(Image.open(io.BytesIO(data))).shape == (32, 48, 3)
    path = tmp_path / "bad_exif.png"
    path.write_bytes(data)
    assert image_size(str(path)) == (32, 48)


def test_slot_labels(vl):
    stub = vl.SlotLabels({digest_text("a cat"): 3})
    assert stub.lookup("a cat", [1, 2, 3])["unit_tok"].tolist() == [3 * vl.SLOT_STRIDE + i for i in range(3)]
    assert stub.lookup("a dog", [1, 2])["unit_tok"].tolist() == [-1, -1]
    assert stub.columns[0].fill_row() == -1 and stub.columns[0].np_dtype == np.int64


def test_alignment_through_text_preprocessor(vl):
    tp = _text_preprocessor()
    enc = FakeTokenizer().encode
    out = _sequence(vl, tp, ["q1", "first", "q2", "second answer"], {"first": 0, "second answer": 1})
    labels = out[vl.UNIT_TOK_KEY]
    assert labels.dtype == np.int64 and labels.shape == out["input_tokens"].shape
    mask = _mask(vl, out)
    # Exactly the answer tokens are scored, each at the position that predicts it
    assert mask.sum() == len("first") + len("second answer")
    assert np.all(labels[1:][mask[:-1]] >= 0) and np.all(labels[1:][~mask[:-1]] < 0)
    assert np.all(out["target_tokens"][mask] == out["input_tokens"][1:][mask[:-1]])
    # A CE vector equal to the predicted token id decodes back into the answers' token ids
    ce_row = np.where(mask, out["target_tokens"].astype(np.float32), -1.0)
    flat = np.full(len("first") + len("second answer"), -1, dtype=np.float32)
    offsets = np.array([0, len("first"), len(flat)])
    assert vl.scatter_ce(labels, ce_row, flat, offsets) == len(flat)
    assert flat[:len("first")].tolist() == enc("first")
    assert flat[len("first"):].tolist() == enc("second answer")
    # Writing again changes nothing (first occurrence wins) and an unscored position raises
    assert vl.scatter_ce(labels, np.full_like(ce_row, 7.0), flat, offsets) == 0
    with pytest.raises(RuntimeError, match="not scored"):
        vl.scatter_ce(labels, np.full_like(ce_row, -1.0), np.full_like(flat, -1), offsets)


def test_alignment_survives_packing(vl):
    tp = _text_preprocessor()
    enc = FakeTokenizer().encode
    a = _sequence(vl, tp, ["q1", "first"], {"first": 0})
    b = _sequence(vl, tp, [["what", "second answer"], ["and", "third"]], {"second answer": 1, "third": 2}, vision=None)
    n_a = len(a["input_tokens"])
    packed = pack(a, b)
    assert packed["subsegment_ids"][n_a:].min() >= EXAMPLE_SUBSEGMENT_INCREMENT
    assert np.all(packed["subsegment_ids"][:n_a] < EXAMPLE_SUBSEGMENT_INCREMENT)
    mask = _mask(vl, packed)
    ce_row = np.where(mask, packed["target_tokens"].astype(np.float32), -1.0)
    sizes = [len("first"), len("second answer"), len("third")]
    offsets = np.concatenate([[0], np.cumsum(sizes)])
    flat = np.full(sum(sizes), -1, dtype=np.float32)
    assert vl.scatter_ce(packed[vl.UNIT_TOK_KEY], ce_row, flat, offsets) == sum(sizes)
    for slot, text in enumerate(["first", "second answer", "third"]):
        assert flat[offsets[slot]:offsets[slot + 1]].tolist() == enc(text)


def test_truncation(vl):
    tp = _text_preprocessor()
    out = _sequence(vl, tp, ["q1", "first answer"], {"first answer": 0})
    n = len(out["input_tokens"])
    data = dict(out)
    assert vl.truncate_sequence(data, n - 3, SPECIAL_IDS)
    assert all(len(v) == n - 3 for k, v in data.items()
               if k in MMCollator.TEXT_KEYS or k.startswith("token_label_"))
    assert vl.truncate_sequence(dict(out), n, SPECIAL_IDS)  # nothing to cut
    # The vision block sits right after BOS: cutting into it is refused
    assert not vl.truncate_sequence(dict(out), 3, SPECIAL_IDS)
    # The cut answer's kept tokens are scored except the last one (its label is dropped by
    # the AR shift); the cut-off tokens stay unscored
    mask = _mask(vl, data)
    flat = np.full(len("first answer"), -1, dtype=np.float32)
    vl.scatter_ce(data[vl.UNIT_TOK_KEY], np.where(mask, 1.0, -1.0).astype(np.float32), flat,
                  np.array([0, len(flat)]))
    kept = len("first answer") + 1 - 3  # EOS and two answer tokens cut
    assert flat.tolist() == [1.0] * (kept - 1) + [-1.0] * (len(flat) - kept + 1)
    # `max_answer_len` behaves the same way
    tp = _text_preprocessor(max_answer_len=3)
    out = _sequence(vl, tp, ["q", "first"], {"first": 0}, vision=None)
    assert _mask(vl, out).sum() == 2


def test_first_fit_decreasing(vl):
    def seq(n, crops=0):
        data = {"input_tokens": np.zeros(n, dtype=np.int32)}
        if crops:
            data["images"] = np.zeros((crops, 2, 3), dtype=np.uint8)
        return vl.Seq(0, 0, 0, data)

    bins = vl.first_fit_decreasing([seq(5), seq(3), seq(6), seq(2)], max_tokens=8, max_crops=None)
    assert sorted(sorted(s.n_tokens for s in b) for b in bins) == [[2, 6], [3, 5]]
    bins = vl.first_fit_decreasing([seq(20), seq(1)], max_tokens=8, max_crops=None)
    assert [[s.n_tokens for s in b] for b in bins] == [[20], [1]]
    bins = vl.first_fit_decreasing([seq(2, 3), seq(2, 3), seq(2, 1)], max_tokens=100, max_crops=4)
    assert sorted(sorted(s.n_crops for s in b) for b in bins) == [[1, 3], [3]]
    assert vl.first_fit_decreasing([], 8, None) == []


def test_parse_datasets(vl):
    assert vl.parse_datasets("a, b:validation ,c", "train") == [("a", "train"), ("b", "validation"), ("c", "train")]
    with pytest.raises(ValueError, match="Duplicate"):
        vl.parse_datasets("a,a", "train")
    with pytest.raises(ValueError):
        vl.parse_datasets(" , ", "train")


def test_build_config_goes_through_the_training_script(vl, monkeypatch):
    import launch_scripts.sft as sft
    from fodi.models.molmo2.molmo2 import Molmo2Config

    loaded = []
    monkeypatch.setattr(sft.Molmo2Config, "load",
                        lambda path, key=None: loaded.append(path) or Molmo2Config())
    cfg = vl.build_config("ckpt")
    assert loaded == ["ckpt/config.yaml"]
    # The formatter settings of a training run, not the checkpoint's defaults
    assert cfg.data_formatter.message_format == "qwen3"


# ----------------------------------------------------------------------------- end to end


def _image(seed):
    return np.random.RandomState(seed).randint(0, 256, size=(32, 48, 3)).astype(np.uint8)


class _Dataset:
    """Two image examples (the second with two rng answer variants) and a text-only one"""

    def __len__(self):
        return 3

    def get(self, idx, rng):
        pick = rng.randint(0, 2)
        if idx == 0:
            return {"image": _image(0), "question": "what is it", "answer": "a cat"}
        if idx == 1:
            return {"image": _image(1), "question": "and this", "answer": ["a dog", "one dog"][pick]}
        return {"question": "text only", "answer": "no image"}


class _ImagePreprocessor:
    """Stands in for `MultiCropImagePreprocessor`: the crop is the top-left 2x2 pixels as 4
    patches; the two patch tokens of `VISION` pool one each"""

    def __call__(self, image, is_training=False, rng=None):
        assert isinstance(image, np.ndarray) and image.dtype == np.uint8
        return SimpleNamespace(images=image[:2, :2].reshape(1, 4, 3).astype(np.float32), tokens=VISION,
                               token_pooling=np.array([[0], [1]], dtype=np.int64))


class _MultimodalPreprocessor:
    """Stands in for `MultimodalPreprocessor.__call__`: the real AR text preprocessor plus
    the stub crop, so the packer and collator see the real keys"""

    def __init__(self, text_preprocessor):
        self.text_preprocessor = text_preprocessor
        self.image_preprocessor = _ImagePreprocessor()

    def __call__(self, messages, image=None, rng=None, is_training=False, stored_labels=None, **kwargs):
        if image is not None:
            data = self.image_preprocessor(image, is_training, rng)
            out = self.text_preprocessor.tokenize_and_interleave(messages, [data.tokens], stored_labels=stored_labels)
            out["images"] = data.images
            out["token_pooling"] = data.token_pooling
        else:
            out = self.text_preprocessor.tokenize_and_interleave(messages, [], stored_labels=stored_labels)
        return out


class _Preprocessor:
    """Stands in for `ExamplePreprocessor`: `format_text`, `__call__` and the
    `preprocessor` / `is_training` the merged-variant path uses"""

    def __init__(self, max_sequence_length=None):
        self.tokenizer = FakeTokenizer()
        self.text_preprocessor = _text_preprocessor()
        if max_sequence_length is not None:
            # Set by `Molmo2PreprocessorConfig.build` in the real pipeline
            self.text_preprocessor.max_sequence_length = max_sequence_length
        self.preprocessor = _MultimodalPreprocessor(self.text_preprocessor)
        self.is_training = True
        self.formatter = SimpleNamespace(message_format="none", always_start_with_space=False)

    def format_text(self, item, rng):
        if "message_list" in item:
            return [[m["question"], m["answer"]] for m in item["message_list"]]
        return [item["question"], item["answer"]]

    def __call__(self, item, rng):
        item = dict(item)
        stored = item.pop("token_label_store", None)
        messages = self.format_text(item, rng)
        if isinstance(messages[0], list):
            rng.shuffle(messages)
        return self.preprocessor(messages, image=item.get("image"), rng=rng, is_training=self.is_training,
                                 stored_labels=stored)


class _Model(torch.nn.Module):
    """Logit 0 of every position is the mean pixel of the last preceding image patch token
    (found through `token_pooling`, so packed rows resolve to their own crops); every other
    logit is 0. Blurring changes the pixels, so the CE of the same answer changes."""

    def __init__(self):
        super().__init__()
        self.crop_masks = []
        self.plans = []

    def build_attn_plan(self, input_ids, subsegment_ids=None):
        return va.build_varlen_plan(*va.layout_from_ids(input_ids, subsegment_ids, [201, 202, 204, 205], [202]))

    def forward(self, input_ids, images=None, token_pooling=None, response_mask=None,
                response_logits_only=False, crop_mask=None, attn_plan=None, **kwargs):
        assert response_logits_only and response_mask is not None
        B, S = input_ids.shape
        self.crop_masks.append(crop_mask)
        self.plans.append(attn_plan)
        if crop_mask is not None:
            assert crop_mask.shape == images.shape[:2] and crop_mask.dtype == torch.bool
        if attn_plan is not None:
            assert attn_plan.num_queries == int((input_ids != -1).sum())
        signal = torch.zeros(B, S)
        if images is not None:
            patch_means = images.float().reshape(B, -1, images.shape[-1]).mean(-1)  # [B, crops*patches]
            for b in range(B):
                image_positions = torch.nonzero(input_ids[b] == 204)[:, 0]
                pooled = patch_means[b][token_pooling[b].clamp(min=0)].mean(-1)  # [rows]
                per_pos = torch.zeros(S)
                per_pos[image_positions] = pooled[:len(image_positions)]
                is_image = torch.zeros(S, dtype=torch.bool)
                is_image[image_positions] = True
                last_image = torch.cummax(torch.where(is_image, torch.arange(S), -1), 0).values
                signal[b] = torch.where(last_image >= 0, per_pos[last_image.clamp(min=0)], 0.0)
        logits = torch.zeros(int(response_mask.sum()), VOCAB)
        logits[:, 0] = signal[response_mask] / 32
        return SimpleNamespace(logits=logits)


def _collator():
    special = {t: i for i, t in enumerate([
        tok.IM_END_TOKEN, tok.IM_START_TOKEN, tok.IM_COL_TOKEN, tok.IMAGE_LOW_RES_TOKEN,
        tok.IMAGE_PATCH_TOKEN])}
    shapes = {"tokens": TensorSpec([64], np.int64), "images": TensorSpec([1, 4, 3], np.float32),
              "token_pooling": TensorSpec([2, 1], np.int64)}
    return MMCollator(special, shapes, pad=None)


def _run(vl, out_path, dataset=None, preprocessor=None, model=None, **overrides):
    opts = vl.Options(epochs=20, patience=20, seq_len=64, window=2, batch_size=2, num_workers=0,
                      log_every=0)
    opts = vl.Options(**{**vars(opts), **overrides})
    dataset = dataset or _Dataset()
    preprocessor = preprocessor or _Preprocessor()
    meta = store_meta(get_label_source("visual_loss"), "stub", "train", preprocessor, opts.epochs, opts.patience)
    meta["blur_radius"] = 40.0
    stats = vl.build_store(dataset, preprocessor, _collator(), model or _Model(), torch.device("cpu"), None,
                           str(out_path), len(dataset), opts, meta, vl.blur_image, name="stub")
    return stats, LabelStore(str(out_path), columns=get_label_source("visual_loss").columns)


def _meta(vl, opts):
    meta = store_meta(get_label_source("visual_loss"), "stub", "train", _Preprocessor(), opts.epochs, opts.patience)
    meta["blur_radius"] = 40.0
    return meta


def _lookup(store, idx, text):
    return store.example(idx).lookup(text, FakeTokenizer().encode(text))


@pytest.mark.parametrize("do_pack", [False, True], ids=["rows", "packed"])
def test_end_to_end(vl, tmp_path, do_pack):
    stats, store = _run(vl, tmp_path / "store", pack=do_pack, pack_seq_len=64, pack_max_crops=3)
    assert len(store) == 3 and store.num_units == 4
    assert stats["examples"] == 3 and stats["units"] == 4 and stats["skipped_seqs"] == 0
    assert stats["unscored_full"] == 0 and stats["unscored_blur"] == 0
    assert store.meta["source"] == "visual_loss" and store.meta["blur_radius"] == 40.0

    expected_text_only = math.log(VOCAB)  # no image signal: uniform logits
    for idx, text in [(0, "a cat"), (1, "a dog"), (1, "one dog")]:
        values = _lookup(store, idx, text)
        full, blur = values["loss_full"], values["loss_blur"]
        assert full.shape == blur.shape == (len(text),) and full.dtype == np.float32
        assert np.all(full >= 0) and np.all(blur >= 0)
        assert not np.allclose(full, blur), (idx, text)
        assert not np.allclose(full, expected_text_only)
    values = _lookup(store, 2, "no image")
    assert np.allclose(values["loss_full"], expected_text_only) and np.array_equal(values["loss_full"], values["loss_blur"])
    assert store.stats["misses"] == 0


def test_packed_matches_unpacked(vl, tmp_path):
    _, rows = _run(vl, tmp_path / "rows", pack=False, batch_size=1, window=3)
    _, packed = _run(vl, tmp_path / "packed", pack=True, pack_seq_len=64, pack_max_crops=4, batch_size=4, window=3)
    for idx, text in [(0, "a cat"), (1, "a dog"), (1, "one dog"), (2, "no image")]:
        a, b = _lookup(rows, idx, text), _lookup(packed, idx, text)
        assert np.allclose(a["loss_full"], b["loss_full"], atol=1e-5)
        assert np.allclose(a["loss_blur"], b["loss_blur"], atol=1e-5)


class _FailingDataset(_Dataset):
    """Example 1's image file does not exist"""

    def get(self, idx, rng):
        item = super().get(idx, rng)
        if idx == 1:
            item["image"] = "/nonexistent/visual_loss_test.png"
        return item


def _run_failing(vl, out_path, on_error, **overrides):
    opts = vl.Options(**{**dict(epochs=20, patience=20, seq_len=64, window=2, batch_size=2, num_workers=0,
                                log_every=0, on_error=on_error), **overrides})
    preprocessor = _Preprocessor()
    meta = store_meta(get_label_source("visual_loss"), "stub", "train", preprocessor, opts.epochs, opts.patience)
    stats = vl.build_store(_FailingDataset(), preprocessor, _collator(), _Model(), torch.device("cpu"), None,
                           str(out_path), 3, opts, meta, vl.blur_image, name="stub")
    return stats, LabelStore(str(out_path), columns=get_label_source("visual_loss").columns)


@pytest.mark.parametrize("num_workers", [0, 2], ids=["inline", "workers"])
def test_failed_example_is_skipped(vl, tmp_path, caplog, num_workers):
    with caplog.at_level("WARNING"):
        stats, store = _run_failing(vl, tmp_path / "store", "skip", num_workers=num_workers)
    assert len(store) == 3 and store.num_units == 2  # example 1 stored without answers
    assert stats["examples"] == 3 and stats["failed_examples"] == 1 and stats["units"] == 2
    assert np.all(_lookup(store, 0, "a cat")["loss_full"] >= 0)
    assert np.all(_lookup(store, 2, "no image")["loss_full"] >= 0)
    assert np.all(_lookup(store, 1, "a dog")["loss_full"] == -1) and store.stats["misses"] == 1
    if num_workers == 0:  # worker logs do not reach caplog
        assert "Example 1 failed" in caplog.text and "nonexistent" in caplog.text


def test_failed_example_raises_on_demand(vl, tmp_path):
    with pytest.raises(FileNotFoundError):
        _run_failing(vl, tmp_path / "store", "raise")
    with pytest.raises(ValueError, match="on_error"):
        next(vl.iter_examples(_Dataset(), _Preprocessor(), range(3), 1, 1, vl.blur_image, 64, SPECIAL_IDS,
                              on_error="ignore"))


def test_all_failing_aborts(vl, tmp_path):
    class _AllFail(_Dataset):
        def __len__(self):
            return 40

        def get(self, idx, rng):
            return {"image": "/nonexistent/x.png", "question": "q", "answer": "a"}

    opts = vl.Options(epochs=1, patience=1, seq_len=64, window=8, batch_size=2, num_workers=0, log_every=0)
    preprocessor = _Preprocessor()
    meta = store_meta(get_label_source("visual_loss"), "stub", "train", preprocessor, 1, 1)
    with pytest.raises(RuntimeError, match="every one of the first"):
        vl.build_store(_AllFail(), preprocessor, _collator(), _Model(), torch.device("cpu"), None,
                       str(tmp_path / "store"), 40, opts, meta, vl.blur_image, name="stub")


def test_workers_match_inline(vl, tmp_path):
    _, inline = _run(vl, tmp_path / "inline", num_workers=0)
    _, workers = _run(vl, tmp_path / "workers", num_workers=2, window=1)
    for idx, text in [(0, "a cat"), (1, "a dog"), (1, "one dog"), (2, "no image")]:
        a, b = _lookup(inline, idx, text), _lookup(workers, idx, text)
        assert np.array_equal(a["loss_full"], b["loss_full"])
        assert np.array_equal(a["loss_blur"], b["loss_blur"])


def test_sequences_too_long(vl, tmp_path):
    # A cut into the vision block (right after BOS) skips the image sequences: both
    # conditions of every scoring epoch (idx 1 has two answer variants, so two epochs)
    stats, store = _run(vl, tmp_path / "skip", seq_len=3)
    assert len(store) == 3 and store.num_units == 4
    assert stats["skipped_seqs"] == 2 * 3
    assert stats["unscored_full"] == stats["unscored_blur"] == stats["tokens"]
    for idx, text in [(0, "a cat"), (1, "a dog"), (1, "one dog"), (2, "no image")]:
        assert np.all(_lookup(store, idx, text)["loss_full"] == -1)
    # A cut past the vision block truncates instead: nothing is skipped, but the answers
    # (which start after the prompt) are cut away and stay unscored
    stats, store = _run(vl, tmp_path / "cut", seq_len=8)
    assert stats["skipped_seqs"] == 0 and stats["n_scored_pairs"] == 0
    assert stats["unscored_full"] == stats["tokens"]


# ----------------------------------------------------------------------------- parts / resume

ALL_UNITS = [(0, "a cat"), (1, "a dog"), (1, "one dog"), (2, "no image")]


def _same_values(a, b):
    for idx, text in ALL_UNITS:
        x, y = _lookup(a, idx, text), _lookup(b, idx, text)
        assert np.array_equal(x["loss_full"], y["loss_full"]) and np.array_equal(x["loss_blur"], y["loss_blur"])


def _score_parts(vl, out, parts, opts, meta, **kwargs):
    return vl.run(_Dataset(), _Preprocessor(), _collator(), _Model(), torch.device("cpu"), None, parts,
                  opts, meta, vl.blur_image, name="stub", **kwargs)


def test_parts_tile_and_merge_like_one_part(vl, tmp_path):
    _, whole = _run(vl, tmp_path / "whole")
    stats, parts = _run(vl, tmp_path / "parts", checkpoint_every=2)
    assert stats["parts"] == 2 and stats["examples"] == 3 and stats["reused_examples"] == 0
    assert len(parts) == 3 and parts.num_units == 4
    _same_values(whole, parts)
    # Merged: no parts directory, no in-progress marker, a finished store
    assert not (tmp_path / "parts" / vl.PARTS_DIR).exists()
    assert not (tmp_path / "parts" / vl.MARKER_FILE).exists()


def test_plan_parts(vl, tmp_path):
    out = str(tmp_path / "store")
    opts = vl.Options(checkpoint_every=2)
    meta = _meta(vl, opts)
    reused, todo = vl.plan_parts(out, 5, 2, meta, resume=False)
    assert reused == [] and [(p.start, p.end) for p in todo] == [(0, 2), (2, 4), (4, 5)]
    assert todo[0].name == "part-00000000-00000002" and todo[0].path == vl.part_path(out, 0, 2)
    with pytest.raises(ValueError):
        vl.plan_parts(out, 5, 0, meta, resume=False)
    # Deterministic: the same plan on every call (and hence on every rank)
    assert vl.plan_parts(out, 5, 2, meta, resume=False) == (reused, todo)


def test_resume_scores_only_missing_parts(vl, tmp_path, caplog):
    _, whole = _run(vl, tmp_path / "whole")
    out = tmp_path / "store"
    opts = vl.Options(epochs=20, patience=20, seq_len=64, window=2, batch_size=2, checkpoint_every=1, log_every=0)
    meta = _meta(vl, opts)
    reused, todo = vl.plan_parts(str(out), 3, 1, meta, resume=False)
    assert len(todo) == 3
    # "Crash" after two of the three parts, leaving an incomplete third one
    _score_parts(vl, out, todo[:2], opts, meta)
    (tmp_path / "store" / vl.PARTS_DIR / todo[2].name).mkdir()
    reused, rest = vl.plan_parts(str(out), 3, 1, meta, resume=True)
    assert [(p.start, p.end) for p in reused] == [(0, 1), (1, 2)]
    assert [(p.start, p.end) for p in rest] == [(2, 3)]
    # The merge refuses while a part is missing, and leaves the others alone
    with pytest.raises(RuntimeError, match="part-00000002-00000003: no meta.json"):
        vl.merge_parts(str(out), reused + rest, meta, 3)
    assert vl.store_exists(reused[0].path) and vl.store_exists(reused[1].path)
    # Resuming scores just the third example and merges everything
    with caplog.at_level("INFO"):
        stats, store = _run(vl, out, checkpoint_every=1, resume=True)
    assert stats["examples"] == 1 and stats["reused_examples"] == 2
    assert "reusing 2 parts" in caplog.text
    assert len(store) == 3 and store.num_units == 4
    _same_values(whole, store)
    # Without --resume the parts are ignored and everything is rescored
    stats, _ = _run(vl, tmp_path / "store2", checkpoint_every=1)
    assert stats["examples"] == 3


def test_resume_rejects_foreign_parts(vl, tmp_path, caplog):
    out = tmp_path / "store"
    opts = vl.Options(epochs=20, patience=20, seq_len=64, window=2, batch_size=2, checkpoint_every=1, log_every=0)
    meta = _meta(vl, opts)
    _, todo = vl.plan_parts(str(out), 3, 1, meta, resume=False)
    _score_parts(vl, out, todo, opts, meta)
    # A part of a run with other settings, one outside the dataset, one overlapping
    stale = json.loads((out / vl.PARTS_DIR / todo[1].name / "meta.json").read_text())
    stale["blur_radius"] = 20.0
    (out / vl.PARTS_DIR / todo[1].name / "meta.json").write_text(json.dumps(stale))
    shutil.copytree(out / vl.PARTS_DIR / todo[2].name, out / vl.PARTS_DIR / "part-00000003-00000004")
    shutil.copytree(out / vl.PARTS_DIR / todo[2].name, out / vl.PARTS_DIR / "part-00000000-00000001x")
    shutil.copytree(out / vl.PARTS_DIR / todo[0].name, out / vl.PARTS_DIR / "part-00000000-00000002")
    with caplog.at_level("INFO"):
        reused, rest = vl.plan_parts(str(out), 3, 1, meta, resume=True)
    assert [(p.start, p.end) for p in reused] == [(0, 1), (2, 3)]
    assert [(p.start, p.end) for p in rest] == [(1, 2)]
    assert "blur_radius=20.0" in caplog.text and "outside [0, 3)" in caplog.text
    assert "part-00000000-00000002: overlaps" in caplog.text
    # A part whose contents do not cover its declared range is not reused either
    assert vl.part_problem(vl.Part(0, 2, str(out / vl.PARTS_DIR / "part-00000000-00000002")), meta) \
        == "1 examples, expected 2"


def test_prepare_output_dir(vl, tmp_path, caplog):
    out = tmp_path / "store"
    meta = _meta(vl, vl.Options(epochs=20, patience=20))  # what `_run` writes
    assert vl.prepare_output_dir(str(out), 3, meta, False, False, True) == "proceed"
    out.mkdir()
    assert vl.prepare_output_dir(str(out), 3, meta, False, False, True) == "proceed"  # empty
    (out / "junk").write_text("x")
    with pytest.raises(ValueError, match="--resume"):
        vl.prepare_output_dir(str(out), 3, meta, False, False, True)
    with pytest.raises(ValueError, match="exclude"):
        vl.prepare_output_dir(str(out), 3, meta, True, True, True)
    # Overwrite removes it (on the writer rank only)
    assert vl.prepare_output_dir(str(out), 3, meta, True, False, False) == "proceed" and out.exists()
    assert vl.prepare_output_dir(str(out), 3, meta, True, False, True) == "proceed" and not out.exists()
    # Resume: a finished matching store is skipped, a different one is rebuilt, a marker warns
    _run(vl, out)
    assert vl.prepare_output_dir(str(out), 3, meta, False, True, True) == "skip"
    with caplog.at_level("WARNING"):
        assert vl.prepare_output_dir(str(out), 2, meta, False, True, True) == "proceed"
        vl.write_marker(str(out), 4)
        assert vl.prepare_output_dir(str(out), 3, meta, False, True, True) == "skip"
        (out / "meta.json").unlink()
        assert vl.prepare_output_dir(str(out), 3, meta, False, True, True) == "proceed"
    assert "does not match this run (3 examples, expected 2)" in caplog.text
    assert "has not finished" in caplog.text
    assert vl.read_marker(str(out))["world_size"] == 4


def test_debug_images(vl, tmp_path):
    vl.save_debug_images(_Dataset(), vl.blur_image, str(tmp_path / "dbg"), n=5)
    names = sorted(p.name for p in (tmp_path / "dbg").iterdir())
    assert names == ["000000_0_blur.jpg", "000000_0_full.jpg", "000001_0_blur.jpg", "000001_0_full.jpg"]


# ----------------------------------------------------------------------------- fast paths


def test_merged_matches_unmerged(vl, tmp_path):
    """One message tree per example and condition scores exactly like one sequence per
    epoch (the stub model reads the image through the pooling map, shared by the branches)"""
    stats_m, merged = _run(vl, tmp_path / "merged")
    stats_e, epochs = _run(vl, tmp_path / "epochs", merge_variants=False)
    _same_values(merged, epochs)
    # Example 1's two variants share one tree: 2 + 2 + 1 sequences instead of 2 + 4 + 1
    assert stats_m["seqs"] == 5 and stats_m["merged_groups"] == 3 and stats_m["forwards"] > 0
    assert stats_e["seqs"] == 7 and stats_e["merged_groups"] == 0
    assert stats_m["units"] == stats_e["units"] == 4


class _ManyVariants(_Dataset):
    """Six answer variants of one image example, and a text-only example with three"""

    def __len__(self):
        return 2

    def get(self, idx, rng):
        if idx == 0:
            return {"image": _image(0), "question": "q", "answer": f"answer number {rng.randint(0, 6)}"}
        return {"question": "text", "answer": f"reply {rng.randint(0, 3)}"}


@pytest.mark.parametrize("seq_len, max_text", [(64, None), (40, None), (200, 40)], ids=["split64", "split40", "dropped"])
def test_merged_groups_split_to_fit(vl, tmp_path, seq_len, max_text):
    """A tree longer than the sequence length (or whose trailing conversations the text
    preprocessor drops at its own limit) is split until every variant is scored"""
    preprocessor = _Preprocessor(max_sequence_length=max_text)
    stats, store = _run(vl, tmp_path / "store", dataset=_ManyVariants(), preprocessor=preprocessor,
                        seq_len=seq_len, epochs=60, patience=60)
    assert stats["units"] == 9 and stats["unscored_full"] == 0 and stats["unscored_blur"] == 0
    assert stats["skipped_seqs"] == 0 and stats["merged_groups"] > 2
    _, reference = _run(vl, tmp_path / "reference", dataset=_ManyVariants(), preprocessor=_Preprocessor(),
                        seq_len=200, epochs=60, patience=60, merge_variants=False)
    for k in range(6):
        a, b = _lookup(store, 0, f"answer number {k}"), _lookup(reference, 0, f"answer number {k}")
        assert np.allclose(a["loss_full"], b["loss_full"]) and np.allclose(a["loss_blur"], b["loss_blur"])
    for k in range(3):
        assert np.allclose(_lookup(store, 1, f"reply {k}")["loss_full"], _lookup(reference, 1, f"reply {k}")["loss_full"])


def test_batch_tokens_matches_batch_size(vl, tmp_path):
    _, rows = _run(vl, tmp_path / "rows", batch_size=1, window=3)
    stats, budget = _run(vl, tmp_path / "budget", batch_tokens=40, window=3)
    _same_values(rows, budget)
    assert stats["forwards"] < 5


def test_make_batches(vl):
    rows = [{"input_tokens": np.zeros(n)} for n in [10, 8, 5, 5, 2]]
    assert [[len(r["input_tokens"]) for r in b] for b in vl.make_batches(rows, 2)] == [[10, 8], [5, 5], [2]]
    assert [[len(r["input_tokens"]) for r in b] for b in vl.make_batches(rows, 2, 20)] == [[10, 8], [5, 5, 2]]
    assert [len(b) for b in vl.make_batches([{"input_tokens": np.zeros(30)}] + rows, 2, 20)] == [1, 2, 3]
    assert vl.make_batches([], 2, 20) == []


def test_chunked_cross_entropy(vl):
    torch.manual_seed(0)
    logits = torch.randn(10, 7)
    labels = torch.randint(0, 7, (10,))
    whole = torch.nn.functional.cross_entropy(logits, labels, reduction="none")
    for chunk in (0, 1, 3, 10, 64):
        torch.testing.assert_close(vl.chunked_cross_entropy(logits, labels, chunk), whole)


def test_crop_mask_and_plan_reach_the_model(vl, tmp_path):
    """Batches mixing image and text-only rows tell the model which crops are padding, and
    `attention="flash"` hands it a varlen plan of every valid token"""
    model = _Model()
    _, store = _run(vl, tmp_path / "store", model=model, window=3, batch_size=3, attention="flash")
    assert any(m is not None and not bool(m.all()) for m in model.crop_masks)
    assert all(p is not None for p in model.plans) and len(model.plans) > 0
    model = _Model()
    _, plain = _run(vl, tmp_path / "plain", model=model, window=3, batch_size=3, crop_mask=False)
    assert all(m is None for m in model.crop_masks) and all(p is None for p in model.plans)
    _same_values(store, plain)


def test_claimed_parts_are_shared(vl, tmp_path):
    """Processes take parts by claiming them; a claim of a dead run is cleared by the next"""
    _, whole = _run(vl, tmp_path / "whole")
    out = tmp_path / "store"
    opts = vl.Options(epochs=20, patience=20, seq_len=64, window=2, batch_size=2, checkpoint_every=1, log_every=0)
    meta = _meta(vl, opts)
    _, todo = vl.plan_parts(str(out), 3, 1, meta, resume=False)
    assert vl.claim_part(todo[1], rank=7)  # held by another process
    assert not vl.claim_part(todo[1], rank=0)
    stats = _score_parts(vl, out, todo, opts, meta, claim=functools.partial(vl.claim_part, rank=0))
    assert stats["parts"] == 2 and stats["examples"] == 2
    assert vl.store_exists(todo[0].path) and vl.store_exists(todo[2].path) and not vl.store_exists(todo[1].path)
    claims = sorted(f for f in os.listdir(out / vl.PARTS_DIR) if f.endswith(vl.CLAIM_SUFFIX))
    assert claims == [todo[1].name + vl.CLAIM_SUFFIX]
    assert json.loads((out / vl.PARTS_DIR / claims[0] / "owner.json").read_text())["rank"] == 7
    with pytest.raises(RuntimeError, match="no meta.json"):
        vl.merge_parts(str(out), todo, meta, 3)
    # The other process died: a resumed run clears its claim and scores what is missing
    assert vl.clear_claims(str(out)) == 1 and vl.clear_claims(str(out)) == 0
    reused, rest = vl.plan_parts(str(out), 3, 1, meta, resume=True)
    assert [(p.start, p.end) for p in rest] == [(1, 2)]
    stats = _score_parts(vl, out, rest, opts, meta, claim=vl.claim_part)
    assert stats["parts"] == 1
    # A claimed part that another process finished meanwhile is skipped, not scored again
    stats = _score_parts(vl, out, todo[:1], opts, meta, claim=vl.claim_part)
    assert stats["parts"] == 0 and stats["examples"] == 0 and vl.store_exists(todo[0].path)
    vl.merge_parts(str(out), reused + rest, meta, 3)
    _same_values(whole, LabelStore(str(out), columns=get_label_source("visual_loss").columns))


def test_global_progress(vl, tmp_path):
    """Processes publish their example counts; rank 0's bar sums them over the dataset"""
    out = tmp_path / "store"
    gp0, gp1 = vl.GlobalProgress(str(out), 0, 2), vl.GlobalProgress(str(out), 1, 2)
    assert gp0.total_done() == 0
    gp1.publish(5)
    gp0.publish(3)
    assert gp0.total_done() == 8 and gp1.total_done() == 8
    assert json.loads((out / vl.PARTS_DIR / "progress-00001.json").read_text())["examples"] == 5
    # A run publishes after every window and the bar covers all parts of every process
    opts = vl.Options(epochs=20, patience=20, seq_len=64, window=2, batch_size=2, checkpoint_every=1, log_every=1,
                      progress=True)
    meta = _meta(vl, opts)
    _, todo = vl.plan_parts(str(out), 3, 1, meta, resume=False)
    stats = _score_parts(vl, out, todo, opts, meta, claim=vl.claim_part, global_progress=gp0)
    assert stats["examples"] == 3 and gp0.total_done() == 3 + 5
    gp0.remove_all()
    assert gp0.total_done() == 0
    assert not [f for f in os.listdir(out / vl.PARTS_DIR) if f.startswith(vl.PROGRESS_PREFIX)]
    # The files of a dead run are cleared with its claims, so a resumed run does not count them
    gp1.publish(5)
    assert vl.clear_claims(str(out)) == 0 and gp0.total_done() == 0
    vl.merge_parts(str(out), todo, meta, 3)  # no leftovers to complain about


def test_part_order(vl):
    parts = [vl.Part(i, i + 1, f"p{i}") for i in range(7)]
    order, own = vl.part_order(parts, 1, 3)
    assert [p.start for p in order] == [1, 4, 0, 2, 3, 5, 6] and own == 2
    order, own = vl.part_order(parts, 0, 1)
    assert [p.start for p in order] == list(range(7)) and own == 7
    assert vl.part_order([], 2, 4) == ([], 0)

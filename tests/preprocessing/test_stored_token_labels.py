"""Stored per-token labels through `InterleavedTextPreprocessor`"""
import numpy as np

from fodi.config import DiffusionConfig
from fodi.data.label_store import ColumnSpec, LabelStore, LabelStoreWriter
from fodi.preprocessing.text_preprocessor import (
    SEC_BOS, SEC_CLEAN_RESPONSE, SEC_MULTIMODAL, SEC_NOISE_RESPONSE, SEC_PROMPT,
    TextPreprocessorConfig)


class FakeTokenizer:
    bos_token_id = 1
    eos_token_id = 2
    image_prompt_token_id = 200
    image_end_token_id = 201
    image_start_token_id = 202
    image_col_token_id = 203
    image_patch_token_id = 204
    image_low_res_token_id = 205

    def encode(self, text):
        return [10 + (ord(c) % 50) for c in text]


COLS = [ColumnSpec("score", "float32"), ColumnSpec("vec", "int16", (2,), fill=-7)]


def _expected(text):
    """Per-token label values of an answer: the character codes, so labels can be checked
    against the tokens (`token == 10 + label % 50`)"""
    return np.array([ord(c) for c in text], dtype=np.float32)


def _store(tmp_path, answers):
    tokenizer = FakeTokenizer()
    with LabelStoreWriter(str(tmp_path / "store"), COLS) as w:
        w.add_example([
            (text, tokenizer.encode(text), {
                "score": _expected(text),
                "vec": np.stack([_expected(text), -_expected(text)], -1).astype(np.int16)})
            for text in answers])
    return LabelStore(str(tmp_path / "store"), on_miss="fill")


def _preprocessor(diffusion=True, **kwargs):
    cfg = TextPreprocessorConfig(
        diffusion_config=DiffusionConfig(
            block_size=4, noise_lower_bound=0.3, noise_upper_bound=0.8,
            noise_type="complementary", num_noised_repetitions=2) if diffusion else None,
        **kwargs)
    return cfg.build_text_preprocessor(FakeTokenizer(), None)


def _check_labels_match_tokens(out, n_labelled):
    """Every labelled clean-response token carries the label of its own character"""
    sec, tokens, lab = out["section_types"], out["input_tokens"], out["token_label_score"]
    clean = sec == SEC_CLEAN_RESPONSE
    labelled = clean & (lab != -1)
    assert labelled.sum() == n_labelled
    assert np.all(10 + lab[labelled].astype(int) % 50 == tokens[labelled])
    assert np.all(lab[sec == SEC_PROMPT] == -1) and np.all(lab[sec == SEC_BOS] == -1)


def test_diffusion_layout_and_noised_copies(tmp_path):
    store = _store(tmp_path, ["a cat"])
    tp = _preprocessor()
    out = tp.tokenize_and_interleave(["what is this?", "a cat"], [], stored_labels=store.example(0))
    sec, tokens = out["section_types"], out["input_tokens"]
    lab, vec = out["token_label_score"], out["token_label_vec"]
    assert lab.dtype == np.float32 and vec.dtype == np.int16
    assert lab.shape == (len(tokens),) and vec.shape == (len(tokens), 2)

    clean = np.flatnonzero(sec == SEC_CLEAN_RESPONSE)
    n = len("a cat")
    assert lab[clean[:n]].tolist() == _expected("a cat").tolist()
    assert np.all(lab[clean[n:]] == -1)  # EOS + block padding
    assert vec[clean[:n]].tolist() == np.stack([_expected("a cat"), -_expected("a cat")], -1).tolist()
    assert np.all(vec[sec == SEC_PROMPT] == -7)
    _check_labels_match_tokens(out, n)

    # The noised copies duplicate the block-aligned tail of the clean sequence, labels included
    before_copies = sec < SEC_NOISE_RESPONSE
    for rep in range(2):
        copy = sec == SEC_NOISE_RESPONSE + rep
        n_copy = copy.sum()
        assert n_copy > 0 and n_copy % 4 == 0
        assert tokens[copy].tolist() == tokens[before_copies][-n_copy:].tolist()
        assert lab[copy].tolist() == lab[before_copies][-n_copy:].tolist()
        assert vec[copy].tolist() == vec[before_copies][-n_copy:].tolist()
    assert store.stats["hits"] == 1


def test_autoregressive_alignment(tmp_path):
    store = _store(tmp_path, ["a cat"])
    tp = _preprocessor(diffusion=False)
    out = tp.tokenize_and_interleave(["what is this?", "a cat"], [], stored_labels=store.example(0))
    tokens, lab = out["input_tokens"], out["token_label_score"]
    assert lab.shape == (len(tokens),) == out["target_tokens"].shape
    # Labels are aligned with `input_tokens` (the AR shift drops the last label)
    start = 1 + len("what is this?")
    assert lab[start:start + len("a cat")].tolist() == _expected("a cat").tolist()
    assert np.all(lab[:start] == -1)
    assert tokens[start:start + len("a cat")].tolist() == FakeTokenizer().encode("a cat")


def test_miss_and_no_store(tmp_path):
    store = _store(tmp_path, ["a cat"])
    tp = _preprocessor()
    out = tp.tokenize_and_interleave(["what is this?", "a dog"], [], stored_labels=store.example(0))
    assert np.all(out["token_label_score"] == -1) and np.all(out["token_label_vec"] == -7)
    assert store.stats["misses"] == 1

    out = tp.tokenize_and_interleave(["what is this?", "a cat"], [])
    assert not any(k.startswith("token_label_") for k in out)


def test_max_answer_len_truncation(tmp_path):
    store = _store(tmp_path, ["a cat"])
    # Diffusion: the answer keeps its first 3 tokens (EOS included in the budget), then pads
    tp = _preprocessor(max_answer_len=3)
    out = tp.tokenize_and_interleave(["q", "a cat"], [], stored_labels=store.example(0))
    lab, sec = out["token_label_score"], out["section_types"]
    assert lab.shape == out["input_tokens"].shape
    clean = lab[sec == SEC_CLEAN_RESPONSE]
    assert clean[:3].tolist() == _expected("a cat")[:3].tolist() and np.all(clean[3:] == -1)
    _check_labels_match_tokens(out, 3)
    # Autoregressive: the AR shift additionally drops the last input token's label
    tp = _preprocessor(diffusion=False, max_answer_len=3)
    out = tp.tokenize_and_interleave(["q", "a cat"], [], stored_labels=store.example(0))
    assert out["token_label_score"].tolist() == [-1, -1] + _expected("a cat")[:2].tolist()


def test_multi_annotation_matches_regardless_of_order(tmp_path):
    store = _store(tmp_path, ["ans one", "ans two"])
    tp = _preprocessor()
    # Reverse of the store order, as `ExamplePreprocessor` shuffles conversations
    out = tp.tokenize_and_interleave(
        [["q2", "ans two"], ["q1", "ans one"]], [], stored_labels=store.example(0))
    _check_labels_match_tokens(out, len("ans one") + len("ans two"))
    sec, sub, tokens, lab = (out["section_types"], out["subsegment_ids"], out["input_tokens"],
                             out["token_label_score"])
    for text in ["ans one", "ans two"]:
        ids = FakeTokenizer().encode(text)
        found = False
        for seg in np.unique(sub[sec == SEC_CLEAN_RESPONSE]):
            mask = (sec == SEC_CLEAN_RESPONSE) & (sub == seg)
            if tokens[mask][:len(ids)].tolist() == ids:
                assert lab[mask][:len(ids)].tolist() == _expected(text).tolist()
                found = True
        assert found, text
    assert store.stats == dict(hits=2, misses=0, drift=0)


def test_multi_turn(tmp_path):
    store = _store(tmp_path, ["first", "second answer"])
    messages = ["q1", "first", "q2", "second answer"]
    out = _preprocessor().tokenize_and_interleave(messages, [], stored_labels=store.example(0))
    # Every response is noised, so both are looked up and labelled
    _check_labels_match_tokens(out, len("first") + len("second answer"))
    assert store.stats["hits"] == 2

    sec, loss, tokens, positions = (
        out[k] for k in ["section_types", "loss_masks", "input_tokens", "position_ids"])
    # BoS, q1, the first response with its EOS (6 tokens, ending on the block grid without
    # padding) and two copies of the two blocks of 4 it ends in; then q2, the second response
    # with its EOS (14 tokens) and two copies of its four blocks
    first = [SEC_CLEAN_RESPONSE] * 6 + [SEC_NOISE_RESPONSE] * 8 + [SEC_NOISE_RESPONSE + 1] * 8
    second = [SEC_CLEAN_RESPONSE] * 14 + [SEC_NOISE_RESPONSE] * 16 + [SEC_NOISE_RESPONSE + 1] * 16
    assert sec.tolist() == [SEC_BOS] + [SEC_PROMPT] * 2 + first + [SEC_PROMPT] * 2 + second
    assert np.all(loss[sec < SEC_NOISE_RESPONSE] == 0)
    # Every copy is the clean text right before the copies of its turn: the two prompt
    # tokens that complete the first block (no loss), the response and its EOS
    for start, length, clean_start in [(9, 8, 1), (17, 8, 1), (41, 16, 25), (57, 16, 25)]:
        copy, clean = slice(start, start + length), slice(clean_start, clean_start + length)
        assert tokens[copy].tolist() == tokens[clean].tolist()
        assert positions[copy].tolist() == positions[clean].tolist()
        assert (loss[copy] > 0).tolist() == [False] * 2 + [True] * (length - 2)
    # The clean text is numbered consecutively, the copies take no positions
    clean = sec < SEC_NOISE_RESPONSE
    assert positions[clean][1:].tolist() == list(range(len("q1") + 6 + len("q2") + 14))

    # Autoregressive training keeps the loss and the labels of every response
    out = _preprocessor(diffusion=False).tokenize_and_interleave(
        messages, [], stored_labels=store.example(0))
    assert store.stats["hits"] == 4
    assert (out["loss_masks"] > 0).sum() == len("first") + 1 + len("second answer") + 1


def test_vision_tokens_get_fills(tmp_path):
    store = _store(tmp_path, ["a cat"])
    tp = _preprocessor()
    vision = np.array([202, 204, 204, 201])
    out = tp.tokenize_and_interleave(["what is this?", "a cat"], [vision], stored_labels=store.example(0))
    sec = out["section_types"]
    assert (sec == SEC_MULTIMODAL).sum() == len(vision)
    assert np.all(out["token_label_score"][sec == SEC_MULTIMODAL] == -1)
    assert np.all(out["token_label_vec"][sec == SEC_MULTIMODAL] == -7)
    assert out["token_label_vec"].shape == (len(out["input_tokens"]), 2)
    _check_labels_match_tokens(out, len("a cat"))

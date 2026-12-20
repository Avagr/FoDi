"""The data pipeline of this repository against the research code it was cut from

The same inputs go through `olmo` (the molmo2 repository) and through `fodi`, and the outputs
have to be equal, not close: the formatter's messages and the state it leaves the example rng
in, every array of the example preprocessor in the training, inference and AR layouts, packed
rows, collated batches, the batches of the training and evaluation loaders, the dataset
classes the task names resolve to, and the output shapes without the video preprocessor.

Needs `olmo` importable and the Qwen3-8B tokenizer in the local Hugging Face cache; skipped
otherwise. No data is read: the examples are synthetic, with the fields the datasets emit.
"""
import copy
import dataclasses
import importlib
import itertools
from pathlib import Path

import numpy as np
import PIL.Image
import pytest
import torch

olmo = pytest.importorskip("olmo")

from tests.preprocessing.test_saved_config_fields import without_removed  # noqa: E402

PAPER_CONFIG = Path(olmo.__file__).parents[1] / "misc" / "8b_config.yaml"
PACKAGES = ["olmo", "fodi"]


def module(package: str, name: str):
    return importlib.import_module(f"{package}.{name}")


def model_config(package: str, diffusion: bool = True, for_eval: bool = False):
    """The model config of the paper's 8B run. `diffusion=False`: the autoregressive layout
    of the base checkpoints; `for_eval`: the image budget launch_scripts/eval_molmo2.py sets"""
    if not PAPER_CONFIG.exists():
        pytest.skip(f"{PAPER_CONFIG} is missing")
    config = module(package, "models.molmo2.molmo2").Molmo2Config.load(
        str(PAPER_CONFIG), key="model", validate_paths=False)
    if not diffusion:
        config.mm_preprocessor.diffusion_config = None
    if for_eval:
        config.mm_preprocessor.image.max_crops = 24
        config.mm_preprocessor.image.max_images = 20
    return config


@pytest.fixture(scope="module", autouse=True)
def tokenizer():
    try:
        return model_config("olmo").build_tokenizer()
    except OSError as e:
        pytest.skip(f"The tokenizer of the paper config is not in the local cache: {e}")


def assert_same(a, b, where="output"):
    """`a` and `b` are equal, with the same types, dtypes and shapes all the way down"""
    if dataclasses.is_dataclass(a) and not isinstance(a, type):
        assert type(a).__name__ == type(b).__name__, where
        a, b = dataclasses.asdict(a), dataclasses.asdict(b)
    assert type(a) is type(b), f"{where}: {type(a)} != {type(b)}"
    if isinstance(a, dict):
        assert list(a) == list(b), f"{where}: keys {list(a)} != {list(b)}"
        for key in a:
            assert_same(a[key], b[key], f"{where}[{key!r}]")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), f"{where}: {len(a)} != {len(b)} items"
        for i, (x, y) in enumerate(zip(a, b)):
            assert_same(x, y, f"{where}[{i}]")
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape, f"{where}: {a.dtype}{a.shape} != {b.dtype}{b.shape}"
        assert np.array_equal(a, b), where
    elif isinstance(a, torch.Tensor):
        assert a.dtype == b.dtype and a.shape == b.shape, f"{where}: {a.dtype}{a.shape} != {b.dtype}{b.shape}"
        assert torch.equal(a, b), where
    elif isinstance(a, PIL.Image.Image):
        assert_same(np.array(a), np.array(b), where)
    else:
        assert a == b, f"{where}: {a!r} != {b!r}"


# Bookkeeping for context parallelism: the release does not emit it, nothing in `fodi` read it
REFERENCE_ONLY_KEYS = {"cum_token_pooling_bounds", "cum_image_bounds", "offset"}


def shared(output):
    """An output of the reference without `REFERENCE_ONLY_KEYS`"""
    if isinstance(output, dict):
        return {key: shared(value) for key, value in output.items() if key not in REFERENCE_ONLY_KEYS}
    if isinstance(output, list):
        return [shared(value) for value in output]
    return output


def key_sorted(output):
    """`output` with every dict in the order of its keys: `pack` takes the order of a row's keys
    from a set, so it changes with the keys there are, and the collator takes the order of the
    `token_label_*` keys from the row"""
    if isinstance(output, dict):
        return {key: key_sorted(output[key]) for key in sorted(output)}
    if isinstance(output, list):
        return [key_sorted(value) for value in output]
    return output


# ----------------------------------------------------------------------------- formatter

OPTIONS = ["the mitochondrion", "a ribosome", "", "the cell wall"]
STYLE_EXAMPLES = {
    "long_caption": dict(style="long_caption", text="A brown dog runs along a beach."),
    "long_caption with a question": dict(
        style="long_caption", question="Describe every object in the image.", text="A kite."),
    "synthetic_qa": dict(style="synthetic_qa", messages=["What is it?", "A kite.", "What colour?", "Red."]),
    "user_qa": dict(style="user_qa", question="How many birds are there?", answer="Three."),
    "text_sft": dict(style="text_sft", messages=["Name a prime.", "7", "Another one.", "11"]),
    "a_okvqa_da": dict(style="a_okvqa_da", question="What is the man holding?",
                       answers=["bat", "racket", "racket", "bat", "stick"]),
    "okvqa": dict(style="okvqa", question="What sport is this?", answers=["tennis", "tennis", "squash"]),
    "ai2_diagram": dict(style="ai2_diagram", question="Which part makes energy?", options=OPTIONS, answer_idx=0),
    "ai2_diagram with a blank answer": dict(
        style="ai2_diagram", question="Which label is empty?", options=OPTIONS, answer_idx=2),
    "ai2_diagram_no_letter": dict(style="ai2_diagram_no_letter", question="Which letter marks the root?",
                                  unlabelled_options=["A", "B", "C", "D"], answer_idx=3),
    "text_vqa": dict(style="text_vqa", question="What does the sign say?", answers=["stop", "STOP", "stop"]),
    "cosyn_document": dict(style="cosyn_document", question="Who signed the letter?", answer="J. Doe"),
    "cosyn_chart_exp": dict(style="cosyn_chart_exp", question="Which bar is highest?",
                            explanation="The 2020 bar reaches 40, above the others.", answer="2020"),
    "mantis_instruct_mc": dict(style="mantis_instruct_mc", question="Which image shows a cat?",
                               options=["Image 1", "Image 2"], answer_idx=1),
    "chart_qa": dict(style="chart_qa", question="What is the value for March?", answers=["12"]),
    "doc_qa": dict(style="doc_qa", question="What is the invoice number?", answers=["4471", "No. 4471"]),
    "eval_short_answer": dict(style="eval_short_answer", question="How many lines cross?", answer="2"),
    "eval_multiple_choice": dict(style="eval_multiple_choice", question="Where is the cup?",
                                 options=["left", "right"], answer_idx=0),
    "eval_multiple_choice without options": dict(
        style="eval_multiple_choice", question="Where is the cup?\nA. left\nB. right", answer="A"),
    "a_okvqa_mc": dict(style="a_okvqa_mc", question="What is shown?", options=OPTIONS, text="B"),
    "vqa2": dict(style="vqa2", question="What is the total?", text="42"),
}
# (is_training, for_inference): training, evaluation, loss evaluation
FORMATTER_MODES = [(True, False), (False, True), (False, False)]


@pytest.fixture(scope="module")
def formatters():
    return [model_config(package).data_formatter for package in PACKAGES]


@pytest.mark.parametrize("name", list(STYLE_EXAMPLES))
def test_formatter(formatters, name):
    make_random_state = module("olmo", "data.utils").make_random_state
    example = STYLE_EXAMPLES[name]
    shapes = ["tree"] if "messages" in example else ["flat", "tree"]
    for (is_training, for_inference), shape, seed in itertools.product(FORMATTER_MODES, shapes, range(40)):
        results = []
        for formatter in formatters:
            rng = make_random_state(seed, 0)
            if shape == "flat":
                formatted = formatter(copy.deepcopy(example), is_training, for_inference, rng)
            else:
                tree = dict(message_list=[copy.deepcopy(example), copy.deepcopy(example)])
                formatted = formatter(tree, is_training, for_inference, rng)
            results.append(dict(formatted=formatted, rng_state=rng.get_state()))
        assert_same(*results, where=f"{name}, {shape}, seed {seed}, training {is_training}")


def test_formatter_tables_are_verbatim():
    reference, cut = [module(p, "preprocessing.data_formatter") for p in PACKAGES]
    for key in ["long_caption", "chain_of_thought"]:
        assert cut.GENERAL_PROMPTS_V1[key] == reference.GENERAL_PROMPTS_V1[key]
    assert set(cut.GENERAL_PROMPTS_V1) == {"long_caption", "chain_of_thought"}
    reference, cut = [module(p, "data.pixmo_datasets") for p in PACKAGES]
    assert cut.NO_POINT_PREFIX == reference.NO_POINT_PREFIX


# ----------------------------------------------------------------------------- examples


def image(seed: int, height: int, width: int) -> np.ndarray:
    return np.random.RandomState(seed).randint(0, 256, (height, width, 3), dtype=np.uint8)


class Examples:
    """Stands in for a dataset: `get` builds the example from the example rng, as the
    datasets do (the no-pointing prefixes of PixMo, the option order of Mantis)"""

    def __init__(self, builders):
        self.builders = builders

    def __len__(self):
        return len(self.builders)

    def get(self, idx, rng):
        return self.builders[idx](rng)


QUESTIONS = [("How many birds are there?", "Three birds sit on the wire."),
             ("What is behind them?", "A grey sky."),
             ("Is it raining?", "No."),
             ("What colour is the wire?", "Black.")]
PREFIXES = ["", "No pointing: ", "Do not point. "]
LONG_ANSWER = " ".join(f"Sentence {i} of a long answer about nothing." for i in range(40))


def caption_examples(image_file):
    """Shaped like the PixMo sets: message trees over one image"""
    return [
        lambda rng: dict(
            image=image(0, 300, 500), metadata=dict(image_url="u0"),
            message_list=[dict(text="A brown dog runs along a beach.", style="long_caption")]),
        lambda rng: dict(
            image=image(1, 1100, 1700), metadata=dict(image_url="u1"),
            message_list=[dict(question=PREFIXES[rng.randint(0, len(PREFIXES))] + q, answer=a, style="user_qa")
                          for q, a in QUESTIONS]),
        lambda rng: dict(
            image=PIL.Image.fromarray(image(2, 240, 240)), metadata=dict(image_url="u2"),
            message_list=[
                dict(messages=["What is it?", "A kite.", "What colour?", "Red.", "Who flies it?", LONG_ANSWER],
                     style="synthetic_qa"),
                dict(messages=["Where is it?", "Above a field."], style="synthetic_qa")]),
        lambda rng: dict(
            image=str(image_file), metadata=dict(image_url="u3"),
            message_list=[dict(messages=["Describe the sky.", "Clear and blue.", "And the ground?", "Wet sand."],
                               style="synthetic_qa")]),
    ]


def vqa_examples():
    """Shaped like the academic sets: flat examples, trees, two images, a weighted example"""

    def mantis(rng):
        messages = []
        for question in ["Which image shows a cat?", "Which image is darker?"]:
            options = [f"Image {i + 1}" for i in rng.permutation(2)]
            messages.append(dict(question=question, options=options, answer_idx=int(rng.randint(0, 2)),
                                 style="mantis_instruct_mc"))
        return dict(image=[image(10, 400, 300), image(11, 200, 640)], message_list=messages,
                    metadata=dict(example_id="m0", subset="llava_665k_multi"))

    return [
        mantis,
        lambda rng: dict(image=image(12, 64, 900), question="What is the value for March?", answers=["12"],
                         style="chart_qa", weight=2 * 20901 / (20901 + 7398), metadata=dict(is_human=True)),
        lambda rng: dict(image=image(13, 500, 380), question="Which part makes energy?", options=OPTIONS,
                         answer_idx=0, style="ai2_diagram", metadata=dict(example_id=5, abc_label=False)),
        lambda rng: dict(image=image(14, 380, 380), question="Which letter marks the root?",
                         unlabelled_options=["A", "B", "C", "D"], answer_idx=3,
                         style="ai2_diagram_no_letter", metadata=dict(example_id=6, abc_label=True)),
        lambda rng: dict(
            image=image(15, 800, 600), metadata=dict(image_id="c0"),
            message_list=[dict(question=f"Which bar is highest in panel {i}?",
                               explanation="The 2020 bar reaches 40, above the others.", answer="2020",
                               style="cosyn_chart_exp") for i in range(3)]),
        lambda rng: dict(
            image=image(16, 480, 640), metadata=dict(example_id="a0"),
            message_list=[dict(question="What is the man holding?",
                               answers=["bat", "racket", "racket", "bat", "stick"], style="a_okvqa_da")]),
        lambda rng: dict(image=image(17, 333, 517), question="What does the sign say?",
                         answers=["stop", "STOP", "stop"], style="text_vqa", metadata=dict(example_id="t0")),
        lambda rng: dict(image=image(18, 1000, 700), question="What is the invoice number?", answers=["4471"],
                         style="doc_qa", metadata=dict(doc_id=3, example_id=9)),
        lambda rng: dict(
            image=image(19, 420, 420), metadata=dict(image_id="d0"),
            message_list=[dict(question="Who signed the letter?", answer="J. Doe", style="cosyn_document"),
                          dict(question="When?", answer="In May.", style="cosyn_document")]),
    ]


def text_examples():
    """Shaped like tulu4: text only, one multi-turn conversation"""
    return [
        lambda rng: dict(
            metadata=dict(example_id="x0", source="s"),
            message_list=[dict(messages=["Name a prime.", "7", "Another one.", "11", "The largest?", "There is none."],
                               style="text_sft")]),
        lambda rng: dict(
            metadata=dict(example_id="x1", source="s"),
            message_list=[dict(messages=["System: Be brief.\nWhat is an atom?", LONG_ANSWER], style="text_sft")]),
    ]


def eval_examples():
    """Shaped like the examples of the evaluation tasks"""
    return [
        lambda rng: dict(image=image(20, 600, 800), question="How many lines cross?", style="eval_short_answer",
                         metadata=dict(example_id="c0", answer="2", category="cs")),
        lambda rng: dict(image=image(21, 500, 500), question="Please describe the image in detail.",
                         style="long_caption", metadata=dict(example_id="s0", view="scene", annotation="a park")),
        lambda rng: dict(image=image(22, 500, 380), question="Which part makes energy?", options=OPTIONS,
                         answer_idx=0, style="ai2_diagram", metadata=dict(example_id=5, abc_label=False)),
        lambda rng: dict(image=image(23, 1200, 1600), question="Where is the cup?\nA. left\nB. right",
                         style="eval_multiple_choice", metadata=dict(answer="A", question_type="multiple_choice")),
        lambda rng: dict(text="B", question="Which of these is a cell?", style="a_okvqa_mc",
                         options=["<img='a.png'>", "<img='b.png'>", "neither"],
                         metadata=dict(answer="B", example_id="m0", question_type="multiple-choice")),
        lambda rng: dict(image=PIL.Image.fromarray(image(24, 300, 700)), text="42", question="What is the total?",
                         style="vqa2", metadata=dict(answer="42", example_id="m1", question_type="open")),
        lambda rng: dict(image=[image(25, 200, 200), image(26, 500, 380), image(27, 380, 900)],
                         question="Which image completes the first? (A) the second (B) the third", answer="B",
                         style="mantis_instruct_mc",
                         metadata=dict(options=["A", "B"], answer_idx=1, example_id="b0", sub_task="Jigsaw")),
        lambda rng: dict(image=image(28, 640, 480), question="Where is the cup?", options=["left", "right"],
                         answer_idx=1, style="eval_multiple_choice",
                         metadata=dict(example_id=7, source="COCO", task="Relation")),
        lambda rng: dict(image=image(29, 700, 1900), message_list=[dict(text="", style="long_caption")],
                         metadata=dict(example_id="q0", n_images=1, questions_json="[]")),
        lambda rng: dict(image=[image(30, 300, 300), image(31, 300, 420)],
                         message_list=[dict(text="", style="long_caption",
                                            question="You are viewing 2 related images. Describe every image in detail.")],
                         metadata=dict(example_id="q1", n_images=2, questions_json="[]")),
    ]


@pytest.fixture(scope="module")
def image_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("images") / "beach.png"
    PIL.Image.fromarray(image(3, 600, 420)).save(path)
    return path


@pytest.fixture(scope="module")
def train_dataset(image_file):
    return Examples(caption_examples(image_file) + vqa_examples() + text_examples())


def write_store(path, dataset, name, epochs=1):
    """A `visual_loss` store of `dataset` holding random losses for the answers of the first
    `epochs` rng epochs, written with the reference code; later epochs can miss"""
    label_store = module("olmo", "data.label_store")
    columns = module("olmo", "data.label_sources").get_label_source("visual_loss").columns
    preprocessor = model_config("olmo").build_preprocessor(for_inference=False, is_training=True)
    values = np.random.RandomState(7)
    with label_store.LabelStoreWriter(str(path), columns, meta=dict(dataset=name)) as writer:
        for idx in range(len(dataset)):
            units = {}
            for epoch in range(epochs):
                rng = module("olmo", "data.utils").make_random_state(idx, epoch)
                messages = preprocessor.format_text(dataset.get(idx, rng), rng)
                for text in module("olmo", "data.answer_units").assistant_messages(messages):
                    token_ids = preprocessor.tokenizer.encode(text)
                    units[text] = (text, token_ids, {
                        c.name: values.rand(len(token_ids)).astype(np.float32) for c in columns})
            writer.add_example(list(units.values()))
    return path


@pytest.fixture(scope="module")
def train_store(tmp_path_factory, train_dataset):
    return write_store(tmp_path_factory.mktemp("store") / "train", train_dataset, "train")


def open_store(package, path, n):
    label_store = module(package, "data.label_store")
    columns = module(package, "data.label_sources").get_label_source("visual_loss").columns
    store = label_store.LabelStore(str(path), columns=columns, on_miss="warn", name="visual_loss/train")
    assert len(store) == n
    return label_store.LabelStoreSet([store])


# ----------------------------------------------------------------------------- preprocessor

TRAIN_LAYOUTS = {"diffusion": True, "autoregressive": False}


def train_examples(package, diffusion, dataset, store, epochs=(0, 1)):
    """Every example of `dataset` through the training path of `package`, with the store"""
    preprocessor = model_config(package, diffusion).build_preprocessor(
        for_inference=False, is_training=True, max_seq_len=8192)
    wrapped = module(package, "data.dataset").DeterministicDataset(
        dataset, preprocessor, seed=50189, noiser_id=1, dataset_id=3,
        label_stores=open_store(package, store, len(dataset)))
    return [wrapped.get(idx, epoch) for epoch in epochs for idx in range(len(dataset))]


@pytest.mark.parametrize("layout", list(TRAIN_LAYOUTS))
def test_training_examples(layout, train_dataset, train_store):
    reference, cut = [train_examples(p, TRAIN_LAYOUTS[layout], train_dataset, train_store) for p in PACKAGES]
    assert_same(shared(reference), cut)
    keys = set().union(*reference)
    assert {"token_label_loss_full", "token_label_loss_blur", "token_label_noiser", "token_label_dataset",
            "images", "token_pooling", "subsegment_ids", "metadata"} <= keys
    # The store is hit: answers of the first epoch carry their stored losses
    assert any((ex["token_label_loss_full"] >= 0).any() for ex in reference)


@pytest.mark.parametrize("diffusion,normalize_on_gpu", [(True, True), (False, True), (False, False)],
                         ids=["diffusion", "autoregressive", "autoregressive, pixels normalized on the CPU"])
def test_inference_examples(diffusion, normalize_on_gpu):
    dataset = Examples(eval_examples())
    outputs = []
    for package in PACKAGES:
        config = model_config(package, diffusion, for_eval=True)
        # sft.py turns this on for its runs; a base checkpoint is evaluated with its own setting
        config.vision_backbone.normalize_on_gpu = normalize_on_gpu
        preprocessor = config.build_preprocessor(for_inference=True, is_training=False)
        # Two padding examples, as the evaluation loader adds to fill its last batch
        wrapped = module(package, "data.dataset").DeterministicDataset(dataset, preprocessor, seed=691203, n_pad=2)
        outputs.append([wrapped[idx] for idx in range(len(wrapped))])
    assert_same(shared(outputs[0]), outputs[1])
    assert outputs[0][-1]["metadata"]["valid"] is False
    assert outputs[0][0]["images"].dtype == (np.uint8 if normalize_on_gpu else np.float32)


def test_label_store_script_calls(train_dataset):
    """What scripts/build_visual_loss_store.py calls besides the example preprocessor: the
    formatter without pixels, then the tokenization of a message tree and of blurred crops"""
    make_random_state = module("olmo", "data.utils").make_random_state
    outputs = []
    for package in PACKAGES:
        preprocessor = model_config(package, diffusion=False).build_preprocessor(
            for_inference=False, is_training=True, max_seq_len=8192)
        results = []
        for idx in range(len(train_dataset)):
            rng = make_random_state(idx, 0)
            item = train_dataset.get(idx, rng)
            messages = preprocessor.format_text(item, rng)
            result = dict(messages=messages, rng_state=rng.get_state())
            if not isinstance(item.get("image"), (list, tuple)):
                pixels = None if "image" not in item else module(
                    package, "preprocessing.image_preprocessor").load_image(item["image"])
                result["tokenized"] = preprocessor.preprocessor(
                    messages, image=pixels, rng=rng, is_training=True)
                if pixels is not None:
                    result["crops"] = preprocessor.preprocessor.image_preprocessor(
                        pixels[::-1].copy(), is_training=True, rng=rng).images
            results.append(result)
        outputs.append(results)
    assert_same(shared(outputs[0]), outputs[1])


# ----------------------------------------------------------------------------- packing


@pytest.mark.parametrize("layout", list(TRAIN_LAYOUTS))
def test_pack_and_collate(layout, train_dataset, train_store):
    n = len(train_dataset)
    batches = []
    for package in PACKAGES:
        packer = module(package, "data.dynamic_packer")
        examples = train_examples(package, TRAIN_LAYOUTS[layout], train_dataset, train_store, epochs=(0,))
        # Fixed groups within the 18 crops of a row: images with text, two images, a single
        # example, text only
        groups = [[0, 1, n - 1], [4, 5, 6], [2], [n - 2, n - 1]]
        rows = [packer.pack(*[copy.deepcopy(examples[i]) for i in group]) for group in groups]

        # The solver of the training loader over a stream of the examples (None while it buffers)
        solver = packer.PackingConfig(buffer_size=4, image_weight=30, shortcut_max_len_images=False).bulid(8192, 18)
        stream = [solver(i, copy.deepcopy(examples[i % n])) for i in range(3 * n)]
        assert sum(x is not None for x in stream) >= 4

        config = model_config(package, TRAIN_LAYOUTS[layout])
        shapes = config.build_preprocessor(for_inference=False, is_training=True, max_seq_len=8192).get_output_shapes()
        padded = config.build_collator(copy.deepcopy(shapes), "to_max")
        # Packed rows hold a pooling array per example, so the loader lets its shape vary
        utils = module(package, "preprocessing.preprocessor_utils")
        shapes["token_pooling"] = utils.VariablePaddingSpec([1, 1], shapes["token_pooling"].dtype)
        variable = config.build_collator(shapes, "to_max")
        unpadded = config.build_collator(shapes, None)
        solved = [x for x in stream if x is not None]
        batches.append(dict(
            rows=rows, stream=stream,
            packed_batch=variable(copy.deepcopy(rows)),
            solved_batches=[variable(copy.deepcopy(solved[i:i + 2])) for i in range(0, len(solved), 2)],
            unpacked_batch=padded([copy.deepcopy(examples[i]) for i in [0, 1, 4, n - 1]]),
            unpadded_batch=unpadded([copy.deepcopy(examples[i]) for i in [1, 4, n - 1]]),
        ))
    # Padded to the output shapes without packing (no path of the paper), the pooling array
    # takes their width: the reference pads it with the columns of its video preprocessor
    reference, cut = [batch["unpacked_batch"].pop("token_pooling") for batch in batches]
    assert reference.shape == (4, 2632, 9) and cut.shape == (4, 2632, 4)
    assert torch.equal(reference[:, :, :4], cut) and torch.all(reference[:, :, 4:] == -1)
    assert_same(key_sorted(shared(batches[0])), key_sorted(batches[1]))
    assert batches[0]["packed_batch"]["input_ids"].shape == (4, 8192)


# The loaders of the reference take the device mesh of context parallelism, None on the paper's paths
NO_MESH = {"olmo": dict(mesh=None), "fodi": {}}


def loader_config(package, **kwargs):
    data_loader = module(package, "data.data_loader")
    return data_loader.DataLoaderConfig(num_workers=0, persistent_workers=False, pin_memory=False, **kwargs)


def test_training_loader(monkeypatch, tmp_path, image_file):
    """`build_train_dataloader` end to end: the mixture rates, the per-dataset tags and
    stores, the example stream, the packer and the collator"""
    datasets = dict(caption=Examples(caption_examples(image_file)), vqa=Examples(vqa_examples()),
                    text=Examples(text_examples()))
    # A store for two of the three datasets: the third one is filled, with a warning
    for name in ["caption", "vqa"]:
        write_store(tmp_path / "visual_loss" / name / "train", datasets[name], name)
    batches = []
    for package in PACKAGES:
        data_loader = module(package, "data.data_loader")
        monkeypatch.setattr(data_loader, "get_dataset_by_name", lambda name, split: datasets[name])
        config = loader_config(
            package,
            kwargs_mixture=[
                data_loader.KwargsMixture(0.5, [data_loader.WeightedDataset("caption", sampling_rate=1.0)], "caption"),
                data_loader.KwargsMixture(
                    0.1, [data_loader.WeightedDataset("text", sampling_rate=1.0, noise_type="complementary")], "text"),
                data_loader.KwargsMixture(0.4, [data_loader.WeightedDataset("vqa", sampling_rate=0.5)], "vqa"),
            ],
            split="train", seed=50189, sequence_length=8192, pad="to_max", shuffle=True, drop_last=True,
            packing=module(package, "data.dynamic_packer").PackingConfig(
                buffer_size=6, image_weight=30, shortcut_max_len_images=False),
            label_sources=["visual_loss"], label_store_root=str(tmp_path))
        loader = config.build_train_dataloader(model_config(package), global_batch_size=2, **NO_MESH[package])
        assert loader.dataset.dataset_names == ["caption", "text", "vqa"]
        batches.append(list(itertools.islice(loader, 6)))
    assert_same(key_sorted(shared(batches[0])), key_sorted(batches[1]))
    first = batches[0][0]
    assert first["input_ids"].shape == (2, 8192) and first["images"].shape[1:] == (18, 729, 588)
    assert {"token_label_loss_full", "token_label_noiser", "token_label_dataset", "data_worker_state"} <= set(first)
    # Every dataset reached a batch (-1 pads the rows)
    datasets_seen = torch.unique(torch.cat([b["token_label_dataset"] for b in batches[0]]))
    assert set(datasets_seen.tolist()) == {-1, 0, 1, 2}


def test_evaluation_loader(monkeypatch):
    dataset = Examples(eval_examples())
    batches = []
    for package in PACKAGES:
        data_loader = module(package, "data.data_loader")
        monkeypatch.setattr(data_loader, "get_dataset_by_name", lambda name, split: dataset)
        config = loader_config(package, dataset="task", split="test", seed=691203, pad=None, shuffle=True,
                               drop_last=False)
        loader = config.build_eval_dataloader(
            model_config(package, for_eval=True), batch_size=3, for_inference=True, pad_batches=True,
            **NO_MESH[package])
        batches.append(list(loader))
    assert_same(shared(batches[0]), batches[1])
    # Ten examples in four full batches: two are padding
    assert len(batches[0]) == 4
    assert sum(not m.get("valid", True) for batch in batches[0] for m in batch["metadata"]) == 2


# ----------------------------------------------------------------------------- output shapes


@pytest.mark.parametrize("for_eval", [False, True], ids=["training", "evaluation"])
def test_output_shapes_without_the_video_preprocessor(for_eval):
    """The reference pushes a fake clip through its video preprocessor, which only widens
    the pooling array of the output shapes: a width the loaders of the paper's paths discard
    (variable padding under packing, no padding in evaluation)"""
    shapes = []
    for package in PACKAGES:
        preprocessor = model_config(package, for_eval=for_eval).build_preprocessor(
            for_inference=for_eval, is_training=not for_eval, max_seq_len=None if for_eval else 8192)
        shapes.append({k: (tuple(v.shape), np.dtype(v.dtype)) for k, v in preprocessor.get_output_shapes().items()})
    reference, cut = shapes
    assert list(reference) == list(cut)
    for key in reference:
        if key == "token_pooling":
            (rows, width), dtype = reference[key]
            assert width == 9 and cut[key] == ((rows, 4), dtype)
        else:
            assert reference[key] == cut[key]


# ----------------------------------------------------------------------------- config fields


def test_serialized_config_fields():
    """The formatter and preprocessor blocks of a saved config hold the same keys and
    values under both packages, and the classes behind them the same defaults, but for the
    settings that loading removes for this release (the diffusion block belongs to another
    module)"""
    from omegaconf import OmegaConf

    def blocks(package, formatter, preprocessor):
        out = dict(data_formatter=OmegaConf.to_container(OmegaConf.structured(formatter)),
                   mm_preprocessor=OmegaConf.to_container(OmegaConf.structured(preprocessor)))
        if package == "olmo":
            out = {section: without_removed(block, section) for section, block in out.items()}
        out["mm_preprocessor"].pop("diffusion_config", None)
        return out

    saved, defaults = [], []
    for package in PACKAGES:
        config = model_config(package)
        saved.append(blocks(package, config.data_formatter, config.mm_preprocessor))
        defaults.append(blocks(package, type(config.data_formatter), type(config.mm_preprocessor)))
    assert_same(*saved)
    assert_same(*defaults)
    assert len(saved[0]["data_formatter"]) == 10 and "video" not in saved[0]["mm_preprocessor"]
    assert len(saved[0]["mm_preprocessor"]["image"]) == 13


# ----------------------------------------------------------------------------- dataset names

TRAIN_DATASETS = [
    "pixmo_cap", "pixmo_cap_qa", "pixmo_ask_model_anything", "tulu4", "a_okvqa_da", "okvqa",
    "ai2_diagram_v2_mix_transparent", "text_vqa", "cosyn_document",
    "mantis_instruct_llava_665k_multi_multi_only_max2", "cosyn_chart_exp", "chart_qa_weighted", "doc_qa",
]
# The split `get_evaluation` hands to `get_dataset_by_name` for every evaluation task
EVAL_DATASETS = {
    "charxiv_reasoning": "validation", "charxiv_descriptive": "validation", "capability": "test",
    "capability_1in5": "test", "ai2_diagram_v2_mix_transparent": "test",
    "real_world_qa_no_instruction": "test", "mmmu_test": "validation", "blink": "validation",
    "cv_bench": "test", "caption_qa": "all",
}


def resolve(package, name, split):
    """The class `name` resolves to, the arguments it is built with and its class-level
    settings (hub paths, folders, splits); `__init__` is patched out as
    `get_dataset_class_by_name` does, so no data is read"""
    get_dataset = module(package, "data.get_dataset")
    classes = get_dataset.get_all_dataset_classes()
    originals = {cls: cls.__init__ for cls in classes}

    def record(self, *args, **kwargs):
        self.init_args = (args, kwargs)

    try:
        for cls in classes:
            cls.__init__ = record
        dataset = get_dataset.get_dataset_by_name(name, split)
    finally:
        for cls, init in originals.items():
            cls.__init__ = init
    cls = type(dataset)
    settings = {k: v for k, v in vars(cls).items()
                if not k.startswith("__") and not callable(v) and not isinstance(v, (classmethod, staticmethod))}
    return cls.__name__, dataset.init_args, settings


@pytest.mark.parametrize("name,split", [(name, "train") for name in TRAIN_DATASETS] + list(EVAL_DATASETS.items()))
def test_dataset_names_resolve_to_the_same_classes(name, split):
    reference, cut = [resolve(package, name, split) for package in PACKAGES]
    assert_same(reference, cut)
    by_name = [module(package, "data.get_dataset").get_dataset_class_by_name(name) for package in PACKAGES]
    assert by_name[0].__name__ == by_name[1].__name__ == reference[0]
    assert by_name[0].text_only == by_name[1].text_only == (name == "tulu4")


# ----------------------------------------------------------------------------- dataset rows

# For every dataset name, the attributes its `__init__` leaves on the instance, with one row
# shaped like the data it loads: `get` is compared on it without loading anything
PIXMO_IMAGE = "/data/pixmo_images/0a1b2c"
DATASET_ROWS = {
    "pixmo_cap": dict(mode="captions", data=[dict(
        image=PIXMO_IMAGE, caption="A kite over a field.", transcripts=["a kite", "it flies"], image_url="u")]),
    "pixmo_cap_qa": dict(prefix_how_many=True, style="synthetic_qa", data=[dict(
        image=PIXMO_IMAGE, image_url="u",
        question=["[USER] How many kites are there? [ASSISTANT]",
                  "[USER] What is it? [ASSISTANT] A kite. [USER] How many people fly it? [ASSISTANT]"],
        answer=["Two.", "One."])]),
    "pixmo_ask_model_anything": dict(prefix_how_many=True, flat=False, data=[dict(
        image=PIXMO_IMAGE[:-3] + "/0a1/0a1b2c", image_url="u",
        question=[" How many kites are in the sky? ", "What colour is it?"], answer=["Two.", "Red."])]),
    "tulu4": dict(data=[dict(id="t0", source="s", messages=[
        dict(role="system", content="Be brief."), dict(role="user", content="Name a prime."),
        dict(role="assistant", content="7"), dict(role="user", content="Another.")])]),
    "a_okvqa_da": dict(direct_answer=True, split="train", data=[{
        "image": "images/coco/train2017/1.jpg", "metadata/image_id": 1,
        "message_list": [dict(question="What is held?", direct_answers=["bat", "bat", "stick"], question_id="q1",
                              choices=["bat", "ball"], answer_idx=0)]}]),
    "okvqa": dict(flatten_annotations=True, data=[dict(
        image="images/coco/train2014/2.jpg", image_id=2,
        qas=[dict(question="What sport?", question_id=7, answers=[dict(raw_answer="tennis"), dict(raw_answer="squash")])])]),
    "ai2_diagram_v2_mix_transparent": dict(split="train", boxes="both", dataset=[
        dict(image="i", question="Which part?", correct_answer=1, question_id="d1", image_id="5", abc_label=True,
             has_transparent_box=True, answer_texts=["a", "b", "root"], option_is_abc=[True, True, False]),
        dict(image="i", question="Which part?", correct_answer=0, question_id="d2", image_id="5", abc_label=False,
             has_transparent_box=False, answer_texts=["leaf", "root"], option_is_abc=[False, False])]),
    "text_vqa": dict(style="text_vqa", hf_source="allenai/molmo2-text-vqa", sample=None, data=[{
        "image": "text_vqa/train_images/3.jpg", "question": "What does it say?", "answers": ["stop", "STOP"],
        "metadata/image_id": "3", "metadata/example_id": 11}]),
    "cosyn_document": dict(doc_type="document", use_exp=False, split="train", dataset=[dict(
        image="i", id="c1", qa_pairs=dict(question=["Who signed?", "When?"], explanation=["e1", "e2"],
                                           answer=["J. Doe", "May"]))]),
    "cosyn_chart_exp": dict(doc_type="chart", use_exp=True, split="train", dataset=[dict(
        image="i", id="c2", qa_pairs=dict(question=["Which bar?"], explanation=["The 2020 bar is highest."],
                                           answer=["2020"]))]),
    "mantis_instruct_llava_665k_multi_multi_only_max2": dict(
        split="train", direct_answer=False, style="mantis_instruct_mc", flat=False, data=[dict(
            images=["mantis-instruct/llava_665k_multi/train_images/a.jpg", "mantis-instruct/llava_665k_multi/train_images/b.jpg"],
            example_id="e1", subset="llava_665k_multi", oe_question=["q1", "q2"], direct_answer=["a1", "a2"],
            mc_question=["For the image 1, what is shown?", "For the image 2, what is shown?"],
            choices=[["a cat", "a dog", "a fox", "an owl"], ["red", "green", "blue"]], correct_choice_idx=[2, 0])]),
    "chart_qa_weighted": dict(weighted=True, parts="both", dataset=[
        dict(image="i", query="Value in March?", label=["12"], human_or_machine=0),
        dict(image="i", query="Value in May?", label=["15"], human_or_machine=1)]),
    "doc_qa": dict(split="train", data=[dict(
        image="docqa/documents/x.png", question="Invoice number?", answers=["4471"],
        metadata=dict(doc_id=3, question_types=["form"], example_id=9))]),
    "charxiv_reasoning": dict(mode="reasoning", dataset=[dict(
        image="i", figure_path="images/12.jpg", category="cs", reasoning_q="Which line is highest?",
        reasoning_a_type=2, reasoning_a="blue")]),
    "charxiv_descriptive": dict(mode="descriptive", dataset=[dict(
        image="i", figure_path="images/12.jpg", category="cs", subplot_row=2, subplot_col=1, subplot_loc=[1, 1],
        descriptive_q1=1, descriptive_a1="Title", descriptive_q2=5, descriptive_a2="3",
        descriptive_q3=12, descriptive_a3="4", descriptive_q4=19, descriptive_a4="2")] * 2),
    "capability": dict(data=[dict(
        file_path="data/OCR/OCR_0.jpg", file_id="OCR_0", task="OCR", data_type="image", annotation="EXIT")]),
    "real_world_qa_no_instruction": dict(mode="no_instruction", dataset=[
        dict(image="i", answer="A", question="Where is the cup?\nA. left\nB. right\nPlease answer directly with "
                                              "only the letter of the correct option and nothing else."),
        dict(image="i", answer="2", question="How many cups?\nPlease answer directly with a single word or number.")]),
    "mmmu_test": dict(use_multi_image=False, data=[
        dict(id="m0", question_type="multiple-choice", question="Which is a cell? <image 1>", answer="B",
             options="['a rock', 'a cell', 'a cloud']", image_1="i", **{f"image_{i}": None for i in range(2, 8)}),
        dict(id="m1", question_type="multiple-choice", question="Which image shows a cell?", answer="A",
             options="[\"<img='a.png'>\", \"<img='b.png'>\"]", image_1="i", image_2="j",
             **{f"image_{i}": None for i in range(3, 8)}),
        dict(id="m2", question_type="open", question="How many?", answer="4", options="[]", image_1="i",
             **{f"image_{i}": None for i in range(2, 8)})]),
    "blink": dict(data=[
        dict(idx="b0", sub_task="Jigsaw", prompt="Which fits? (A) one (B) two", choices=["one", "two"], answer="(B)",
             image_1="i", image_2="j", image_3=None, image_4=None),
        dict(idx="b1", sub_task="Counting", prompt="How many? (A) 1 (B) 2", choices=["1", "2"], answer="(A)",
             image_1="i", image_2=None, image_3=None, image_4=None)]),
    "cv_bench": dict(dataset=[dict(
        image="i", question="Where is the cup?", choices=["left", "right"], answer="(B)", idx=4, source="COCO",
        task="Relation")]),
    "caption_qa": dict(split="all", permutations={("img0", 0): [1, 0, 2]}, dataset=[
        dict(id="img0", domain="natural", images=["i"], questions=[
            dict(question="Is it a kite?", choices=["Yes", "No"], answer="Yes", category=["object"], source="s"),
            dict(question="What colour?", choices=["red", "blue", "green"], answer="red", category=["colour"])]),
        dict(id="img1", domain="embodiedai", images=["i", "j"], questions=[])]),
}


class Rows(list):
    """Rows that come out as new dicts on every access, as from a `datasets.Dataset`"""

    def __getitem__(self, item):
        return copy.deepcopy(super().__getitem__(item))


@pytest.mark.parametrize("name", list(DATASET_ROWS))
def test_dataset_examples(name):
    make_random_state = module("olmo", "data.utils").make_random_state
    outputs = []
    for package in PACKAGES:
        cls = module(package, "data.get_dataset").get_dataset_class_by_name(name)
        dataset = cls.__new__(cls)
        for key, value in DATASET_ROWS[name].items():
            setattr(dataset, key, Rows(value) if key in ("data", "dataset") else value)
        examples = []
        for seed, idx in itertools.product(range(8), range(len(dataset))):
            rng = make_random_state(seed, 0)
            examples.append(dict(example=dataset.get(idx, rng), rng_state=rng.get_state()))
        outputs.append(examples)
    assert_same(*outputs)


def test_doc_qa_reads_its_local_file(tmp_path, monkeypatch):
    import json
    rows = [dict(data_split="train", image="documents/x.png", question="Invoice number?", answers=["4471"],
                 docId=3, questionId=9, question_types=["form"])]
    (tmp_path / "train_v1.0_withQT.json").write_text(json.dumps(dict(data=rows)))
    loaded = []
    for package in PACKAGES:
        cls = module(package, "data.academic_image_datasets").DocQa
        monkeypatch.setattr(cls, "home", str(tmp_path))
        dataset = cls("train")
        loaded.append([dataset.get(i, np.random) for i in range(len(dataset))])
    assert_same(*loaded)
    assert loaded[0][0]["image"] == str(tmp_path / "documents/x.png")

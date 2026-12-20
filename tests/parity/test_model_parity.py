"""The model, the diffusion subsystem and the training launcher of this repository (`fodi`)
against the research code they were cut from (`olmo`, the molmo2 repository)

A tiny random model with the settings of the paper's 8B run is built in both packages with
the same weights, and the same inputs go through both: the forward passes, the decoding
loops, the noisers and the noising step of the trainer have to give the same outputs (equal,
not close) and leave the random generators in the same state. The batches are built by the
preprocessing of the research code, so both models see the same tensors.

Needs `olmo` importable and the Qwen3-8B tokenizer in the local Hugging Face cache; skipped
otherwise. CPU only.
"""
import copy
import dataclasses
import importlib
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

olmo = pytest.importorskip("olmo")
from olmo.data.dynamic_packer import pack  # noqa: E402

from tests.preprocessing.test_saved_config_fields import without_removed  # noqa: E402

OLMO_ROOT = Path(olmo.__file__).parents[1]
PACKAGES = ["olmo", "fodi"]
BLOCK_SIZE = 8
EOS = 151645


def module(package, name):
    return importlib.import_module(f"{package}.{name}")


def paper_config(package, name="8b_config.yaml"):
    path = OLMO_ROOT / "misc" / name
    if not path.exists():
        pytest.skip(f"{path} is missing")
    Molmo2Config = module(package, "models.molmo2.molmo2").Molmo2Config
    return Molmo2Config.load(str(path), key="model", validate_paths=False)


def tiny_config(package, weight_tying):
    """The model config of the paper's 8B run, shrunk, with the image budget of its evals"""
    config = paper_config(package)
    llm, vit = config.llm, config.vision_backbone.vit
    llm.d_model, llm.n_heads, llm.n_kv_heads, llm.head_dim = 64, 4, 2, 16
    llm.mlp_hidden_size, llm.n_layers = 128, 2
    llm.weight_tying = weight_tying
    vit.image_emb_dim, vit.image_num_heads, vit.image_num_key_value_heads, vit.image_head_dim = 32, 4, 4, 8
    vit.image_mlp_dim, vit.image_num_layers = 64, 10
    if package == "olmo":
        # Loading removes the setting for this release
        llm.init_path = vit.init_path = None
    config.mm_preprocessor.image.max_crops = 24
    config.mm_preprocessor.image.max_images = 20
    return config


def image(seed, height, width):
    return np.random.RandomState(seed).randint(0, 256, (height, width, 3), dtype=np.uint8)


def collate(config, examples, for_inference, rows=None):
    """A batch of the research code's pipeline; `rows` packs the examples it lists into one
    sequence each"""
    preprocessor = config.build_preprocessor(for_inference=for_inference, is_training=False)
    examples = [preprocessor(example, np.random.RandomState(i)) for i, example in enumerate(examples)]
    if rows is not None:
        examples = [pack(*[examples[i] for i in row]) if len(row) > 1 else examples[row[0]] for row in rows]
    batch = config.build_collator(preprocessor.get_output_shapes(), None)(examples)
    return {k: v for k, v in batch.items() if isinstance(v, torch.Tensor)}


PROMPTS = [
    dict(style="user_qa", question="What is shown here?", image=image(0, 300, 500)),
    dict(style="user_qa", question="What changed between the images?",
         image=[image(1, 400, 300), image(2, 200, 640)]),
    dict(style="user_qa", question="Name a prime number."),
    dict(image=image(3, 300, 300), message_list=[
        dict(style="user_qa", messages=["What is it?", "A red kite.", "And what colour is the sky?"])]),
    dict(style="text_vqa", question="apple river seven", image=image(4, 200, 300)),
    dict(style="user_qa", question="apple river seven green apple river seven"),
]
TRAINING_EXAMPLES = [
    dict(style="user_qa", question="What is shown here?", answer="A red kite in the sky.", image=image(5, 300, 500)),
    dict(style="user_qa", question="Name a prime number.", answer="Seven is one."),
    dict(image=image(6, 260, 200), message_list=[dict(style="user_qa", messages=[
        "What is it?", "A red kite.", "And what colour is the sky?", "Blue, with a few clouds near the hills."])]),
    dict(style="user_qa", question="Count to three.", answer="One, two, three."),
    dict(style="text_vqa", question="What does the sign say?", answer="Stop", image=image(7, 240, 240)),
    dict(style="user_qa", question="Why is the sky blue?",
         answer="Air scatters the short blue waves of sunlight more than the long red ones."),
]
# Two rows that pack two examples each, two rows of one; the last row is text only
TRAINING_ROWS = [[0, 1], [2], [4, 3], [5]]


@pytest.fixture(scope="module", params=[False, True], ids=["untied", "tied"])
def models(request):
    configs = {package: tiny_config(package, request.param) for package in PACKAGES}
    try:
        tokenizer = configs["olmo"].build_tokenizer()
    except OSError as e:
        pytest.skip(f"The tokenizer of the paper config is not in the local cache: {e}")
    assert tokenizer.eos_token_id == EOS

    torch.manual_seed(0)
    reference = configs["olmo"].build_model(diffusion_config=configs["olmo"].mm_preprocessor.diffusion_config)
    # Wide random weights: the best token of a position leads by far more than rounding
    for parameter in reference.parameters():
        if parameter.ndim >= 2:
            torch.nn.init.normal_(parameter, std=0.1)
    # A head that often prefers EOS, so that some answers end
    if request.param:
        reference.transformer.wte.embedding.data[EOS] *= 3
    else:
        reference.transformer.ff_out.weight.data[EOS] *= 10
    state_dict = reference.state_dict()

    diffusion, plain = {"olmo": reference.eval()}, {}
    cut = configs["fodi"].build_model(diffusion_config=configs["fodi"].mm_preprocessor.diffusion_config)
    cut.load_state_dict(state_dict)
    diffusion["fodi"] = cut.eval()
    for package in PACKAGES:
        plain[package] = configs[package].build_model()
        plain[package].load_state_dict(state_dict)
        plain[package].eval()

    # The base checkpoints carry no diffusion config: their batches have the AR layout
    ar_config = copy.deepcopy(configs["olmo"])
    ar_config.mm_preprocessor.diffusion_config = None
    training = collate(configs["olmo"], TRAINING_EXAMPLES, for_inference=False, rows=TRAINING_ROWS)
    add_label_channels(training)
    return SimpleNamespace(
        configs=configs, diffusion=diffusion, plain=plain,
        prompts=collate(configs["olmo"], PROMPTS, for_inference=True),
        training=training,
        ar_prompts=collate(ar_config, PROMPTS, for_inference=True),
        ar_training=collate(ar_config, TRAINING_EXAMPLES, for_inference=False, rows=TRAINING_ROWS),
    )


def add_label_channels(batch):
    """What the label stores and the mixture attach to a training batch: the two losses of
    the `visual_loss` store on most answer tokens (-1: no stored value), and the noiser tag
    of the text-only last row, as `apply_text_only_noise_types` routes tulu4"""
    generator = torch.Generator().manual_seed(11)
    answer = batch["loss_masks"] > 0
    scored = answer & (torch.rand(answer.shape, generator=generator) < 0.8)
    for name in ["loss_full", "loss_blur"]:
        loss = torch.rand(answer.shape, generator=generator) * 3
        batch[f"token_label_{name}"] = torch.where(scored, loss, -1.0)
    batch["token_label_noiser"] = torch.full_like(batch["input_ids"], -1)
    batch["token_label_noiser"][-1][batch["input_ids"][-1] != -1] = 0


def diffusion_config(package, noise_type, **kwargs):
    return module(package, "config").DiffusionConfig(
        block_size=BLOCK_SIZE, noise_lower_bound=0.3, noise_upper_bound=0.8, noise_type=noise_type,
        num_noised_repetitions=2, noise_level_shape="gaussian", visual_independent_copies=True,
        log_masking_samples=0, **kwargs)


# --------------------------------------------------------------------------- the models


def parameter_names(model, parameters):
    names = {id(parameter): name for name, parameter in model.named_parameters()}
    return sorted(names[id(parameter)] for parameter in parameters)


@pytest.mark.parametrize("kind", ["diffusion", "plain"])
def test_the_models_have_the_same_parameters(models, kind):
    reference, cut = getattr(models, kind)["olmo"], getattr(models, kind)["fodi"]
    assert type(cut).__name__ == type(reference).__name__
    assert list(cut.state_dict()) == list(reference.state_dict())
    for name, value in reference.state_dict().items():
        assert torch.equal(cut.state_dict()[name], value), name
    assert cut.num_params() == reference.num_params()
    assert cut.num_params(include_embedding=False) == reference.num_params(include_embedding=False)
    # The parameter groups of the optimizer
    for group in ["get_connector_parameters", "get_vit_parameters", "get_llm_parameters",
                  "get_non_weight_decay_params"]:
        assert parameter_names(cut, getattr(cut, group)()) == \
            parameter_names(reference, getattr(reference, group)()), group

    # Under activation checkpointing, as the trainer wraps the blocks
    reference, cut = copy.deepcopy(reference), copy.deepcopy(cut)
    reference.apply_activation_checkpointing()
    cut.apply_activation_checkpointing()
    assert list(cut.state_dict()) == list(reference.state_dict())
    assert [name for name, _ in cut.named_parameters()] == [name for name, _ in reference.named_parameters()]


def noised(models, seed=0):
    """The training batch after the noising step of the research code"""
    config = models.configs["olmo"].mm_preprocessor.diffusion_config
    batch = dict(models.training)
    torch.manual_seed(seed)
    noiser = module("olmo", "diffusion.noisers").PerDatasetNoiser(config, noise_type_table=["complementary"])
    batch["input_ids"], _ = noiser(batch, batch["loss_masks"] > 0)
    masked = batch["input_ids"] == config.mask_token_id
    assert masked.any() and (masked.sum(dim=1) > 0).all()
    batch["response_mask"] = masked
    return batch


def attention_rule(package, config, batch, kind):
    utils = module(package, "diffusion.utils")
    builder = utils.MultimodalBlockAttentionBias if kind == "dense" else utils.FlexBlockAttentionMask
    with torch.compiler.set_stance("force_eager"):
        return builder(config)(
            batch["section_types"], batch["subsegment_ids"], batch["position_ids"], torch.float32)


FORWARD_KEYS = ["input_ids", "images", "token_pooling", "position_ids", "subsegment_ids",
                "section_types", "labels", "loss_masks", "response_mask"]


@pytest.mark.parametrize("mode", ["eval", "train", "train_with_checkpointing"])
@pytest.mark.parametrize("attention", ["dense", "flex"])
def test_the_diffusion_forward_gives_the_same_logits(models, attention, mode):
    batch = noised(models)
    logits, rules, rng_states = {}, {}, {}
    for package in PACKAGES:
        model = copy.deepcopy(models.diffusion[package])
        if mode == "train_with_checkpointing":
            model.apply_activation_checkpointing()
        model.train(mode != "eval")
        rules[package] = attention_rule(
            package, models.configs[package].mm_preprocessor.diffusion_config, batch, attention)
        key = "attention_bias" if attention == "dense" else "block_mask"
        torch.manual_seed(1)
        # Eager flex attention has no backward on a CPU
        with torch.set_grad_enabled(mode != "eval" and attention == "dense"):
            output = model(**{k: batch[k] for k in FORWARD_KEYS}, **{key: rules[package]},
                           response_logits_only=True)
        logits[package] = output.logits.detach()
        rng_states[package] = torch.get_rng_state()

    if attention == "dense":
        assert torch.equal(rules["fodi"], rules["olmo"])
    else:
        for name in ["kv_num_blocks", "kv_indices", "full_kv_num_blocks", "full_kv_indices"]:
            assert torch.equal(getattr(rules["fodi"], name), getattr(rules["olmo"], name)), name
    assert logits["olmo"].shape == (int(batch["response_mask"].sum()), 151936)
    assert torch.isfinite(logits["olmo"]).all()
    assert torch.equal(logits["fodi"], logits["olmo"])
    # The residual dropout of the blocks draws from the generator the noisers share
    assert torch.equal(rng_states["fodi"], rng_states["olmo"])
    if mode != "eval":
        eval_logits = models.diffusion["olmo"](
            **{k: batch[k] for k in FORWARD_KEYS},
            attention_bias=attention_rule("olmo", models.configs["olmo"].mm_preprocessor.diffusion_config,
                                          batch, "dense"),
            response_logits_only=True).logits
        assert not torch.equal(logits["olmo"], eval_logits), "no dropout was drawn"


def remasker(package, kind, mask_id):
    remaskers = module(package, "diffusion.remaskers")
    if isinstance(kind, int):
        return remaskers.TopKRemasker(kind, EOS, mask_id)
    return remaskers.ThresholdRemasker(kind, k=1, eos_id=EOS, mask_id=mask_id)


def decode(models, package, kind, model=None, max_steps=40):
    config = models.configs[package].mm_preprocessor.diffusion_config
    model = model or models.diffusion[package]
    return model.generate(dict(models.prompts), max_steps=max_steps,
                          sampler=remasker(package, kind, config.mask_token_id))


def assert_same_decoding(cut, reference):
    assert len(cut.token_ids) == len(reference.token_ids) == len(PROMPTS)
    for field in ["token_ids", "unmasked_per_pass", "unmask_pass"]:
        for i, (a, b) in enumerate(zip(getattr(cut, field), getattr(reference, field))):
            assert np.array_equal(a, b), (field, i)
    assert torch.equal(cut.scores, reference.scores)


@pytest.mark.parametrize("kind", [1, 2, 8, 0.5, 0.85], ids=["top_1", "top_2", "top_8", "threshold_0.5", "threshold_0.85"])
def test_block_diffusion_decoding_gives_the_same_tokens(models, kind):
    reference = decode(models, "olmo", kind)
    assert_same_decoding(decode(models, "fodi", kind), reference)

    lengths = [len(tokens) for tokens in reference.token_ids]
    assert max(lengths) > BLOCK_SIZE, "no row decoded a second block"
    # Prompts of different lengths share their first block with different prompt tails
    assert len({length % BLOCK_SIZE for length in lengths}) > 1
    passes = [len(row) for row in reference.unmasked_per_pass]
    if kind == 1:
        assert all(row.tolist() == [1] * len(row) for row in reference.unmasked_per_pass)
    elif kind == 8:
        assert max(max(row) for row in reference.unmasked_per_pass) > 1
    assert all(n > 0 for n in passes)


def test_the_decoding_test_covers_the_stop_rule(models):
    """Some answer ends before the budget and some answer does not"""
    tokens = [row.tolist() for row in decode(models, "olmo", 1).token_ids]
    assert any(EOS in row for row in tokens) and any(EOS not in row for row in tokens)


def test_block_diffusion_decoding_gives_the_same_tokens_in_bfloat16(models):
    """The evaluation setting of the paper: bfloat16 weights under autocast"""
    outputs = {}
    for package in PACKAGES:
        model = copy.deepcopy(models.diffusion[package]).to(torch.bfloat16)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            outputs[package] = decode(models, package, 1, model=model, max_steps=24)
    assert_same_decoding(outputs["fodi"], outputs["olmo"])


AR_FORWARD_KEYS = ["input_ids", "images", "token_pooling", "position_ids", "subsegment_ids"]


@pytest.mark.parametrize("mode", ["eval", "train"])
@pytest.mark.parametrize("attention", ["dense", "varlen_plan"])
def test_the_autoregressive_forward_gives_the_same_logits(models, attention, mode):
    """`Molmo2.forward` on a packed training batch of the AR layout: the dense mask with the
    bidirectional image tokens of the paper config, and the varlen plan of the label-store
    script (on a CPU its documents run through the SDPA reference) with its crop mask, which
    keeps the padding crops of the text-only row out of the ViT"""
    batch = models.ar_training
    assert models.configs["fodi"].bi_directional_attn == "image_tokens"
    assert (batch["subsegment_ids"].amax(dim=1) >= 100000).any(), "no packed row"
    logits = {}
    for package in PACKAGES:
        model = copy.deepcopy(models.plain[package]).train(mode == "train")
        kwargs = {}
        if attention == "varlen_plan":
            kwargs["attn_plan"] = model.build_attn_plan(batch["input_ids"], batch["subsegment_ids"])
            kwargs["crop_mask"] = torch.ones(batch["images"].shape[:2], dtype=torch.bool)
            kwargs["crop_mask"][-1] = False
        torch.manual_seed(1)
        with torch.no_grad():
            logits[package] = model(**{k: batch[k] for k in AR_FORWARD_KEYS}, **kwargs).logits
    assert logits["olmo"].shape == (*batch["input_ids"].shape, 151936)
    valid = batch["input_ids"] != -1
    assert torch.isfinite(logits["olmo"][valid]).all()
    assert torch.equal(logits["fodi"], logits["olmo"])


def test_the_response_dropout_of_a_base_checkpoint_draws_the_same(models):
    """The base checkpoints may carry `response_residual_dropout`, which `get_model` turns
    off for the paper runs: the blocks then drop the response positions at their own rate"""
    batch = models.ar_training
    logits, rng_states = {}, {}
    for package in PACKAGES:
        config = copy.deepcopy(models.configs[package])
        config.llm.residual_dropout, config.llm.response_residual_dropout = 0.0, 0.1
        model = config.build_model()
        model.load_state_dict(models.plain[package].state_dict())
        model.train()
        torch.manual_seed(1)
        with torch.no_grad():
            logits[package] = model(**{k: batch[k] for k in AR_FORWARD_KEYS},
                                    response_mask=batch["loss_masks"] > 0).logits
        rng_states[package] = torch.get_rng_state()
    assert torch.equal(logits["fodi"], logits["olmo"])
    assert torch.equal(rng_states["fodi"], rng_states["olmo"])
    assert not torch.equal(rng_states["olmo"], torch.manual_seed(1).get_state()), "no dropout was drawn"


def test_greedy_decoding_gives_the_same_tokens(models):
    outputs = {package: models.plain[package].generate(dict(models.ar_prompts), max_steps=24)
               for package in PACKAGES}
    assert outputs["olmo"].token_ids.shape[:2] == (len(PROMPTS), 1)
    assert torch.equal(outputs["fodi"].token_ids, outputs["olmo"].token_ids)
    assert torch.equal(outputs["fodi"].scores, outputs["olmo"].scores)
    rows = outputs["olmo"].token_ids[:, 0]
    assert len({tuple(row.tolist()) for row in rows}) > 1, "every prompt decoded the same tokens"


# --------------------------------------------------------------------------- the noisers


NOISE_TYPES = ["uniform", "complementary", "visual", "mix[visual:0.75,complementary:0.25]"]


def build_noiser(package, noise_type, routed, **kwargs):
    config = diffusion_config(package, noise_type, **kwargs)
    noisers = module(package, "diffusion.noisers")
    if routed:
        return noisers.PerDatasetNoiser(config, noise_type_table=["complementary"])
    return noisers.NOISER_REGISTRY[config.noise_type](config)


def noiser_batch(models, routed):
    batch = dict(models.training)
    if not routed:
        del batch["token_label_noiser"]
    return batch


def assert_same_noise(cut, reference, batch, mask_id):
    (cut_ids, cut_level), (reference_ids, reference_level) = cut, reference
    assert torch.equal(cut_ids, reference_ids)
    assert cut_level.dtype == reference_level.dtype and torch.equal(cut_level, reference_level)
    masked = reference_ids == mask_id
    assert masked.any() and not masked[batch["loss_masks"] <= 0].any()


@pytest.mark.parametrize("routed", [False, True], ids=["plain", "per_dataset"])
@pytest.mark.parametrize("noise_type", NOISE_TYPES)
def test_the_noisers_draw_the_same_masks_from_the_global_generator(models, noise_type, routed):
    """`noising_seed: null`, the setting of the paper runs: the draws come from the generator
    that the dropout of the model shares, so its state afterwards has to agree too"""
    batch = noiser_batch(models, routed)
    noising_mask = batch["loss_masks"] > 0
    for seed in range(3):
        outputs, rng_states = {}, {}
        for package in PACKAGES:
            noiser = build_noiser(package, noise_type, routed)
            torch.manual_seed(seed)
            outputs[package] = noiser(batch, noising_mask)
            rng_states[package] = torch.get_rng_state()
        assert_same_noise(outputs["fodi"], outputs["olmo"], batch, noiser.diffusion_config.mask_token_id)
        assert torch.equal(rng_states["fodi"], rng_states["olmo"])


@pytest.mark.parametrize("routed", [False, True], ids=["plain", "per_dataset"])
@pytest.mark.parametrize("noise_type", NOISE_TYPES)
def test_the_noisers_draw_the_same_masks_from_a_seeded_generator(models, noise_type, routed):
    batch = noiser_batch(models, routed)
    noising_mask = batch["loss_masks"] > 0
    outputs, generator_states = {}, {}
    for package in PACKAGES:
        context = module(package, "diffusion.context")
        generator = torch.Generator()
        generator.manual_seed(context.derive_noising_seed(1234, 17, 2))
        noiser = build_noiser(package, noise_type, routed, noising_seed=1234)
        torch.manual_seed(0)
        outputs[package] = noiser(
            batch, noising_mask, ctx=context.NoisingContext(global_step=17, generator=generator))
        generator_states[package] = generator.get_state()
        # The seeded draws leave the global generator alone
        assert torch.equal(torch.get_rng_state(), torch.manual_seed(0).get_state())
    assert_same_noise(outputs["fodi"], outputs["olmo"], batch, noiser.diffusion_config.mask_token_id)
    assert torch.equal(generator_states["fodi"], generator_states["olmo"])


def test_the_routed_text_only_row_is_noised_complementarily(models):
    """What the per-dataset test above relies on: the tagged row goes to the complementary
    noiser, whose second copy is the inverse of the first, the other rows do not"""
    batch = noiser_batch(models, routed=True)
    noiser = build_noiser("fodi", "visual", routed=True)
    torch.manual_seed(0)
    noising_mask = batch["loss_masks"] > 0
    noised_ids, _ = noiser(batch, noising_mask)
    masked = noised_ids == noiser.diffusion_config.mask_token_id
    # The copies without the prompt tail that shares their first block, which is not noised
    sections = torch.where(noising_mask, batch["section_types"], -1)
    inverted = [torch.equal(row[row_sections == 100], ~row[row_sections == 101])
                for row, row_sections in zip(masked, sections)]
    assert inverted == [False, False, False, True]


def make_trainer(package, config):
    """A `DiffusionTrainer` without its training loop, as tests/diffusion builds it"""
    utils = module(package, "diffusion.utils")
    trainer = utils.DiffusionTrainer.__new__(utils.DiffusionTrainer)
    trainer.diffusion_config = config
    trainer.cfg = SimpleNamespace(seed=6198)
    trainer.global_step = 7
    trainer.device = torch.device("cpu")
    trainer.cp_enabled = False
    trainer.masking_logger = None
    trainer._batch_metrics = []
    trainer.stored_columns = list(module(package, "data.label_sources").get_label_source("visual_loss").columns)
    trainer.eos_token_id = EOS
    trainer.noiser = module(package, "diffusion.noisers").PerDatasetNoiser(
        config, noise_type_table=["complementary"])
    if package == "olmo":
        # The research code gets the context of a step from its feedback hub
        trainer.feedback_hub = module("olmo", "diffusion.feedback").NoisingFeedbackHub(
            config, device=trainer.device)
    else:
        trainer._noising_generator = None
    return trainer


@pytest.mark.parametrize("noising_seed", [None, 777])
@pytest.mark.parametrize("noise_type", ["mix[visual:0.75,complementary:0.25]", "complementary", "uniform"])
def test_the_trainer_prepares_the_same_batch(models, monkeypatch, noise_type, noising_seed):
    """`DiffusionTrainer.train_batch` up to the hand-over to the training loop: the noised
    inputs, the loss weights and the batch metrics, two steps in a row"""
    prepared, metrics, rng_states = {}, {}, {}
    for package in PACKAGES:
        handed_over = []
        monkeypatch.setattr(module(package, "train.trainer").Trainer, "train_batch",
                            lambda self, batch, compute_metrics: handed_over.append(batch))
        trainer = make_trainer(package, diffusion_config(package, noise_type, noising_seed=noising_seed))
        torch.manual_seed(3)
        for step in (7, 8):
            trainer.global_step = step
            trainer.train_batch(dict(models.training), compute_metrics=False)
        prepared[package], metrics[package] = handed_over, trainer._batch_metrics
        rng_states[package] = torch.get_rng_state()

    assert torch.equal(rng_states["fodi"], rng_states["olmo"])
    for cut, reference in zip(prepared["fodi"], prepared["olmo"]):
        assert cut.keys() == reference.keys() and "attention_mask" not in cut
        for key in reference:
            assert torch.equal(cut[key], reference[key]), key
        assert (reference["loss_masks"] > 0).any()
    assert not torch.equal(prepared["olmo"][0]["input_ids"], prepared["olmo"][1]["input_ids"])
    for cut, reference in zip(metrics["fodi"], metrics["olmo"]):
        assert cut.keys() == reference.keys() == {
            "fraction_noised_tokens", "label_coverage_loss_full", "label_coverage_loss_blur"}
        for key in reference:
            assert torch.equal(cut[key], reference[key]), key


# --------------------------------------------------------------------------- the configs


@pytest.mark.parametrize("noise_type", NOISE_TYPES + ["mix[visual:0.5,complementary:0.5]"])
def test_the_diffusion_config_parses_the_noise_specs_of_the_paper(noise_type):
    reference, cut = (dataclasses.asdict(diffusion_config(package, noise_type)) for package in PACKAGES)
    assert cut == without_removed(reference, "mm_preprocessor.diffusion_config")
    assert cut["noise_type"] == ("mix" if noise_type.startswith("mix") else noise_type)


@pytest.mark.parametrize("name", ["4b_config.yaml", "8b_config.yaml"])
def test_the_model_configs_of_the_paper_load(name):
    """With every setting of the research code but the ones loading removes for this
    release. The tokenizer of the 4B model is not needed: the configs are loaded, not built"""
    reference, cut = paper_config("olmo", name), paper_config("fodi", name)
    assert type(cut).__name__ == "Molmo2Config" and cut.model_name == "video_olmo"
    settings = dataclasses.asdict(reference)
    del settings["data_formatter"]["_point_formatter"]  # built on load, not a setting
    assert dataclasses.asdict(cut) == without_removed(settings)


def test_bidirectional_attention_within_an_image_is_refused():
    """The settings without code in this release are removed when a config is loaded
    (tests/preprocessing/test_saved_config_fields.py); this value of a kept one is not"""
    config = tiny_config("fodi", weight_tying=False)
    config.bi_directional_attn = "within_image"
    with pytest.raises(NotImplementedError, match="not part of this release"):
        config.build_model(diffusion_config=config.mm_preprocessor.diffusion_config)


@pytest.mark.parametrize("field, value", [
    ("loss_weight_form", "odds"), ("attention_bias_type", "full_sequence"),
])
def test_a_diffusion_setting_outside_the_release_is_refused(field, value):
    with pytest.raises(NotImplementedError, match="not part of this release"):
        diffusion_config("fodi", "complementary", **{field: value})
    for noise_type in ["word", "visual_word", "mix[json:0.5,complementary:0.5]"]:
        with pytest.raises(NotImplementedError, match="not part of this release"):
            module("fodi", "diffusion.noisers").PerDatasetNoiser(diffusion_config("fodi", noise_type))


# --------------------------------------------------------------------------- the launcher


def launcher(package):
    """`launch_scripts/sft.py` of either repository (the module name is the same in both)"""
    if package == "fodi":
        return importlib.import_module("launch_scripts.sft")
    name = "olmo_launch_scripts_sft"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, OLMO_ROOT / "launch_scripts" / "sft.py")
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


def checkpoint_folder(tmp_path, name="8b_config.yaml"):
    (tmp_path / "config.yaml").write_text((OLMO_ROOT / "misc" / name).read_text())
    return str(tmp_path)


@pytest.mark.parametrize("name", ["4b_config.yaml", "8b_config.yaml"])
def test_get_model_gives_the_model_config_of_a_training_run(tmp_path, name):
    folder = checkpoint_folder(tmp_path, name)
    reference, cut = (launcher(package).get_model(folder) for package in PACKAGES)
    assert cut.mm_preprocessor.diffusion_config is None and reference.mm_preprocessor.diffusion_config is None
    for section in ["llm", "vision_backbone"]:
        assert dataclasses.asdict(getattr(cut, section)) == \
            without_removed(dataclasses.asdict(getattr(reference, section)), section)
    assert cut.bi_directional_attn == reference.bi_directional_attn == "image_tokens"
    assert cut.vision_backbone.pooling_attention_mask and cut.llm.residual_dropout == 0.1


SLURM_COMMAND_LINES = {
    # scripts/slurm/fodi.sh <run> v5 <noise type> <amplification>
    "4b": ["models/Molmo2-4B-SFT", "v5", "--wandb.name=run", "--wandb.project=project",
           "--wandb.entity=entity", "--save_folder=results/run", "--max_duration=1000",
           "--noise_type=mix[visual:0.75,complementary:0.25]", "--diffusion.visual_amplification=3",
           "--label_sources=visual_loss", "--device_batch_size=8",
           "--diffusion.attention_bias_type=flex", "--diffusion.visual_independent_copies=true"],
    # scripts/slurm/fodi_8b.sh, the defaults of its noise type and amplification
    "8b": ["models/Molmo2-8B-SFT", "v5", "--wandb.name=run", "--wandb.project=project",
           "--wandb.entity=entity", "--save_folder=results/run", "--max_duration=1000",
           "--noise_type=complementary", "--diffusion.visual_amplification=1",
           "--label_sources=visual_loss_8b", "--device_batch_size=4",
           "--diffusion.attention_bias_type=flex", "--diffusion.visual_independent_copies=true",
           "--stop_at=500"],
}


def run_launcher(package, monkeypatch, tmp_path, argv):
    sft = launcher(package)
    captured = {}
    monkeypatch.setattr(sft, "prepare_torchrun_environment", lambda: None)
    monkeypatch.setattr(sft, "select_checkpoint", lambda path: checkpoint_folder(tmp_path))
    monkeypatch.setattr(sft, "run_trainer",
                        lambda conf, diffusion_cfg=None: captured.update(conf=conf, diffusion_cfg=diffusion_cfg))
    monkeypatch.setattr(sys, "argv", ["sft.py", *argv])
    sft.main()
    return captured["conf"], captured["diffusion_cfg"]


@pytest.mark.parametrize("command", SLURM_COMMAND_LINES)
def test_the_launcher_configures_the_same_run(monkeypatch, tmp_path, command):
    (reference, reference_diffusion), (cut, cut_diffusion) = (
        run_launcher(package, monkeypatch, tmp_path, SLURM_COMMAND_LINES[command]) for package in PACKAGES)
    assert dataclasses.asdict(cut_diffusion) == \
        without_removed(dataclasses.asdict(reference_diffusion), "mm_preprocessor.diffusion_config")
    assert cut.model.mm_preprocessor.diffusion_config is cut_diffusion
    for section in ["llm", "vision_backbone"]:
        assert dataclasses.asdict(getattr(cut.model, section)) == \
            without_removed(dataclasses.asdict(getattr(reference.model, section)), section)

    def mixture(conf):
        return [(group.name, group.rate, [
            (task.dataset_name, task.sampling_rate, task.noise_type) for task in group.datasets])
            for group in conf.data.kwargs_mixture]

    assert mixture(cut) == mixture(reference)
    tags = {name: tag for _, _, tasks in mixture(cut) for name, _, tag in tasks if tag}
    assert tags == ({"tulu4": "complementary"} if command == "4b" else {})

    for path in [
        "seed", "save_folder", "save_interval", "save_num_checkpoints_to_keep", "save_overwrite",
        "initial_model_checkpoint", "allow_resume", "max_duration", "stop_at",
        "global_train_batch_size", "device_train_microbatch_size", "max_grad_norm", "precision",
        "ft_llm", "ft_vit", "ft_connector", "ft_embedding", "softmax_auxiliary_loss",
        "softmax_auxiliary_loss_scale", "response_logits_only", "activation_checkpointing",
        "wandb.name", "wandb.project", "wandb.entity", "compile.mode", "compile.dynamic",
        "fsdp.fsdp2", "data.seed", "data.sequence_length", "data.num_workers", "data.pad",
        "data.shuffle", "data.drop_last", "data.label_sources", "data.packing.buffer_size",
        "data.packing.image_weight", "data.packing.shortcut_max_len_images",
        "optimizer.name", "optimizer.llm_learning_rate", "optimizer.connector_learning_rate",
        "optimizer.vit_learning_rate", "scheduler.name", "scheduler.llm_t_warmup",
        "scheduler.connector_t_warmup", "scheduler.vit_t_warmup", "scheduler.alpha_f",
        "scheduler.warmup_min_lr",
    ]:
        values = []
        for conf in (cut, reference):
            for name in path.split("."):
                conf = getattr(conf, name)
            values.append(conf)
        assert values[0] == values[1], path

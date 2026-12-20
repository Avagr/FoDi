"""The FoDi Transformers model against the training code it is converted from

A tiny random model of the training code (`fodi`) with the settings of the paper's 8B run is
converted, and the same conversations go through both: the processor has to write the prompt
the training code's preprocessing writes, the attention rule has to be the training rule, and
decoding has to give the same tokens.

Needs the Qwen3-8B tokenizer in the local Hugging Face cache; skipped otherwise. CPU only.
"""
import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import PIL.Image
import pytest
import torch

from fodi.diffusion.remaskers import TopKRemasker
from fodi.diffusion.utils import multimodal_dialogue_block_causal
from fodi.hf.modeling_fodi import FoDiForConditionalGeneration
from fodi.models.molmo2.molmo2 import Molmo2Config
from fodi.preprocessing.text_preprocessor import (
    ATTEND_ALL_SUBSEGMENT_ID, SEC_BOS, SEC_MULTIMODAL, SEC_NOISE_RESPONSE, SEC_PROMPT)
from scripts.convert_checkpoint import (
    EVAL_MAX_CROPS, build_processor, convert_config, convert_state_dict, unsupported_settings)

PAPER_CONFIG = Path(__file__).parent / "fixtures" / "model_8b.yaml"


def native_config(weight_tying: bool) -> Molmo2Config:
    """The model config of the paper's 8B run, shrunk, with the image budget of its evals"""
    config = Molmo2Config.load(str(PAPER_CONFIG), key="model", validate_paths=False)
    llm, vit = config.llm, config.vision_backbone.vit
    llm.d_model, llm.n_heads, llm.n_kv_heads, llm.head_dim = 64, 4, 2, 16
    llm.mlp_hidden_size, llm.n_layers = 128, 2
    llm.weight_tying = weight_tying
    vit.image_emb_dim, vit.image_num_heads, vit.image_num_key_value_heads, vit.image_head_dim = 32, 4, 4, 8
    vit.image_mlp_dim, vit.image_num_layers = 64, 10
    config.mm_preprocessor.image.max_crops = EVAL_MAX_CROPS
    config.mm_preprocessor.image.max_images = 20
    return config


@pytest.fixture(scope="module", params=[False, True], ids=["untied", "tied"])
def models(request):
    config = native_config(weight_tying=request.param)
    try:
        tokenizer = config.build_tokenizer()
    except OSError as e:
        pytest.skip(f"The tokenizer of the paper config is not in the local cache: {e}")

    torch.manual_seed(0)
    native = config.build_model(diffusion_config=config.mm_preprocessor.diffusion_config)
    # Wide random weights: the best token of a position leads by far more than rounding
    for parameter in native.parameters():
        if parameter.ndim >= 2:
            torch.nn.init.normal_(parameter, std=0.1)
    # A head that often prefers EOS, so that some answers end
    # (`test_the_batches_cover_the_stop_rule` checks that the factors still do that)
    if request.param:
        native.transformer.wte.embedding.data[tokenizer.eos_token_id] *= 3
    else:
        native.transformer.ff_out.weight.data[tokenizer.eos_token_id] *= 10
    native.eval()

    hf = FoDiForConditionalGeneration(convert_config(config, tokenizer))
    hf.load_state_dict(convert_state_dict(native.state_dict(), config.llm.weight_tying))
    hf.eval()

    preprocessor = config.build_preprocessor(for_inference=True, is_training=False)
    return SimpleNamespace(
        config=config, tokenizer=tokenizer, native=native, hf=hf,
        processor=build_processor(config, tokenizer),
        preprocessor=preprocessor,
        collator=config.build_collator(preprocessor.get_output_shapes(), None),
    )


def image(seed: int, height: int, width: int) -> np.ndarray:
    return np.random.RandomState(seed).randint(0, 256, (height, width, 3), dtype=np.uint8)


def words(n: int) -> str:
    return " ".join(["apple", "river", "seven", "green"][i % 4] for i in range(n))


CASES = {
    "one image": dict(images=[image(0, 300, 500)], turns=["What is shown here?"]),
    "many crops": dict(images=[image(1, 1100, 1700)], turns=["Describe the image."]),
    "a style prefix": dict(images=[image(2, 240, 240)], turns=["What does the sign say?"], style="text_vqa"),
    "two images": dict(images=[image(3, 400, 300), image(4, 200, 640)], turns=["What changed between the images?"]),
    "three images": dict(images=[image(5, 100, 100), image(6, 500, 380), image(7, 380, 900)], turns=["Which one is last?"]),
    "text only": dict(images=[], turns=["Name a prime number."]),
    "history": dict(images=[image(8, 300, 300)], turns=["What is it?", "A red kite.", "And what colour is the sky?"]),
    "long history": dict(images=[], turns=[
        "Count to three.", "One, two, three.", "Now backwards.", "\nThree, two, one.", "Thanks!"]),
}
# Text lengths of every remainder modulo the block size, among them a prompt whose text ends
# on a block and prompts whose last block holds the EOS of the user turn
for n in range(1, 9):
    CASES[f"{n} words"] = dict(images=[], turns=[words(n)])
    CASES[f"{n} words, image"] = dict(images=[image(20 + n, 200, 300)], turns=[words(n)])

BATCHES = {
    "mixed": [name for name in CASES if "words" not in name],
    "text": [f"{n} words" for n in range(1, 9)],
    "short text": [f"{n} words" for n in range(2, 6)],
    "images": [f"{n} words, image" for n in range(1, 9)],
}
MAX_NEW_TOKENS = 40


def native_example(models, images, turns, style="user_qa"):
    """The model inputs of one conversation as the eval pipeline of the training code builds them"""
    example = {}
    if len(images) == 1:
        example["image"] = images[0]
    elif images:
        example["image"] = list(images)
    if len(turns) == 1:
        example.update(style=style, question=turns[0])
    else:
        example["message_list"] = [dict(messages=list(turns), style=style)]
    return models.preprocessor(example, np.random.RandomState(0))


def hf_text(models, images, turns, style="user_qa"):
    first = [dict(type="image")] * len(images) + [dict(type="text", text=turns[0], style=style)]
    messages = [dict(role="user", content=first)]
    for i, turn in enumerate(turns[1:], start=1):
        messages.append(dict(role="assistant" if i % 2 else "user", content=turn))
    return models.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def hf_inputs(models, cases):
    return models.processor(
        text=[hf_text(models, **case) for case in cases],
        images=[im for case in cases for im in case["images"]] or None,
    )


def response_tokens(output):
    return [np.asarray(tokens).tolist() for tokens in output]


def native_decode(models, cases, max_new_tokens, tokens_per_step, model=None):
    batch = models.collator([native_example(models, **case) for case in cases])
    sampler = TopKRemasker(
        tokens_per_step, models.tokenizer.eos_token_id,
        models.config.mm_preprocessor.diffusion_config.mask_token_id)
    output = (model or models.native).generate(batch, max_steps=max_new_tokens, sampler=sampler)
    return response_tokens(output.token_ids)


@pytest.mark.parametrize("name", CASES)
def test_the_processor_writes_the_prompt_of_the_training_code(models, name):
    case = CASES[name]
    native = native_example(models, **case)
    inputs = hf_inputs(models, [case])
    assert inputs["attention_mask"].all()
    assert inputs["input_ids"][0].tolist() == native["input_tokens"].tolist()

    # One prompt: no padding in front of it, the MASK slots of its last block after it
    layout = models.hf.prompt_layout(inputs["input_ids"], inputs["attention_mask"])
    prompt = slice(0, len(native["input_tokens"]))
    assert layout.position_ids[0, prompt].tolist() == native["position_ids"].tolist()
    assert layout.is_bos[0, prompt].tolist() == (native["section_types"] == SEC_BOS).tolist()
    assert layout.is_image[0, prompt].tolist() == (native["section_types"] == SEC_MULTIMODAL).tolist()
    assert layout.is_text[0, prompt].tolist() == (native["section_types"] == SEC_PROMPT).tolist()

    if case["images"]:
        assert inputs["pixel_values"].dtype == torch.uint8
        assert np.array_equal(inputs["pixel_values"][0].numpy(), native["images"])
        assert np.array_equal(inputs["image_token_pooling"][0].numpy(), native["token_pooling"])
    else:
        assert "pixel_values" not in inputs and "images" not in native


def test_a_batch_is_padded_on_the_left_with_the_images_of_every_prompt(models):
    cases = [CASES["text only"], CASES["two images"], CASES["one image"]]
    inputs = hf_inputs(models, cases)
    for i, case in enumerate(cases):
        native = native_example(models, **case)
        mask = inputs["attention_mask"][i].bool()
        assert mask.tolist() == sorted(mask.tolist())  # the padding comes first
        assert inputs["input_ids"][i][mask].tolist() == native["input_tokens"].tolist()
        assert (inputs["input_ids"][i][~mask] == models.tokenizer.tokenizer.pad_token_id).all()
        if not case["images"]:
            assert not inputs["pixel_values"][i].any() and (inputs["image_token_pooling"][i] == -1).all()
            continue
        num_crops, num_tokens = native["images"].shape[0], native["token_pooling"].shape[0]
        assert np.array_equal(inputs["pixel_values"][i, :num_crops].numpy(), native["images"])
        assert np.array_equal(inputs["image_token_pooling"][i, :num_tokens].numpy(), native["token_pooling"])
        assert (inputs["image_token_pooling"][i, num_tokens:] == -1).all()


def test_the_attention_rule_is_the_rule_of_the_training_code(models):
    """`multimodal_dialogue_block_causal` on the layout `DiffusionMolmo2.generate` decodes from:
    the last block of text is a noised block without a clean version"""
    inputs = hf_inputs(models, list(CASES.values()))
    layout = models.hf.prompt_layout(inputs["input_ids"], inputs["attention_mask"])
    block_size = models.hf.config.block_size

    section_types = torch.full_like(layout.position_ids, -1)
    section_types[layout.is_bos] = SEC_BOS
    section_types[layout.is_image] = SEC_MULTIMODAL
    section_types[layout.is_text] = SEC_PROMPT
    text_from_end = layout.is_text.flip(1).cumsum(1).flip(1)
    section_types[layout.is_text & (text_from_end <= block_size)] = SEC_NOISE_RESPONSE
    subsegment_ids = torch.full_like(layout.position_ids, -1)
    subsegment_ids[layout.is_image | layout.is_text] = 0
    subsegment_ids[layout.is_bos] = ATTEND_ALL_SUBSEGMENT_ID
    with torch.compiler.set_stance("force_eager"):
        expected = multimodal_dialogue_block_causal(section_types, subsegment_ids, layout.position_ids, block_size)

    # The rows of the padding are never read
    is_token = layout.is_bos | layout.is_image | layout.is_text
    assert torch.equal(models.hf.prompt_attention_mask(layout)[is_token], expected[is_token])


@pytest.mark.parametrize("batch", ["mixed", "images"])
def test_a_forward_pass_gives_the_logits_of_the_training_code(models, batch):
    """Both models on the same tensors: the prompts with their images under the attention
    rule, the logits of the first block to decode"""
    inputs = hf_inputs(models, [CASES[name] for name in BATCHES[batch]])
    layout = models.hf.prompt_layout(inputs["input_ids"], inputs["attention_mask"])
    bias = torch.zeros(layout.input_ids.shape + layout.input_ids.shape[1:])[:, None]
    bias.masked_fill_(~models.hf.prompt_attention_mask(layout)[:, None], torch.finfo(torch.float32).min)
    block_size = models.hf.config.block_size
    with torch.inference_mode():
        logits = models.hf(
            layout.input_ids, bias, layout.position_ids, inputs["pixel_values"],
            inputs["image_token_pooling"], num_last_logits=block_size).logits
        expected = models.native(
            input_ids=layout.input_ids, attention_bias=bias, position_ids=layout.position_ids,
            images=inputs["pixel_values"], token_pooling=inputs["image_token_pooling"],
            num_last_logits=block_size).logits
    # The same operations in the same order: not close, equal
    assert torch.equal(logits, expected)


@pytest.mark.parametrize("tokens_per_step", [1, 2, 3, 8])
@pytest.mark.parametrize("batch", BATCHES)
def test_decoding_gives_the_tokens_of_the_training_code(models, batch, tokens_per_step):
    cases = [CASES[name] for name in BATCHES[batch]]
    expected = native_decode(models, cases, MAX_NEW_TOKENS, tokens_per_step)
    decoded = models.hf.decode_response(
        **hf_inputs(models, cases), max_new_tokens=MAX_NEW_TOKENS, tokens_per_step=tokens_per_step)
    assert response_tokens(decoded) == expected


def test_the_batches_cover_the_stop_rule(models):
    """What the test above relies on: some batch stops before the budget because all its
    answers ended, some answer ends while the rest of its batch is still decoded, and some
    answer does not end within the budget"""
    eos = models.tokenizer.eos_token_id
    block_size = models.hf.config.block_size
    budget = MAX_NEW_TOKENS // block_size + 1
    stops_early = waits = never_ends = False
    for names in BATCHES.values():
        cases = [CASES[name] for name in names]
        inputs = hf_inputs(models, cases)
        responses = models.hf.decode_response(**inputs, max_new_tokens=MAX_NEW_TOKENS)
        offsets = models.hf.prompt_layout(inputs["input_ids"], inputs["attention_mask"]).first_block_offsets
        num_blocks = (len(responses[0]) + int(offsets[0])) // block_size
        stops_early |= num_blocks < budget
        for response, offset in zip(responses, offsets.tolist()):
            response = response.tolist()
            never_ends |= eos not in response
            waits |= eos in response and (response.index(eos) + offset) // block_size < num_blocks - 1
    assert stops_early and waits and never_ends


def test_decoding_gives_the_tokens_of_the_training_code_in_bfloat16(models):
    """The evaluation setting of the paper: bfloat16 weights under autocast"""
    native = copy.deepcopy(models.native).to(torch.bfloat16)
    hf = copy.deepcopy(models.hf).to(torch.bfloat16)
    cases = [CASES["one image"], CASES["two images"], CASES["text only"], CASES["history"], CASES["5 words, image"]]
    with torch.autocast("cpu", dtype=torch.bfloat16):
        expected = native_decode(models, cases, max_new_tokens=24, tokens_per_step=1, model=native)
    decoded = hf.decode_response(**hf_inputs(models, cases), max_new_tokens=24)
    assert response_tokens(decoded) == expected


def test_generate_returns_the_prompts_and_the_answers_up_to_their_eos(models):
    cases = [CASES["one image"], CASES["text only"], CASES["history"]]
    inputs = hf_inputs(models, cases)
    responses = models.hf.decode_response(**inputs, max_new_tokens=40)
    generated = models.hf.generate(**inputs, max_new_tokens=40)
    prompt_len = inputs["input_ids"].shape[1]
    assert torch.equal(generated[:, :prompt_len], inputs["input_ids"])
    eos, pad = models.hf.config.eos_token_id, models.hf.config.pad_token_id
    for response, row in zip(responses, generated[:, prompt_len:]):
        response = response.tolist()
        answer = response[:response.index(eos) + 1] if eos in response else response
        assert row[:len(answer)].tolist() == answer
        assert (row[len(answer):] == pad).all()


def test_a_saved_model_loads_through_the_auto_classes(models, tmp_path, monkeypatch):
    from transformers import AutoModelForImageTextToText, AutoProcessor, dynamic_module_utils
    monkeypatch.setattr(dynamic_module_utils, "HF_MODULES_CACHE", str(tmp_path / "modules"))
    folder = tmp_path / "model"
    models.hf.save_pretrained(folder)
    models.processor.save_pretrained(folder)
    for name in ["configuration_fodi.py", "modeling_fodi.py", "processing_fodi.py", "image_processing_fodi.py"]:
        assert (folder / name).exists(), name

    model = AutoModelForImageTextToText.from_pretrained(folder, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(folder, trust_remote_code=True)
    case = CASES["two images"]
    messages = [dict(role="user", content=[
        *[dict(type="image", image=PIL.Image.fromarray(im)) for im in case["images"]],
        dict(type="text", text=case["turns"][0]),
    ])]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")
    expected = hf_inputs(models, [case])
    assert inputs.keys() == expected.keys()
    for key in expected:
        assert torch.equal(inputs[key], expected[key]), key
    assert torch.equal(
        model.generate(**inputs, max_new_tokens=16), models.hf.generate(**expected, max_new_tokens=16))


def test_the_check_script_compares_raw_examples_of_the_training_code(models):
    """`scripts/check_conversion.py` without its data and checkpoint loading: raw dataset
    examples through both pipelines, in the bfloat16 setting it runs in"""
    from scripts.check_conversion import compare_batch, prepare
    items = [
        dict(style="user_qa", question="What is shown here?", image=image(40, 300, 500)),
        dict(style="text_vqa", question="What does it say?", image=PIL.Image.fromarray(image(41, 260, 200))),
        dict(style="user_qa", question="What changed?", image=[image(42, 400, 300), image(43, 200, 640)]),
        # A list of one image takes the crop limit of several images
        dict(style="user_qa", question="Describe it.", image=[image(44, 1100, 1700)]),
        dict(style="user_qa", question="Name a prime number."),
        dict(image=image(45, 300, 300), message_list=[
            dict(style="user_qa", messages=["What is it?", "A red kite.", "And the sky?"])]),
    ]
    multi_image_crops = models.config.mm_preprocessor.image.max_multi_image_crops
    prepared = [prepare(models.preprocessor, item, np.random.RandomState(i), multi_image_crops)
                for i, item in enumerate(items)]
    assert len(prepared[3][0]["images"]) == multi_image_crops + 1

    results = compare_batch(
        copy.deepcopy(models.native).to(torch.bfloat16), copy.deepcopy(models.hf).to(torch.bfloat16),
        models.processor, models.collator, prepared, max_new_tokens=24, tokens_per_step=1,
        device=torch.device("cpu"))
    assert [r["same_prompt"] for r in results] == [True] * len(items)
    assert [r["same_answer"] for r in results] == [True] * len(items)

    # A different model does not pass
    other = copy.deepcopy(models.hf).to(torch.bfloat16)
    torch.nn.init.normal_(other.transformer.blocks[0].att_proj.weight, std=0.1)
    results = compare_batch(
        copy.deepcopy(models.native).to(torch.bfloat16), other, models.processor, models.collator,
        prepared, max_new_tokens=24, tokens_per_step=1, device=torch.device("cpu"))
    assert not all(r["same_answer"] for r in results)


def test_a_checkpoint_with_a_setting_the_model_does_not_implement_is_refused():
    """Of the settings the training code has; a config with one it lacks (token shifting,
    another block type) does not load in the first place"""
    config = native_config(weight_tying=False)
    tokenizer = config.build_tokenizer()
    assert unsupported_settings(config, tokenizer) == []
    config.llm.qkv_bias = True
    with pytest.raises(ValueError, match="qkv_bias"):
        convert_config(config, tokenizer)

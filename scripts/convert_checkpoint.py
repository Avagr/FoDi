"""Convert a block-diffusion checkpoint of the training code into a FoDi model folder

The checkpoint is read with the training code (`fodi`, which also loads the checkpoints of the
molmo2 research code it was cut from). Run from the root of this repository:

    python -m scripts.convert_checkpoint results/v5_truevis/step1000 exports/fodi-4b

The folder holds the weights, the config, the processor with its tokenizer and the model
code, and loads with `AutoModelForImageTextToText.from_pretrained(folder,
trust_remote_code=True)`.
"""
import argparse

import torch

from fodi.hf.configuration_fodi import FoDiConfig
from fodi.hf.image_processing_fodi import FoDiImageProcessor
from fodi.hf.modeling_fodi import FoDiForConditionalGeneration
from fodi.hf.processing_fodi import CHAT_TEMPLATE, FoDiProcessor
from fodi.models.molmo2.molmo2 import Molmo2Config
from fodi.train.checkpointer import load_model_state
from fodi.util import resource_path, select_checkpoint

EVAL_MAX_CROPS = 24
"""High-resolution crops of a single image in the evaluation of the paper (`load_model_config`
of `eval_molmo2.py` raises the training value to it)"""


def unsupported_settings(model_config: Molmo2Config, tokenizer) -> list[str]:
    """Settings of the checkpoint that the FoDi model does not implement, among those the
    training code has (loading the config already refused the others)"""
    llm = model_config.llm
    vision = model_config.vision_backbone
    vit = vision.vit
    image = model_config.mm_preprocessor.image
    formatter = model_config.data_formatter
    diffusion = model_config.mm_preprocessor.diffusion_config
    if diffusion is None:
        return ["mm_preprocessor.diffusion_config is missing: not a block-diffusion checkpoint"]

    expected = [
        ("llm.attention_layer_norm", llm.attention_layer_norm, True),
        ("llm.attention_layer_norm_type", llm.attention_layer_norm_type, "qwen3"),
        ("llm.rope_full_precision", llm.rope_full_precision, True),
        ("llm.include_bias", llm.include_bias, False),
        ("llm.qkv_bias", llm.qkv_bias, False),
        ("llm.clip_qkv", llm.clip_qkv, None),
        ("llm.scale_logits", llm.scale_logits, False),
        ("llm.normalize_input_embeds", llm.normalize_input_embeds, False),
        ("vision_backbone.pooling_attention_mask", vision.pooling_attention_mask, True),
        ("vit.image_mlp_activations", vit.image_mlp_activations, "gelu_pytorch_tanh"),
        ("vit.float32_attention", vit.float32_attention, True),
        ("vit.image_num_key_value_heads", vit.image_num_key_value_heads, vit.image_num_heads),
        ("vit.image_num_pos", vit.image_num_pos,
         (vit.image_default_input_size[0] // vit.image_patch_size) ** 2),
        ("vit.image_default_input_size[1]", vit.image_default_input_size[1], vit.image_default_input_size[0]),
        ("image.use_col_tokens", image.use_col_tokens, True),
        ("image.use_single_crop_col_tokens", image.use_single_crop_col_tokens, False),
        ("image.use_single_crop_start_token", image.use_single_crop_start_token, True),
        ("image.multi_image_pooling_h", image.multi_image_pooling_h, image.pooling_h),
        ("image.multi_image_pooling_w", image.multi_image_pooling_w, image.pooling_w),
        ("data_formatter.message_format", formatter.message_format, "qwen3"),
        ("data_formatter.system_prompt", formatter.system_prompt, "demo_or_style_v2"),
        ("the tokenizer's EOS token", tokenizer.tokenizer.convert_ids_to_tokens(tokenizer.eos_token_id), "<|im_end|>"),
    ]
    problems = [f"{name} is {value!r}, expected {wanted!r}" for name, value, wanted in expected if value != wanted]
    if not llm.additional_vocab_size:
        problems.append("llm.additional_vocab_size is not set")
    return problems


def convert_config(model_config: Molmo2Config, tokenizer) -> FoDiConfig:
    """
    :param tokenizer: the tokenizer of the checkpoint, `model_config.build_tokenizer()`
    """
    problems = unsupported_settings(model_config, tokenizer)
    if problems:
        raise ValueError("The FoDi model cannot run this checkpoint:\n  " + "\n  ".join(problems))
    llm = model_config.llm
    vision = model_config.vision_backbone
    vit = vision.vit
    vit_layers = [layer if layer >= 0 else vit.image_num_layers + layer for layer in vision.vit_layers]
    return FoDiConfig(
        hidden_size=llm.d_model,
        num_hidden_layers=llm.n_layers,
        num_attention_heads=llm.n_heads,
        num_key_value_heads=llm.effective_n_kv_heads,
        head_dim=llm.head_dim if llm.head_dim is not None else llm.d_model // llm.n_heads,
        intermediate_size=(llm.mlp_hidden_size if llm.mlp_hidden_size is not None
                           else llm.mlp_ratio * llm.d_model) // 2,
        vocab_size=llm.embedding_size or llm.vocab_size,
        additional_vocab_size=llm.additional_vocab_size,
        weight_tying=llm.weight_tying,
        rope_theta=llm.rope_theta,
        layer_norm_eps=llm.layer_norm_eps,
        vit_hidden_size=vit.image_emb_dim,
        vit_intermediate_size=vit.image_mlp_dim,
        # The training code builds the layers after the last one in use only on request
        vit_num_hidden_layers=max(vit_layers) + 1 if vision.skip_unused_layers else vit.image_num_layers,
        vit_num_attention_heads=vit.image_num_heads,
        vit_head_dim=vit.image_head_dim,
        vit_layer_norm_eps=vit.image_norm_eps,
        vit_layers=vit_layers,
        image_size=vit.image_default_input_size[0],
        image_patch_size=vit.image_patch_size,
        image_patch_token_id=tokenizer.image_patch_token_id,
        image_end_token_id=tokenizer.image_end_token_id,
        mask_token_id=model_config.mm_preprocessor.diffusion_config.mask_token_id,
        block_size=model_config.mm_preprocessor.diffusion_config.block_size,
        initializer_range=llm.initializer_range,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.tokenizer.pad_token_id,
    )


def convert_state_dict(state_dict: dict[str, torch.Tensor], weight_tying: bool) -> dict[str, torch.Tensor]:
    """The FoDi model keeps the parameter names of the training code, but for the output head"""
    state_dict = dict(state_dict)
    if not weight_tying:
        state_dict["lm_head.weight"] = state_dict.pop("transformer.ff_out.weight")
    return state_dict


def build_processor(model_config: Molmo2Config, tokenizer) -> FoDiProcessor:
    vit = model_config.vision_backbone.vit
    image = model_config.mm_preprocessor.image
    image_processor = FoDiImageProcessor(
        image_size=vit.image_default_input_size[0],
        patch_size=vit.image_patch_size,
        max_crops=max(image.max_crops, EVAL_MAX_CROPS),
        max_multi_image_crops=image.max_multi_image_crops,
        overlap_margins=list(image.overlap_margins),
        pooling_size=[image.pooling_h, image.pooling_w],
    )
    hf_tokenizer = tokenizer.tokenizer
    hf_tokenizer.padding_side = "left"
    hf_tokenizer.chat_template = CHAT_TEMPLATE
    return FoDiProcessor(
        image_processor, hf_tokenizer, chat_template=CHAT_TEMPLATE,
        block_size=model_config.mm_preprocessor.diffusion_config.block_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", help="Checkpoint directory of the training code, or a run directory")
    parser.add_argument("output_dir", help="Folder to write the FoDi model to")
    parser.add_argument("--bf16", action="store_true",
                        help="Store the weights as bfloat16, half the size; the default keeps float32")
    args = parser.parse_args()

    checkpoint_dir = select_checkpoint(args.checkpoint)
    model_config = Molmo2Config.load(
        resource_path(checkpoint_dir, "config.yaml"), key="model", validate_paths=False)
    tokenizer = model_config.build_tokenizer()
    config = convert_config(model_config, tokenizer)

    # Both models are built without storage, the converted one takes the tensors of the other
    with torch.device("meta"):
        native_model = model_config.build_model()
        model = FoDiForConditionalGeneration(config)
    native_model.to_empty(device=torch.device("cpu"))
    load_model_state(checkpoint_dir, native_model)
    model.load_state_dict(
        convert_state_dict(native_model.state_dict(), model_config.llm.weight_tying), assign=True)
    model.eval()
    if args.bf16:
        model.to(torch.bfloat16)

    model.save_pretrained(args.output_dir)
    build_processor(model_config, tokenizer).save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()

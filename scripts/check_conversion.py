"""Check a converted FoDi model against the checkpoint it was converted from, on real data

Both models decode the same examples of an eval task of the training code in the setting of
the paper's evaluation: bfloat16 weights under autocast, the image budget of
`eval_molmo2.py`, the token budget of the task. The prompt the FoDi processor writes and the
tokens the FoDi model decodes are compared with those of the training code. Runs on one GPU,
from the root of this repository:

    python -m scripts.check_conversion results/v5_truevis/step1000 exports/fodi-4b \\
        --task caption_qa:all --num_examples 64

Exits with status 1 when a prompt or an answer differs.
"""
import argparse
import copy
import sys

import numpy as np
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor

from fodi.data.get_dataset import get_dataset_by_name
from fodi.data.utils import make_random_state
from fodi.diffusion.remaskers import TopKRemasker
from fodi.eval.eval_utils import get_evaluation
from fodi.preprocessing.image_preprocessor import load_image
from fodi.torch_util import move_to_device
from fodi.train.checkpointer import load_model_state
from fodi.util import select_checkpoint
from launch_scripts.eval_molmo2 import load_model_config

IMAGE_PROMPT = "<|image|>"
EOS = "<|im_end|>"


def prepare(preprocessor, item: dict, rng: np.random.RandomState, multi_image_crops: int):
    """One raw example of a dataset of the training code, for both models

    :return: the model inputs of the training code; the prompt, the images and the crop
        limit of every image for the FoDi processor
    """
    # The formatter draws from the generator of the example (a caption prompt, the order of
    # options), so it sees the same state here and inside the preprocessor
    state = rng.get_state()
    messages, _ = preprocessor.formatter(copy.deepcopy(item), preprocessor.is_training, preprocessor.for_inference, rng)
    rng.set_state(state)
    example = preprocessor(item, rng)

    if "message_list" in item:
        if len(messages) != 1:
            raise ValueError("Expected one conversation per example")
        messages = messages[0]
    # The training code ends every answer of the conversation with EOS
    text = "".join(message + (EOS if i % 2 else "") for i, message in enumerate(messages))

    image = item.get("image")
    if image is None:
        return example, text, [], []
    if isinstance(image, (list, tuple)):
        # A list of images takes the crop limit of several images, also a list of one
        images = [load_image(x) for x in image]
        labels = [f"Image {i + 1}" if len(images) > 1 else "" for i in range(len(images))]
        return example, "".join(label + IMAGE_PROMPT for label in labels) + text, images, [multi_image_crops] * len(images)
    return example, IMAGE_PROMPT + text, [load_image(image)], [None]


@torch.inference_mode()
def compare_batch(native, hf, processor, collator, prepared: list, max_new_tokens: int,
                  tokens_per_step: int, device: torch.device, cuda_graphs: bool = True) -> list[dict]:
    """Decode a batch with both models

    :param prepared: `prepare` of every example
    :return: per example, whether the prompts and the answers (up to EOS) are the same, and
        the two answers
    """
    examples, texts, images, max_crops = zip(*prepared)
    single_image_crops = processor.image_processor.max_crops
    max_crops = [crops or single_image_crops for row in max_crops for crops in row]
    inputs = processor(text=list(texts), images=[im for row in images for im in row] or None,
                       max_crops=max_crops or None).to(device)

    batch = move_to_device(collator(list(examples)), device)
    sampler = TopKRemasker(tokens_per_step, hf.config.eos_token_id, hf.config.mask_token_id)
    with torch.autocast(device.type, dtype=torch.bfloat16):  # as the evaluator of the training code
        expected = native.generate(batch, max_steps=max_new_tokens, sampler=sampler, cuda_graphs=cuda_graphs).token_ids
    decoded = hf.decode_response(**inputs, max_new_tokens=max_new_tokens, tokens_per_step=tokens_per_step)

    def answer(tokens) -> list[int]:
        tokens = np.asarray(tokens.cpu() if isinstance(tokens, torch.Tensor) else tokens).tolist()
        eos = hf.config.eos_token_id
        return tokens[:tokens.index(eos)] if eos in tokens else tokens

    results = []
    for i, example in enumerate(examples):
        prompt = inputs["input_ids"][i][inputs["attention_mask"][i].bool()].tolist()
        results.append(dict(
            same_prompt=prompt == example["input_tokens"].tolist(),
            same_answer=answer(decoded[i]) == answer(expected[i]),
            expected=processor.tokenizer.decode(answer(expected[i])),
            decoded=processor.tokenizer.decode(answer(decoded[i])),
        ))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", help="Checkpoint of the training code")
    parser.add_argument("model_dir", help="The FoDi model `scripts.convert_checkpoint` wrote from it")
    parser.add_argument("--task", default="caption_qa:all", help="Eval task of the training code, task[:split]")
    parser.add_argument("--num_examples", type=int, default=32)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--tokens_per_step", type=int, default=1)
    parser.add_argument("--no_cuda_graphs", action="store_true",
                        help="Decode with the training code without CUDA graphs (its evaluation uses them; "
                             "the FoDi model has none)")
    args = parser.parse_args()

    # The launch scripts of the training code turn the math kernel of attention off
    torch.backends.cuda.enable_math_sdp(False)
    device = torch.device("cuda")

    checkpoint_dir = select_checkpoint(args.checkpoint)
    model_config = load_model_config(checkpoint_dir)
    with torch.device("meta"):
        native = model_config.build_model(diffusion_config=model_config.mm_preprocessor.diffusion_config)
    native.to_empty(device=device)
    load_model_state(checkpoint_dir, native)
    native.eval().to(torch.bfloat16)

    hf = AutoModelForImageTextToText.from_pretrained(
        args.model_dir, trust_remote_code=True, torch_dtype=torch.bfloat16).to(device).eval()
    processor = AutoProcessor.from_pretrained(args.model_dir, trust_remote_code=True)

    evaluation = get_evaluation(name=args.task, seq_len=None, max_examples=-1, num_workers=0)
    dataset = get_dataset_by_name(evaluation.data.dataset, evaluation.data.split)
    preprocessor = model_config.build_preprocessor(for_inference=True, is_training=False)
    collator = model_config.build_collator(preprocessor.get_output_shapes(), None)
    multi_image_crops = model_config.mm_preprocessor.image.max_multi_image_crops

    results = []
    num_examples = min(args.num_examples, len(dataset))
    for start in range(0, num_examples, args.batch_size):
        prepared = []
        for index in range(start, min(start + args.batch_size, num_examples)):
            rng = make_random_state(index, 0)
            prepared.append(prepare(preprocessor, dataset.get(index, rng), rng, multi_image_crops))
        results += compare_batch(
            native, hf, processor, collator, prepared, evaluation.max_new_tokens,
            args.tokens_per_step, device, cuda_graphs=not args.no_cuda_graphs)
        print(f"{len(results)}/{num_examples} examples", flush=True)

    for index, result in enumerate(results):
        if not (result["same_prompt"] and result["same_answer"]):
            print(f"\nExample {index}: " + ("" if result["same_prompt"] else "the prompts differ. ")
                  + ("" if result["same_answer"] else "the answers differ."))
            print(f"  training code: {result['expected']!r}")
            print(f"  FoDi model:    {result['decoded']!r}")
    same_prompts = sum(r["same_prompt"] for r in results)
    same_answers = sum(r["same_answer"] for r in results)
    print(f"\n{args.task}: {same_prompts}/{len(results)} prompts and {same_answers}/{len(results)} answers are the same")
    sys.exit(0 if same_prompts == same_answers == len(results) else 1)


if __name__ == "__main__":
    main()

"""Processor of FoDi: a conversation and its images as the model's input

A prompt is BOS, the image tokens (each image as an overview crop and a high-resolution
part, with an "Image N" label in front when there are several), then the conversation in
the Qwen chat format. The layout is the one of training down to the token:

- every part of the conversation is tokenized on its own where training tokenized it on its
  own (an answer is never merged with the header in front of it);
- an earlier answer of the conversation ends with EOS and is padded with EOS to a multiple
  of `block_size` text tokens, since the model decodes, and was trained on, whole blocks.
"""
from typing import Optional, Union

import numpy as np
from transformers.feature_extraction_utils import BatchFeature
from transformers.image_utils import ImageInput, make_flat_list_of_images
from transformers.processing_utils import ProcessorMixin

IMAGE_PROMPT = "<|image|>"
IMAGE_PATCH_TOKEN = "<im_patch>"
IMAGE_COL_TOKEN = "<im_col>"
IMAGE_START_TOKEN = "<im_start>"
OVERVIEW_START_TOKEN = "<low_res_im_start>"
IMAGE_END_TOKEN = "<im_end>"
ASSISTANT_HEADER = "<|im_start|>assistant\n"

# A `style` on a text part selects the answer format of one of the training tasks: it is
# written in front of the question ("vqa2: ...") unless the task is one of the conversational
# or multiple-choice ones, which are asked without a prefix
CHAT_TEMPLATE = (
    "{%- set NO_PREFIX_STYLES = ["
    "'user_qa','long_caption','short_caption','correction_qa','text_sft',"
    "'a_okvqa_mc','ai2_diagram_no_letter','ai2_diagram','science_qa','eval_multiple_choice',"
    "'multi_image_mc','multi_image_mc_exp','mantis_instruct_mc','eval_multi_image_mc'"
    "] -%}"
    "{%- set image_count = namespace(value=0) -%}"
    "{%- for message in messages -%}"
        "{%- if message['content'] is not string -%}"
            "{%- for content in message['content'] -%}"
                "{%- if content['type'] == 'image' or 'image' in content or 'image_url' in content -%}"
                    "{%- set image_count.value = image_count.value + 1 -%}"
                "{%- endif -%}"
            "{%- endfor -%}"
        "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if image_count.value == 1 -%}"
        "{{- '<|image|>' -}}"
    "{%- elif image_count.value > 1 -%}"
        "{%- for i in range(image_count.value) -%}"
            "{{- 'Image ' ~ (i + 1) ~ '<|image|>' -}}"
        "{%- endfor -%}"
    "{%- endif -%}"
    "{%- for message in messages -%}"
        "{%- set role = message['role'] | lower -%}"
        "{%- if (loop.index % 2 == 1 and role != 'user') or (loop.index % 2 == 0 and role != 'assistant') -%}"
            "{{- raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') -}}"
        "{%- endif -%}"
        "{%- if message['content'] is string -%}"
            "{%- set text = message['content'] -%}"
        "{%- else -%}"
            "{%- set parts = namespace(text='') -%}"
            "{%- for content in message['content'] -%}"
                "{%- if content['type'] == 'text' -%}"
                    "{%- set style = 'vqa2' if content['style'] == 'eval_short_answer' else content['style'] -%}"
                    "{%- if style is defined and style not in NO_PREFIX_STYLES -%}"
                        "{%- set part = style ~ ': ' ~ content['text'] -%}"
                    "{%- else -%}"
                        "{%- set part = content['text'] -%}"
                    "{%- endif -%}"
                    "{%- set parts.text = parts.text ~ ('' if not parts.text else ' ') ~ part -%}"
                "{%- endif -%}"
            "{%- endfor -%}"
            "{%- set text = parts.text -%}"
        "{%- endif -%}"
        "{%- if role == 'user' -%}"
            "{%- if not loop.first -%}{{- '<|im_end|>\\n' -}}{%- endif -%}"
            "{{- '<|im_start|>user\\n' ~ text ~ '<|im_end|>\\n' -}}"
        "{%- else -%}"
            "{{- '<|im_start|>assistant\\n' ~ text ~ '<|im_end|>' -}}"
        "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}"
        "{{- '<|im_start|>assistant\\n' -}}"
    "{%- endif -%}"
)


def image_token_string(grid: np.ndarray) -> str:
    """The tokens of one image: the rows of its overview crop, then the rows of its
    high-resolution part, each of them ending with a column token"""
    overview_h, overview_w, h, w = (int(x) for x in grid)
    overview = OVERVIEW_START_TOKEN + IMAGE_PATCH_TOKEN * (overview_w * overview_h) + IMAGE_END_TOKEN
    row = IMAGE_PATCH_TOKEN * w + IMAGE_COL_TOKEN
    return overview + IMAGE_START_TOKEN + row * h + IMAGE_END_TOKEN


class FoDiProcessor(ProcessorMixin):
    """
    :param block_size: block size of the model, to which earlier answers are padded
    """
    attributes = ["image_processor", "tokenizer"]
    image_processor_class = "AutoImageProcessor"
    tokenizer_class = "AutoTokenizer"

    def __init__(self, image_processor=None, tokenizer=None, chat_template: Optional[str] = None,
                 block_size: int = 8, **kwargs):
        super().__init__(image_processor, tokenizer, chat_template=chat_template, **kwargs)
        self.block_size = block_size

    def tokenize(self, text: str) -> list[int]:
        """Token ids of a prompt whose images are already written as image tokens"""
        tokenizer = self.tokenizer
        # Training tokenized an answer apart from the header in front of it
        *with_header, last = text.split(ASSISTANT_HEADER)
        ids = []
        for part in [part + ASSISTANT_HEADER for part in with_header] + [last]:
            ids += tokenizer.encode(part, add_special_tokens=False)

        eos = tokenizer.eos_token_id
        image_end = tokenizer.convert_tokens_to_ids(IMAGE_END_TOKEN)
        num_image_tokens = max((i + 1 for i, token in enumerate(ids) if token == image_end), default=0)
        bos = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else eos
        out = [bos] + ids[:num_image_tokens]
        num_text = 0
        for i in range(num_image_tokens, len(ids)):
            out.append(ids[i])
            num_text += 1
            # An earlier answer ends with its EOS, and the turn after it starts with another
            if ids[i] == eos and i + 1 < len(ids) and ids[i + 1] == eos:
                num_pad = -num_text % self.block_size
                out += [eos] * num_pad
                num_text += num_pad
        return out

    def __call__(
        self,
        text: Union[str, list[str]],
        images: ImageInput = None,
        videos=None,
        audio=None,
        max_crops: Optional[Union[int, list[int]]] = None,
        return_tensors: Optional[str] = "pt",
        **kwargs,
    ) -> BatchFeature:
        """
        :param text: prompts in the chat format, as `apply_chat_template` writes them, with
            one `<|image|>` for every image
        :param images: the images of all prompts, in order (also as one list per prompt)
        :param max_crops: most high-resolution crops of every image, or one number for all.
            Default: the image processor's `max_crops` for a prompt with one image and its
            `max_multi_image_crops` for a prompt with several
        :return: `input_ids` and `attention_mask`, padded on the left, and when there are
            images `pixel_values`, `(B, num_crops, num_patches, pixels_per_patch)` uint8, and
            `image_token_pooling`, `(B, num_image_tokens, cell)`
        """
        if videos is not None or audio is not None:
            raise ValueError("FoDi takes text and images")
        if kwargs:
            raise TypeError(f"Unexpected arguments: {sorted(kwargs)}")
        texts = [text] if isinstance(text, str) else list(text)
        images = [] if images is None else make_flat_list_of_images(images)
        images_per_prompt = [prompt.count(IMAGE_PROMPT) for prompt in texts]
        if sum(images_per_prompt) != len(images):
            raise ValueError(
                f"The prompts have {sum(images_per_prompt)} {IMAGE_PROMPT} placeholders for {len(images)} images")

        image_inputs = None
        if images:
            if max_crops is None:
                max_crops = [
                    self.image_processor.max_crops if n == 1 else self.image_processor.max_multi_image_crops
                    for n in images_per_prompt for _ in range(n)
                ]
            image_inputs = self.image_processor(images, max_crops=max_crops)

        rows, crops, pooling = [], [], []
        on_image = 0
        for prompt, num_images in zip(texts, images_per_prompt):
            prompt_crops, prompt_pooling = [], []
            num_patches = 0
            for _ in range(num_images):
                prompt = prompt.replace(IMAGE_PROMPT, image_token_string(image_inputs["image_grids"][on_image]), 1)
                image_crops = image_inputs["pixel_values"][on_image]
                image_pooling = image_inputs["image_token_pooling"][on_image]
                # Patch indices count over the crops of the whole prompt
                prompt_pooling.append(np.where(image_pooling >= 0, image_pooling + num_patches, -1))
                prompt_crops.append(image_crops)
                num_patches += image_crops.shape[0] * image_crops.shape[1]
                on_image += 1
            rows.append(self.tokenize(prompt))
            crops.append(prompt_crops)
            pooling.append(prompt_pooling)

        max_len = max(len(row) for row in rows)
        input_ids = np.full((len(rows), max_len), self.tokenizer.pad_token_id, dtype=np.int64)
        attention_mask = np.zeros((len(rows), max_len), dtype=np.int64)
        for i, row in enumerate(rows):
            input_ids[i, max_len - len(row):] = row
            attention_mask[i, max_len - len(row):] = 1
        data = {"input_ids": input_ids, "attention_mask": attention_mask}

        if images:
            prompt_crops = [np.concatenate(c) if c else None for c in crops]
            prompt_pooling = [np.concatenate(p) if p else None for p in pooling]
            example = image_inputs["pixel_values"][0]
            pixel_values = np.zeros(
                (len(rows), max(len(c) for c in prompt_crops if c is not None)) + example.shape[1:], dtype=example.dtype)
            cell = image_inputs["image_token_pooling"][0].shape[1]
            token_pooling = np.full(
                (len(rows), max(len(p) for p in prompt_pooling if p is not None), cell), -1, dtype=np.int64)
            for i, (c, p) in enumerate(zip(prompt_crops, prompt_pooling)):
                if c is not None:
                    pixel_values[i, :len(c)] = c
                    token_pooling[i, :len(p)] = p
            data["pixel_values"] = pixel_values
            data["image_token_pooling"] = token_pooling
        return BatchFeature(data, tensor_type=return_tensors)


FoDiProcessor.register_for_auto_class()

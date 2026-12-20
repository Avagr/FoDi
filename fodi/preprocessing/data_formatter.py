"""Class for doing prompting/other data formatting for tasks

For example, converting points to text, or applying prompt templates
"""
import dataclasses
import re
from collections import Counter
import string
from typing import Optional, Dict, Tuple

from fodi import tokenizer
from fodi.config import ANY_VALUE, BaseConfig, D, drop_removed_settings
from fodi.preprocessing.multiple_choice_templates import template_mc_question

REMOVED_FORMATTER_SETTINGS = {
    "default_inference_len": ANY_VALUE,
    "p_choice_content_in_mc": ANY_VALUE,
    "template_video_mc_questions": ANY_VALUE,
    "pointing_format": ANY_VALUE,
    "points_decimal_places": ANY_VALUE,
    "use_seperate_non_pointing_qa_style": ANY_VALUE,
    "timestamp_mode": ANY_VALUE,
    "output_timestamp_mode": ANY_VALUE,
    "seconds_decimal_places": ANY_VALUE,
    "p_multi_point_all_image": ANY_VALUE,
    "use_seperate_count_without_pointing_style": ANY_VALUE,
    "sample_random_initial_point": ANY_VALUE,
}
"""`DataFormatter` settings of the research code that saved configs still hold
(`drop_removed_settings`): pointing, video and the prompts of other `system_prompt` and
`prompt_templates` values, none of which the formatting of this release reads"""

GENERAL_PROMPTS_V1 = {
    "long_caption": [
        'Describe this image.',
        'Describe this image',
        'describe the image',
        'Write a long description of this image.',
        'caption the picture',
        'Caption',
        'caption',
        'Construct a long caption for this image',
        'Generate a caption',
        'Create a detailed caption',
        'Write a long caption',
        'Describe this image in detail',
        'Describe this',
        'describe this',
        'Caption this',
        'What can be seen in this image?',
        'What do you see in the image?',
        'Look at this photo carefully and then tell me about it in detail',
        'Write a long description of this image',
        'Tell me about this picture.',
        'Write a paragraph about this image.',
        'Look at this image carefully and then describe it in detail',
        'Generate a long caption about this image.'
    ],
    "chain_of_thought": [
        "{question} Provide reasoning steps and then give the short answer.",
    ],
}


def apply_keywords(prompt, example, keywords):
    for keyword in keywords:
        res = prompt.split("{"+keyword+"}", maxsplit=2)
        prompt = res[0] + example[keyword] + res[1]
    return prompt


def apply_keyword_prompt(prompts, example, rng, keywords=None, dbg=False):
    if isinstance(prompts, list):
        assert keywords is None
        all_keywords = [sorted(re.findall("{([^{}]+)}", x)) for x in prompts]
        keywords = all_keywords[0]
        assert len(keywords) == len(set(keywords)), f"Repeated keywords in {keywords}"
        assert all(keywords == x for x in all_keywords), f"Inconsistent keywords in prompts {all_keywords}"
        assert not any("{" not in word[1:-1] and "}" in word[1:-1] for word in keywords)

        for k in keywords:
            assert k in example, f"Example missing expected field {k}, example={example}"

    if dbg:
        prompt = prompts[0]
    else:
        prompt = prompts[rng.randint(0, len(prompts))]
    return apply_keywords(prompt, example, keywords)


DEMO_STYLES = [
    "user_qa",
    "long_caption",
    "text_sft",
]

IMAGE_MC_STYLES = [
    "a_okvqa_mc",
    "ai2_diagram_no_letter",
    "ai2_diagram",
    "eval_multiple_choice",
    'a_okvqa_mc',
    "mantis_instruct_mc",
]


@dataclasses.dataclass
class DataFormatter(BaseConfig):
    """
    Applies prompt templates and adds system prompts to construct text inputs/output
    """
    prompt_templates: str = "none"  # How to template prompts for examples
    message_format: str = "none"  # How to format messages
    system_prompt: Optional[str] = None  # How to generate system prompts
    always_start_with_space: bool = False  # Always include a leading space for the first bit of text
    select_answer: str = "best"  # How to select answer for questions with many answers
    debug: bool = False  # deterministic mode for debugging
    image_last: bool = False
    format_message_list: Optional[str] = None
    p_one_message: float = 0
    eval_system_prompt_mapping: Optional[Dict[str, str]] = None # Custom mapping from eval system prompt styles to train styles

    @classmethod
    def update_legacy_settings(cls, config: D) -> D:
        return drop_removed_settings(config, REMOVED_FORMATTER_SETTINGS, "data_formatter")

    def __post_init__(self):
        if self.prompt_templates == "uber_model_v2":
            assert self.system_prompt != "demo_or_style"

    def template_options(self, example, is_training, rng):
        """Template a multiple choice questions"""
        labelled_options = "options" in example
        allow_unlabelled = True
        if labelled_options and "answer_idx" in example:
            idx = example["answer_idx"]
            if isinstance(idx, int):
                # If the correct answer is a blank make sure we label the options so there is
                # something sensible to output
                allow_unlabelled = bool(str(example["options"][idx]).strip())

        if not is_training or rng.random() < 0.1:
            # "Standard case that we default to during eval
            # We oversample this case to 100% sure its well covered in the training data
            if labelled_options:
                prefixes = string.ascii_uppercase
                options = example["options"]
                option_text = "\n".join(f"{prefix}. {opt}" for prefix, opt in zip(prefixes, options))
                option_names = prefixes[:len(options)]
                outputs = [
                    f"{name}. {opt}" for name, opt in zip(option_names, options)
                ]
            else:
                options = example["unlabelled_options"]
                option_text = "\n".join(options)
                outputs = options
                option_names = options
            question = example["question"] + "\nOnly return the correct answer option.\n" + option_text
        else:
            question = example["question"]

            if labelled_options:
                options = example["options"]
            else:
                options = example["unlabelled_options"]
            question, option_names, outputs = template_mc_question(
                question, options, rng,
                p_label_options=0.8 if allow_unlabelled else 1.0

            )

        if "answer_idx" in example:
            ans_idx = example["answer_idx"]
            if not (0 <= ans_idx < len(option_names)):
                raise ValueError(f"Invalid answer idx in example: {example}")
            output = outputs[ans_idx]
        else:
            output = None
        return question, output, dict(option_names=option_names)

    def select_vqa_answer(self, answers, rng):
        if answers is None or isinstance(answers, str):
            return answers
        if self.select_answer == "first":
            return min(answers)
        if self.select_answer == "best":
            counts = Counter(answers)
            max_count = max(counts.values())
            candidates = [k for k, v in counts.items() if v == max_count]
            return candidates[rng.randint(0, len(candidates))]
        else:
            raise NotImplementedError(self.select_answer)

    def format_messages(self, messages):
        """Applies system formatting to ith message from a sequence of messages"""
        out = []
        for ix, message in enumerate(messages):
            is_user = ix % 2 == 0
            if self.message_format == "qwen3":
                if is_user:
                    if ix != 0:
                        prefix = "<|im_end|>\n"
                    else:
                        prefix = ""
                    message = f"{prefix}<|im_start|>user\n{message}<|im_end|>\n<|im_start|>assistant\n"
            else:
                raise NotImplementedError(
                    f"message_format={self.message_format!r} is not part of this release")
            out.append(message)
        return out

    def get_system_prompt(self, style, for_inference, messages, is_training, rng):
        # For eval only dataset
        if self.eval_system_prompt_mapping is not None and style in self.eval_system_prompt_mapping:
            # Prioritize eval system prompt mapping if provided
            style = self.eval_system_prompt_mapping[style]
        else:
            if style == "eval_short_answer":
                style = "vqa2"
            elif style == "eval_multiple_choice":
                style = "a_okvqa_mc"

        if self.system_prompt == "demo_or_style_v2":
            # not percent chance to style use the style tag, all MC questions do not get a
            # style tag
            if style in DEMO_STYLES or style in IMAGE_MC_STYLES:
                prefix = ""
            else:
                prefix = style + ":"
        else:
            raise NotImplementedError(f"system_prompt={self.system_prompt!r} is not part of this release")

        return prefix

    def get_user_prompt(self, example, is_training=True, for_inference=False, rng=None):
        """Build a list of strings of what a user might type in to the model for the given example,
        and its responses, by applying a prompt template to the fields in `example`

        Uses the `style` field to understand what the task/output style is
        """
        style = example.get("style")
        output = None
        metadata = None
        if "prompt" in example:
            # Examples have a complete user prompt pre-specified, usually for eval sets
            prompt = example["prompt"]

        elif self.prompt_templates == "uber_model_v2":
            # We template long captions since they are "demo" tasks, and use
            # plain text for everything else
            if style in [
                "long_caption",
            ] and "question" not in example:
                prompt = apply_keyword_prompt(GENERAL_PROMPTS_V1[style], example, rng, dbg=self.debug)
            elif "_exp" in style:
                prompt = apply_keyword_prompt(GENERAL_PROMPTS_V1["chain_of_thought"], example, rng, dbg=self.debug)
            elif "prompt" in example:
                prompt = example["prompt"]
            elif "question" in example and ("options" in example or "unlabelled_options" in example):
                prompt, output, metadata = self.template_options(example, is_training, rng)
            elif "question" in example:
                prompt = example["question"]
            else:
                prompt = ""
        else:
            raise NotImplementedError(f"prompt_templates={self.prompt_templates!r} is not part of this release")

        if output is None and not for_inference:
            if "answers" in example:
                output = self.select_vqa_answer(example["answers"], rng)
            elif "answer" in example:
                output = example["answer"]
                if "explanation" in example:
                    output = example["explanation"] + " Answer: " + output
            elif "text" in example:
                output = example["text"]
            else:
                print(example)
                raise ValueError("No output in example, if this is an inference-only task make sure `for_inference` is True")
        return prompt, output, metadata

    def _format_example(self, message, example, is_training, for_inference, rng):
        metadata = {}
        for k in ["answer_idx", "answers", "answer", "points", "options"]:
            if k in message:
                metadata[k] = message[k]
        if isinstance(message, str):
            messages = [message]
        elif isinstance(message, list):
            messages = message
        elif "messages" in message:
            # Example directly contains the prompts/message to use
            messages = message["messages"]
        elif isinstance(message, dict):
            # An example that requires a custom prompt
            prompt, response, extra_metadata = self.get_user_prompt(
                message, is_training, for_inference=for_inference, rng=rng
            )
            if extra_metadata:
                metadata.update(extra_metadata)
            if not for_inference:
                assert response is not None
                messages = [prompt, response]
            else:
                messages = [prompt]
        else:
            raise ValueError(f"Example type {type(message)} not understood")

        # Add the system prompt
        if self.system_prompt and self.system_prompt != "none":
            style = None
            if isinstance(message, dict):
                style = message.get("style", None)
            prefix = self.get_system_prompt(style, for_inference, messages, is_training, rng=rng)
            if len(prefix) > 0 and len(messages[0]) > 0:
                with_system_prompt = prefix + " " + messages[0]
            elif len(prefix) > 0:
                with_system_prompt = prefix
            else:
                with_system_prompt = messages[0]
            messages = [with_system_prompt] + messages[1:]

        if (
            self.image_last and
            "image" in example and
            tokenizer.IMAGE_PROMPT not in messages[0]
        ):
            messages[0] = messages[0] + tokenizer.IMAGE_PROMPT

        # Add the role annotations such as "User:" and "Assistant:"
        messages = self.format_messages(messages)
        return messages, metadata

    def __call__(self, ex: Dict, is_training, for_inference, rng) -> Tuple[Dict, Dict]:
        """Returns a formatted example and example metadata"""
        if "message_list" in ex:
            if self.p_one_message and rng.random() < self.p_one_message:
                ex["message_list"] = ex["message_list"][:1]
            elif self.format_message_list == "numbered_qa":
                ex["message_list"] = [dict(x) for x in ex["message_list"]]
                for ix, msg_list in enumerate(ex["message_list"], start=1):
                    msg_list["question"] = f"{' ' if ix != 0 else ''}Q{ix}: {msg_list['question']}"
                    msg_list["answer"] = f"A{ix}: " + msg_list["answer"]
            else:
                assert self.format_message_list is None
        
        if "message_list" in ex:
            # Does not support returning metadata, which is fine since we are not doing inference
            return [self._format_example(msg, ex, is_training, for_inference, rng)[0]
                    for msg in ex["message_list"]], None
        elif "messages" in ex:
            return self._format_example(ex["messages"], ex, is_training, for_inference, rng)
        else:
            return self._format_example(ex, ex, is_training, for_inference, rng)

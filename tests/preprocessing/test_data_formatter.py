import numpy as np
import pytest
from transformers import AutoTokenizer

from fodi.preprocessing.data_formatter import DataFormatter


def _test_template(messages, formatter, tokenizer):
    message_json = [
        {"role": "user" if ix % 2 == 0 else "assistant", "content": msg} for ix, msg in enumerate(messages)
    ]

    # our template has no think tokens
    expected = tokenizer.apply_chat_template(message_json, tokenize=False, add_generation_prompt=False)
    expected = expected.replace("<think>\n\n</think>\n\n", "")

    # Have to reformat a bit since Qwen3 leaves some of the formatting text to the model
    # to generate
    actual = "".join(formatter.format_messages(messages))
    if len(messages) % 2 == 1:
        assert actual.endswith("<|im_end|>\n<|im_start|>assistant\n")
        assert actual[:-len("<|im_start|>assistant\n")] == expected
    else:
        assert expected.endswith("<|im_end|>\n")
        expected = expected[:-len("<|im_end|>\n")]
        assert expected == actual


def test_chat_template():
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-8B")
    formatter = DataFormatter(message_format="qwen3", always_start_with_space=False)
    for messages in [
        ["What is this?"],
        ["What is this?", "A cat"],
        [f"Number {i}" for i in range(4)],
        [f"Number {i}" for i in range(5)]
    ]:
        _test_template(messages, formatter, tok)


def test_settings_outside_the_release_are_refused():
    example = dict(style="vqa2", question="What?", answer="This.")
    paper = dict(prompt_templates="uber_model_v2", message_format="qwen3", system_prompt="demo_or_style_v2")
    messages, _ = DataFormatter(**paper)(dict(example), True, False, np.random.RandomState(0))
    assert messages == ["<|im_start|>user\nvqa2: What?<|im_end|>\n<|im_start|>assistant\n", "This."]
    for field, value in [("prompt_templates", "none"), ("message_format", "role"), ("system_prompt", "style")]:
        formatter = DataFormatter(**{**paper, field: value})
        with pytest.raises(NotImplementedError, match=f"{field}='{value}' is not part of this release"):
            formatter(dict(example), True, False, np.random.RandomState(0))

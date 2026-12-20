from types import SimpleNamespace

import pytest

import fodi.eval.api_utils as api_utils
from fodi.eval.api_utils import get_judge_model
from fodi.eval.captionqa_utils import judge_caption_question
from fodi.eval.charxiv_utils import charxiv_score


@pytest.fixture(autouse=True)
def clear_client_cache():
    # get_openai_client is lru_cached, so a client built from a previous test's fake
    # openai module would otherwise survive the new monkeypatch
    api_utils.get_openai_client.cache_clear()
    yield


def make_fake_openai(calls, content, finish_reason="stop", reasoning_content=None):
    """Fake openai module whose client records create() kwargs and returns `content`"""
    def create(**kwargs):
        calls.append(kwargs)
        message = SimpleNamespace(content=content, reasoning_content=reasoning_content)
        choice = SimpleNamespace(message=message, finish_reason=finish_reason)
        return SimpleNamespace(choices=[choice])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return SimpleNamespace(OpenAI=lambda api_key=None: client)


def test_get_judge_model(monkeypatch):
    monkeypatch.delenv("JUDGE_MODEL", raising=False)
    assert get_judge_model("gpt-4o-2024-05-13") == "gpt-4o-2024-05-13"
    monkeypatch.setenv("JUDGE_MODEL", "Qwen/Qwen3-32B")
    assert get_judge_model("gpt-4o-2024-05-13") == "Qwen/Qwen3-32B"


def test_judge_model_overrides_chat_response(monkeypatch):
    calls = []
    monkeypatch.setattr(api_utils, "openai", make_fake_openai(calls, "ok"))

    monkeypatch.delenv("JUDGE_MODEL", raising=False)
    assert api_utils.get_chat_response("prompt", "key", model="gpt-4.1") == "ok"
    assert calls[-1]["model"] == "gpt-4.1"

    monkeypatch.setenv("JUDGE_MODEL", "my-vllm-model")
    api_utils.get_chat_response("prompt", "key", model="gpt-4.1")
    assert calls[-1]["model"] == "my-vllm-model"


def test_judge_model_overrides_charxiv_score(monkeypatch):
    calls = []
    judge_json = '{"extract_answer_T1": "T", "score_T1": 1}'
    monkeypatch.setattr(api_utils, "openai", make_fake_openai(calls, judge_json))
    monkeypatch.setenv("JUDGE_MODEL", "my-vllm-model")

    metadata = dict(example_id="1_0", answer="T", charxiv_qid=1)
    assert charxiv_score(metadata, "The title is T", "key")
    assert calls[-1]["model"] == "my-vllm-model"


def make_failing_openai(calls, error):
    """Fake openai module whose client raises `error` on every create()"""
    def create(**kwargs):
        calls.append(kwargs)
        raise error

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return SimpleNamespace(OpenAI=lambda api_key=None: client)


@pytest.fixture()
def no_waiting(monkeypatch):
    monkeypatch.setenv("LLM_CACHE_DISABLE", "1")
    api_utils.get_llm_cache.cache_clear()
    monkeypatch.setattr(api_utils.time, "sleep", lambda seconds: None)
    yield
    api_utils.get_llm_cache.cache_clear()


def test_chat_response_raises_when_the_judge_never_answers(monkeypatch, no_waiting):
    calls = []
    monkeypatch.setattr(api_utils, "openai", make_failing_openai(calls, ConnectionError("down")))
    with pytest.raises(RuntimeError, match="No response from the judge model 'gpt-4.1'") as raised:
        api_utils.get_chat_response("prompt", "key", model="gpt-4.1", patience=3)
    assert len(calls) == 3
    assert isinstance(raised.value.__cause__, ConnectionError)


def test_chat_response_does_not_retry_what_a_retry_cannot_fix(monkeypatch, no_waiting):
    import httpx
    import openai

    response = httpx.Response(401, request=httpx.Request("POST", "http://judge/v1/chat/completions"))
    calls = []
    monkeypatch.setattr(api_utils, "openai", make_failing_openai(
        calls, openai.AuthenticationError("wrong key", response=response, body=None)))
    with pytest.raises(openai.AuthenticationError):
        api_utils.get_chat_response("prompt", "key", model="gpt-4.1", patience=3)
    assert len(calls) == 1


def test_a_reply_without_content_is_not_retried(monkeypatch, no_waiting):
    calls = []
    monkeypatch.setattr(api_utils, "openai", make_fake_openai(
        calls, None, finish_reason="length", reasoning_content="hmm " * 500))
    with pytest.raises(api_utils.NoJudgeReply,
                       match="finish_reason 'length', 2000 chars of reasoning_content"):
        api_utils.get_chat_response("prompt", "key", model="gpt-4.1", patience=3)
    assert len(calls) == 1

    # CaptionQA's own retry loop gives up at once as well, instead of scoring "" after 5 tries
    client = api_utils.get_openai_client("key")
    with pytest.raises(api_utils.NoJudgeReply):
        judge_caption_question(client, "gpt-4.1", "A cat.", "What animal?", ["cat", "dog"])
    assert len(calls) == 2


def test_a_self_hosted_judge_is_asked_not_to_think(monkeypatch, no_waiting):
    calls = []
    monkeypatch.setattr(api_utils, "openai", make_fake_openai(calls, "ok"))
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    api_utils.get_chat_response("prompt", "key", model="gpt-4.1")
    assert "extra_body" not in calls[-1]

    monkeypatch.setenv("OPENAI_BASE_URL", "http://judge/v1")
    api_utils.get_chat_response("prompt", "key", model="my-vllm-model")
    assert calls[-1]["extra_body"] == {
        "chat_template_kwargs": {"enable_thinking": False, "thinking": False}}
    api_utils.get_chat_response("prompt", "key", model="my-vllm-model", extra_body={"top_k": 1})
    assert calls[-1]["extra_body"] == {"top_k": 1}


def test_a_failed_judge_call_is_not_scored(monkeypatch, no_waiting):
    calls = []
    monkeypatch.setattr(api_utils, "openai", make_failing_openai(calls, ConnectionError("down")))
    metadata = dict(example_id="1_0", answer="T", charxiv_qid=1)
    with pytest.raises(RuntimeError, match="No response from the judge model"):
        charxiv_score(metadata, "The title is T", "key")
    assert len(calls) == 5  # CharXiv's patience: 15 s of backoff, not the 94 min of 100 tries


def test_caption_qa_raises_when_the_judge_never_answers(monkeypatch, no_waiting):
    calls = []
    monkeypatch.setattr(api_utils, "openai", make_failing_openai(calls, ConnectionError("down")))
    client = api_utils.get_openai_client("key")
    with pytest.raises(RuntimeError, match="No response from the judge model 'gpt-4.1'") as raised:
        judge_caption_question(client, "gpt-4.1", "A cat.", "What animal?", ["cat", "dog"])
    assert len(calls) == 5
    assert isinstance(raised.value.__cause__, ConnectionError)

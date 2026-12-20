import hashlib
import json
import logging
import os
import time
from functools import lru_cache


class NoJudgeReply(RuntimeError):
    """The judge answered without content. With a reasoning model that means its thinking spent
    the whole max_tokens (finish_reason 'length'), which repeating the request cannot fix"""


try:
    import openai
    # What no retry can fix: a wrong key, model name or endpoint, or a reply without content
    FATAL_API_ERRORS = (
        openai.AuthenticationError, openai.PermissionDeniedError, openai.NotFoundError,
        NoJudgeReply)
except ImportError:
    # Allow dependency to be optional
    openai = None
    FATAL_API_ERRORS = (NoJudgeReply,)

try:
    import diskcache
except ImportError:
    # Allow dependency to be optional
    diskcache = None

log = logging.getLogger(__name__)


def get_judge_model(default):
    """Model to use for LLM-as-judge evals, the JUDGE_MODEL env variable overrides `default`"""
    return os.environ.get("JUDGE_MODEL", default)


@lru_cache(maxsize=None)
def get_openai_client(api_key):
    """Shared per-key client, the client is thread-safe so judge threads can reuse one connection pool"""
    return openai.OpenAI(api_key=api_key)


@lru_cache(maxsize=None)
def get_llm_cache():
    """Shared on-disk cache of judge responses so re-runs of crashed evals skip repeated API calls

    Returns None when caching is off. Configured through env variables: LLM_CACHE_DISABLE=1
    disables it, LLM_CACHE_DIR overrides the location (default ~/.cache/molmo2/llm_judge) and
    LLM_CACHE_SIZE_GB the size limit (default 5, least-recently-used entries are evicted).
    The cache is thread-safe and process-safe, but SQLite-backed, so point LLM_CACHE_DIR at a
    local disk rather than NFS when many nodes write to it concurrently.
    """
    if os.environ.get("LLM_CACHE_DISABLE", "").lower() in ("1", "true", "yes"):
        return None
    if diskcache is None:
        log.warning("diskcache is not installed, LLM judge responses will not be cached")
        return None
    cache_dir = os.environ.get(
        "LLM_CACHE_DIR", os.path.join(os.path.expanduser("~"), ".cache", "molmo2", "llm_judge")
    )
    size_limit = int(float(os.environ.get("LLM_CACHE_SIZE_GB", "5")) * 1024**3)
    try:
        return diskcache.Cache(cache_dir, size_limit=size_limit)
    except Exception as e:
        log.warning(f"Could not open LLM cache at {cache_dir} ({e}), responses will not be cached")
        return None


# Asks the chat template of a self-hosted judge (vLLM, SGLang) to skip thinking, under the kwarg
# name of each model family; a template without the kwarg ignores it
NO_THINKING_BODY = {"chat_template_kwargs": {"enable_thinking": False, "thinking": False}}


def cached_chat_completion(client, validate=None, **request):
    """client.chat.completions.create(**request) through the on-disk cache, returns choice contents

    Requests to a self-hosted server (`OPENAI_BASE_URL` set) carry `NO_THINKING_BODY` unless the
    caller passes its own `extra_body`; the OpenAI API itself rejects unknown body fields. A
    choice without content raises `NoJudgeReply`, which `get_chat_response` does not retry.
    Only responses where every choice has non-empty content are cached, so API errors and empty
    completions are retried by callers exactly as before. `validate` optionally checks the content
    list before it is cached (returning falsy or raising skips the write), for callers that would
    otherwise retry forever against a cached response they cannot parse.
    """
    if os.environ.get("OPENAI_BASE_URL") and "extra_body" not in request:
        request["extra_body"] = NO_THINKING_BODY
    cache = get_llm_cache()
    key = None
    if cache is not None:
        key = hashlib.sha256(json.dumps(request, sort_keys=True, default=str).encode()).hexdigest()
        try:
            cached = cache.get(key)
        except Exception as e:
            log.warning(f"LLM cache read failed: {e}")
            cached = None
        if cached is not None:
            return cached
    response = client.chat.completions.create(**request)
    contents = [choice.message.content for choice in response.choices]
    for choice in response.choices:
        if choice.message.content is None:
            thought = len(getattr(choice.message, "reasoning_content", None) or "")
            raise NoJudgeReply(
                f"{request.get('model')} answered without content (finish_reason "
                f"{choice.finish_reason!r}, {thought} chars of reasoning_content, "
                f"max_tokens {request.get('max_tokens')})")
    if cache is not None and contents and all(contents):
        cacheable = True
        if validate is not None:
            try:
                cacheable = bool(validate(contents))
            except Exception:
                cacheable = False
        if cacheable:
            try:
                cache.set(key, contents)
            except Exception as e:
                log.warning(f"LLM cache write failed: {e}")
    return contents


def backoff_time(attempt, base_sleep_time=0, max_sleep_time=60):
    """Seconds to wait before retry number `attempt`, doubling from `base_sleep_time` (at least 1s)"""
    return min(max_sleep_time, max(base_sleep_time, 1) * 2 ** min(attempt, 10))


def get_chat_response(
    prompt,
    api_key,
    model="gpt-4-0613",
    temperature=0,
    max_tokens=4096,
    n=1,
    patience=100,
    sleep_time=0,
    system_prompt=None,
    **kwargs
):
    """Run a query through an OpenAI model

    `prompt` is the user message: a string, or a list of content parts for multimodal
    judges (text plus `image_url` parts). Raises if there is no response after `patience`
    attempts, and at once for `FATAL_API_ERRORS` (a wrong key, model or endpoint, a reply
    without content), so that a judge that is down or misconfigured cannot pass for one that
    found the answer wrong.
    """
    model = get_judge_model(model)

    messages = [
        {"role": "user", "content": prompt},
    ]
    if system_prompt is not None:
        messages = [
            {"role": "system", "content": system_prompt}
        ] + messages

    client = get_openai_client(api_key)
    attempt = 0
    last_error = None
    while patience > 0:
        patience -= 1
        try:
            predictions = cached_chat_completion(
                client,
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                n=n,
                **kwargs
            )
            if n == 1:
                prediction = predictions[0].strip()
                if prediction != "":
                    return prediction
            else:
                prediction = [p.strip() for p in predictions]
                if prediction[0] != "":
                    return prediction

        except FATAL_API_ERRORS:
            raise
        except Exception as e:
            last_error = e
            if "Rate limit" not in str(e):
                print(e)

            if "Please reduce the length of the messages" in str(e) and isinstance(prompt, str):
                print("!!Reduce prompt size")
                # reduce input prompt and keep the tail
                new_size = int(len(prompt) * 0.9)
                new_start = len(prompt) - new_size
                prompt = prompt[new_start:]
                messages = [
                    {"role": "user", "content": prompt},
                ]

            if patience > 0:
                time.sleep(backoff_time(attempt, sleep_time))
                attempt += 1
    raise RuntimeError(f"No response from the judge model {model!r}") from last_error

"""Tulu4Filtered.format_messages: every conversation ends on an assistant turn, so the
preprocessor trains it instead of taking it for an inference prompt"""
from fodi.data.text_datasets import Tulu4Filtered


def turns(*roles):
    return [dict(role=role, content=f"{role} {ix}") for ix, role in enumerate(roles)]


def test_a_trailing_user_turn_is_dropped():
    assert Tulu4Filtered.format_messages(turns("user", "assistant", "user")) == [
        "user 0", "assistant 1"]
    assert Tulu4Filtered.format_messages(turns("system", "user", "assistant", "user")) == [
        "System: system 0\nuser 1", "assistant 2"]


def test_complete_conversations_are_kept():
    assert Tulu4Filtered.format_messages(turns("user", "assistant", "user", "assistant")) == [
        "user 0", "assistant 1", "user 2", "assistant 3"]
    assert Tulu4Filtered.format_messages(turns("user")) is None
    assert Tulu4Filtered.format_messages(turns("user", "user", "assistant")) is None

from fodi.data.answer_units import assistant_messages


def test_assistant_messages():
    assert assistant_messages(["q", "a"]) == ["a"]
    assert assistant_messages([["q", "a"], ["q2", "a2", "q3", "a3"]]) == ["a", "a2", "a3"]
    assert assistant_messages([]) == []

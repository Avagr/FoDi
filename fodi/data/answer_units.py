"""The answer units of a formatted example: a label store is keyed by the answer text
(`fodi/data/label_store.py`)"""
from typing import List


def assistant_messages(messages) -> List[str]:
    """The assistant turns of a formatter output (one conversation or a list of them)"""
    if not messages:
        return []
    conversations = messages if isinstance(messages[0], list) else [messages]
    return [msg for conv in conversations for msg in conv[1::2]]

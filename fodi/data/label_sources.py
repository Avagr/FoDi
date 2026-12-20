"""Registry of label sources: the offline pipelines that produce per-token label stores

A source declares the columns its stores contain (so a training run can validate a store
and emit fills for datasets that have none). Its pipeline writes the stores itself through
`LabelStoreWriter`.

Training runs select sources by name (`--label_sources a,b`); every column of every
selected source becomes a `token_label_<column>` batch channel.
"""
import dataclasses
from typing import Dict, List, Optional

from fodi.data.label_store import ColumnSpec


@dataclasses.dataclass
class LabelSource:
    name: str
    columns: List[ColumnSpec]
    description: str = ""

    def __post_init__(self):
        names = [c.name for c in self.columns]
        if not names:
            raise ValueError(f"Label source {self.name!r} declares no columns")
        if len(set(names)) != len(names):
            raise ValueError(f"Label source {self.name!r} has duplicate columns {names}")


LABEL_SOURCES: Dict[str, LabelSource] = {}


def register_label_source(source: LabelSource) -> LabelSource:
    if source.name in LABEL_SOURCES:
        raise ValueError(f"Label source {source.name!r} is already registered")
    LABEL_SOURCES[source.name] = source
    return source


def get_label_source(name: str) -> LabelSource:
    if name not in LABEL_SOURCES:
        raise KeyError(f"Unknown label source {name!r}, known: {sorted(LABEL_SOURCES)}")
    return LABEL_SOURCES[name]


def parse_label_sources(spec: Optional[str]) -> Optional[List[str]]:
    """Comma-separated launch argument to a list of source names (None when empty)"""
    if spec is None:
        return None
    names = [s.strip() for s in spec.split(",") if s.strip()]
    if not names:
        return None
    for name in names:
        get_label_source(name)  # validate early
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate label sources in {spec!r}")
    return names


def _visual_loss_source(name: str, model: str) -> LabelSource:
    """`visual_loss` and its per-model variants share the columns, so a noiser reading
    `token_label_loss_full` works whichever one is attached; the variants let the stores of
    several models live side by side under one root (only one can be attached per run, as
    column names must be unique across the attached sources)"""
    return LabelSource(
        name,
        [ColumnSpec("loss_full", "float32"), ColumnSpec("loss_blur", "float32")],
        description=f"Per-token cross-entropy (nats) of every answer token under {model}, "
                    f"with the real image (loss_full) and with the image blurred down to "
                    f"colour blobs (loss_blur); -1 marks tokens that could not be scored. "
                    f"Built by scripts/build_visual_loss_store.py --source {name}.",
    )


register_label_source(_visual_loss_source("visual_loss", "the base autoregressive Molmo2 model"))
register_label_source(_visual_loss_source("visual_loss_8b", "the base autoregressive Molmo2 8B model"))

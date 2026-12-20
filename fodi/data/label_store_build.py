"""The metadata a label store is written with"""
import subprocess
from typing import Any, Dict, Optional

from fodi.data.label_sources import LabelSource
from fodi.data.label_store import preprocessor_provenance


def git_commit() -> Optional[str]:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              check=True, timeout=10).stdout.strip()
    except Exception:
        return None


def store_meta(source: LabelSource, dataset_name: str, split: str, preprocessor,
               epochs: int, patience: int) -> Dict[str, Any]:
    meta = dict(source=source.name, dataset=dataset_name, split=split, epochs=epochs,
                patience=patience, git_commit=git_commit())
    meta.update(preprocessor_provenance(preprocessor))
    return meta

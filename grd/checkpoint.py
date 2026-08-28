from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class CheckpointConfig:
    model_id: str
    revision: str | None
    hidden_size: int
    num_attention_heads: int
    num_slots: int
    grd_hidden_size: int
    dropout: float
    classifier_depth: int
    max_length: int
    threshold: float
    selected_step: int

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "CheckpointConfig":
        return cls(**{field: raw[field] for field in cls.__dataclass_fields__})


def load_checkpoint_config(checkpoint_dir: str | Path) -> CheckpointConfig:
    path = Path(checkpoint_dir) / "config.json"
    return CheckpointConfig.from_dict(json.loads(path.read_text(encoding="utf-8")))


def sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest(checkpoint_dir: str | Path) -> list[str]:
    root = Path(checkpoint_dir)
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    errors: list[str] = []
    for item in manifest["files"]:
        path = root / item["path"]
        if not path.is_file():
            errors.append(f"missing: {item['path']}")
            continue
        if path.stat().st_size != item["bytes"]:
            errors.append(f"size mismatch: {item['path']}")
        if sha256(path) != item["sha256"]:
            errors.append(f"sha256 mismatch: {item['path']}")
    return errors

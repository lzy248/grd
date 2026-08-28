#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def record_count(path: Path) -> int:
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8-sig") as handle:
            return sum(bool(line.strip()) for line in handle)
    with path.open(encoding="utf-8-sig") as handle:
        return len(json.load(handle))


def expected_files() -> dict[str, set[str]]:
    training = json.loads(
        (ROOT / "configs/training_data.json").read_text(encoding="utf-8")
    )
    evaluation = json.loads(
        (ROOT / "configs/paper_datasets.json").read_text(encoding="utf-8")
    )
    roles: dict[str, set[str]] = {}
    for role in ("train", "validation"):
        for path in training[role]:
            roles.setdefault(path, set()).add(role)
    for name, config in evaluation.items():
        roles.setdefault(config["path"], set()).add(f"evaluation:{name}")
    return roles


def build_manifest() -> dict:
    files = []
    for relative, roles in sorted(expected_files().items()):
        path = ROOT / "data" / relative
        if not path.is_file():
            raise FileNotFoundError(path)
        files.append(
            {
                "path": relative,
                "roles": sorted(roles),
                "records": record_count(path),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    return {
        "format_version": 1,
        "task": "Y(evidence, claim) = 1 iff evidence entails claim",
        "storage": "Git LFS",
        "files": files,
    }


def verify(manifest: dict) -> list[str]:
    errors: list[str] = []
    for item in manifest["files"]:
        path = ROOT / "data" / item["path"]
        if not path.is_file():
            errors.append(f"missing: {item['path']}")
            continue
        if path.stat().st_size != item["bytes"]:
            errors.append(f"size mismatch: {item['path']}")
        if sha256(path) != item["sha256"]:
            errors.append(f"sha256 mismatch: {item['path']}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    manifest_path = ROOT / "data/manifest.json"
    if args.write:
        manifest_path.write_text(
            json.dumps(build_manifest(), indent=2) + "\n", encoding="utf-8"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    errors = verify(manifest)
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"verified {len(manifest['files'])} data files")


if __name__ == "__main__":
    main()

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable


@dataclass(frozen=True)
class Example:
    sample_id: str
    evidence_units: tuple[str, ...]
    claim: str
    label: int


def read_json(path: Path):
    with path.open(encoding="utf-8-sig") as handle:
        return json.load(handle)


def read_jsonl(path: Path):
    with path.open(encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def load_pairs(path: Path) -> list[Example]:
    return [
        Example(str(index), (row[0],), row[1], int(row[2]))
        for index, row in enumerate(read_json(path))
    ]


def load_webnlg(path: Path) -> list[Example]:
    return [
        Example(
            row.get("uid", str(index)),
            (row["premise"],),
            row["hypothesis"],
            int(row["label"] == "e"),
        )
        for index, row in enumerate(read_jsonl(path))
    ]


def load_wikibio(path: Path) -> list[Example]:
    examples: list[Example] = []
    for document in read_json(path):
        evidence = tuple(document["wiki_decomposed"])
        for index, (claim, label) in enumerate(
            zip(document["text_with_error_decomposed"], document["labels"])
        ):
            examples.append(
                Example(
                    f"{document['idx']}:{index}", evidence, claim, int(label == "yes")
                )
            )
    return examples


def load_wikibio_split(
    path: Path, character_split: Callable[[str], list[str]]
) -> list[Example]:
    examples: list[Example] = []
    for document in read_json(path):
        evidence = tuple(character_split(document["wiki_bio_text"]))
        for index, (claim, label) in enumerate(
            zip(document["text_with_error_decomposed"], document["labels"])
        ):
            examples.append(
                Example(
                    f"{document['idx']}:{index}", evidence, claim, int(label == "yes")
                )
            )
    return examples


def load_climate(
    path: Path, sentence_split: Callable[[str], list[str]]
) -> list[Example]:
    examples: list[Example] = []
    for row in read_json(path):
        evidence = tuple(
            sentence
            for item in row["evidences"]
            for sentence in sentence_split(item["evidence"])
        )
        examples.append(
            Example(
                str(row["id"]), evidence, row["claim"], int(row["label"] == "support")
            )
        )
    return examples


def load_climate_split(
    path: Path, character_split: Callable[[str], list[str]]
) -> list[Example]:
    examples: list[Example] = []
    for row in read_json(path):
        evidence_text = " ".join(item["evidence"] for item in row["evidences"])
        examples.append(
            Example(
                str(row["id"]),
                tuple(character_split(evidence_text)),
                row["claim"],
                int(row["label"] == "support"),
            )
        )
    return examples


def load_scifact(
    path: Path, sentence_split: Callable[[str], list[str]]
) -> list[Example]:
    examples: list[Example] = []
    for row in read_json(path):
        evidence = tuple(
            sentence
            for item in row["evidences"]
            for sentence in sentence_split(item["contents"])
        )
        examples.append(
            Example(
                str(row["id"]), evidence, row["claim"], int(row["label"] == "support")
            )
        )
    return examples


def load_scifact_split(
    path: Path, character_split: Callable[[str], list[str]]
) -> list[Example]:
    examples: list[Example] = []
    for row in read_json(path):
        evidence = tuple(
            chunk
            for item in row["evidences"]
            for chunk in character_split(item["contents"])
        )
        examples.append(
            Example(
                str(row["id"]), evidence, row["claim"], int(row["label"] == "support")
            )
        )
    return examples


def pair_stream(examples: Iterable[Example]):
    for sample_index, example in enumerate(examples):
        for evidence in example.evidence_units:
            yield sample_index, evidence, example.claim

#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from itertools import groupby
from pathlib import Path

import stanza
from langchain_text_splitters import RecursiveCharacterTextSplitter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grd.datasets import (  # noqa: E402
    load_climate,
    load_climate_split,
    load_pairs,
    load_scifact,
    load_scifact_split,
    load_webnlg,
    load_wikibio,
    load_wikibio_split,
)
from grd.metrics import binary_metrics  # noqa: E402
from grd.scorer import GRDScorer  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/paper_datasets.json")
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("results/paper_eval.json"))
    parser.add_argument(
        "--summary-output",
        type=Path,
        default=Path("results/paper_eval_summary.json"),
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--datasets", nargs="*")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    configs = json.loads(args.config.read_text(encoding="utf-8"))
    selected = set(args.datasets or configs)
    splitter = None
    character_splitters = {}

    def sentence_split(text: str) -> list[str]:
        nonlocal splitter
        if splitter is None:
            splitter = stanza.Pipeline(lang="en", processors="tokenize", verbose=False)
        return [sentence.text for sentence in splitter(text).sentences]

    def character_split(
        text: str, chunk_size: int, separators: list[str] | None = None
    ) -> list[str]:
        key = (chunk_size, tuple(separators) if separators else None)
        if key not in character_splitters:
            character_splitters[key] = RecursiveCharacterTextSplitter(
                separators=separators,
                chunk_size=chunk_size,
                chunk_overlap=0,
                keep_separator="end",
            )
        return character_splitters[key].split_text(text)

    loaders = {
        "pairs": lambda path, config: load_pairs(path),
        "webnlg": lambda path, config: load_webnlg(path),
        "wikibio": lambda path, config: load_wikibio(path),
        "wikibio_split": lambda path, config: load_wikibio_split(
            path,
            lambda text: character_split(
                text, config["chunk_size"], config.get("separators")
            ),
        ),
        "climate": lambda path, config: load_climate(path, sentence_split),
        "climate_split": lambda path, config: load_climate_split(
            path, lambda text: character_split(text, config["chunk_size"])
        ),
        "scifact": lambda path, config: load_scifact(path, sentence_split),
        "scifact_split": lambda path, config: load_scifact_split(
            path, lambda text: character_split(text, config["chunk_size"])
        ),
    }
    scorer = GRDScorer(args.checkpoint, args.device, args.batch_size)
    output = {
        "task": "Y(evidence, claim) = 1 iff evidence entails claim",
        "checkpoint": args.checkpoint.name,
        "selected_step": scorer.config.selected_step,
        "threshold": scorer.config.threshold,
        "datasets": {},
    }
    for name, config in configs.items():
        if name not in selected:
            continue
        examples = loaders[config["adapter"]](args.data_root / config["path"], config)
        if all(len(example.evidence_units) == 1 for example in examples):
            scores = scorer.score_pairs(
                [(example.evidence_units[0], example.claim) for example in examples],
                show_progress=True,
            )
        else:
            scores = []
            for evidence_units, group in groupby(
                examples, key=lambda row: row.evidence_units
            ):
                grouped_examples = list(group)
                scores.extend(
                    scorer.score_claims_against_evidence(
                        evidence_units,
                        [example.claim for example in grouped_examples],
                    )
                )
        labels = [example.label for example in examples]
        metrics = binary_metrics(labels, scores, scorer.config.threshold)
        output["datasets"][name] = {
            "metrics": metrics,
            "predictions": [
                {
                    "id": example.sample_id,
                    "label": example.label,
                    "score": score,
                }
                for example, score in zip(examples, scores)
            ],
        }
        print(
            f"{name}: Macro-F1={metrics['macro_f1']:.4f} Acc={metrics['accuracy']:.4f}"
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2), encoding="utf-8")
        summary = {
            key: value
            if key != "datasets"
            else {
                dataset: result["metrics"]
                for dataset, result in output["datasets"].items()
            }
            for key, value in output.items()
        }
        args.summary_output.parent.mkdir(parents=True, exist_ok=True)
        args.summary_output.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

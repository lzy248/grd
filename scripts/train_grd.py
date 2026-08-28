#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch import nn
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from grd.training import (  # noqa: E402
    TrainableGRD,
    build_loaders,
    evaluate,
    load_json,
    save_checkpoint,
    set_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument(
        "--data-config", type=Path, default=Path("configs/training_data.json")
    )
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--stage", type=int, choices=(1, 2), required=True)
    parser.add_argument("--restore", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.stage == 2 and args.restore is None:
        raise SystemExit("--restore is required for Stage 2")
    if args.output.exists() and any(args.output.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty output: {args.output}")

    model_config = load_json(args.model_config)
    data_config = load_json(args.data_config)
    stage_config = model_config[f"stage_{args.stage}"]
    epochs = args.epochs or int(stage_config["epochs"])
    learning_rate = args.learning_rate or float(stage_config["learning_rate"])
    set_seed(args.seed)
    train_loader, validation_loader, counts = build_loaders(
        data_config,
        args.data_root,
        args.batch_size,
        args.num_workers,
    )
    model = TrainableGRD(model_config, args.stage, args.restore).to(args.device)
    optimizer = torch.optim.Adam(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=learning_rate,
    )
    loss_fn = nn.BCELoss()
    total_steps = 0
    run_metrics: list[dict] = []
    args.output.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        progress = tqdm(train_loader, desc=f"Stage {args.stage} epoch {epoch}/{epochs}")
        for batch_index, (evidence, claims, labels) in enumerate(progress, start=1):
            scores = model(evidence, claims).float()
            target = labels.float().to(scores.device)
            loss = loss_fn(scores, target)
            (loss / args.gradient_accumulation_steps).backward()
            should_update = (
                batch_index % args.gradient_accumulation_steps == 0
                or batch_index == len(train_loader)
            )
            if should_update:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                total_steps += 1
            progress.set_postfix(loss=f"{float(loss.detach().cpu()):.4f}")

        metrics = evaluate(model, validation_loader, float(model_config["threshold"]))
        metrics.update({"epoch": epoch, "step": total_steps})
        run_metrics.append(metrics)
        training_metadata = {
            "stage": args.stage,
            "epochs": epochs,
            "epoch": epoch,
            "learning_rate": learning_rate,
            "batch_size": args.batch_size,
            "gradient_accumulation_steps": args.gradient_accumulation_steps,
            "seed": args.seed,
            "data": data_config,
            "counts": counts,
            "stage_config": stage_config,
            "validation": metrics,
        }
        save_checkpoint(
            model,
            args.output / f"epoch_{epoch}",
            total_steps,
            training_metadata,
        )
        (args.output / "run_summary.json").write_text(
            json.dumps(
                {
                    "model_config": model_config,
                    "data_config": data_config,
                    "stage": args.stage,
                    "counts": counts,
                    "metrics": run_metrics,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()

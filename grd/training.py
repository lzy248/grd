from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

from .metrics import binary_metrics
from .model import GatedResidualDiscrepancy, PoolingByMultiheadAttention


class PairDataset(Dataset):
    def __init__(self, path: Path):
        with path.open(encoding="utf-8-sig") as handle:
            self.rows = json.load(handle)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[str, str, int]:
        evidence, claim, label = self.rows[index]
        return evidence, claim, int(label)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_loaders(
    data_config: dict[str, Any],
    data_root: Path,
    batch_size: int,
    num_workers: int,
) -> tuple[DataLoader, DataLoader, dict[str, int]]:
    train_sets = [PairDataset(data_root / path) for path in data_config["train"]]
    validation_sets = [
        PairDataset(data_root / path) for path in data_config["validation"]
    ]
    train = ConcatDataset(train_sets)
    validation = ConcatDataset(validation_sets)
    counts = {
        "train": len(train),
        "validation": len(validation),
    }
    return (
        DataLoader(
            train,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
        ),
        DataLoader(
            validation,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
        ),
        counts,
    )


class TrainableGRD(nn.Module):
    def __init__(
        self,
        model_config: dict[str, Any],
        stage: int,
        restore: Path | None = None,
    ):
        super().__init__()
        self.config = model_config
        self.stage = stage
        model_id = model_config["model_id"]
        revision = model_config.get("revision")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, revision=revision, trust_remote_code=True
        )
        backbone = AutoModel.from_pretrained(
            model_id, revision=revision, trust_remote_code=True
        )
        for parameter in backbone.parameters():
            parameter.requires_grad = False

        if stage == 2:
            stage_config = model_config["stage_2"]
            num_layers = len(backbone.encoder.layer)
            last_n = int(stage_config["lora_layers"])
            if last_n < 1 or last_n > num_layers:
                raise ValueError(f"invalid lora_layers={last_n} for {num_layers} layers")
            layer_indices = list(range(num_layers - last_n, num_layers))
            lora_config = LoraConfig(
                r=int(stage_config["lora_rank"]),
                init_lora_weights="olora",
                target_modules=list(stage_config["lora_targets"]),
                layers_to_transform=layer_indices,
            )
            backbone = get_peft_model(backbone, lora_config)
        self.backbone = backbone

        self.pooler = PoolingByMultiheadAttention(
            dim=int(model_config["hidden_size"]),
            num_heads=int(model_config["num_attention_heads"]),
            num_slots=int(model_config["num_slots"]),
        )
        self.reader = GatedResidualDiscrepancy(
            dim=int(model_config["hidden_size"]),
            hidden_dim=int(model_config["grd_hidden_size"]),
            dropout=float(model_config["dropout"]),
            classifier_depth=int(model_config["classifier_depth"]),
        )
        if restore is not None:
            self.pooler.load_state_dict(
                torch.load(restore / "pma.pt", map_location="cpu", weights_only=True),
                strict=True,
            )
            self.reader.load_state_dict(
                torch.load(restore / "grd.pt", map_location="cpu", weights_only=True),
                strict=True,
            )

    def encode(self, texts: Sequence[str]) -> torch.Tensor:
        device = next(self.parameters()).device
        encoded = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=int(self.config["max_length"]),
            return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        hidden = self.backbone(**encoded).last_hidden_state
        return self.pooler(hidden, encoded["attention_mask"])

    def forward(
        self, evidence: Sequence[str], claims: Sequence[str]
    ) -> torch.Tensor:
        embeddings = self.encode(list(evidence) + list(claims))
        batch_size = len(evidence)
        return self.reader(embeddings[:batch_size], embeddings[batch_size:])


@torch.inference_mode()
def evaluate(
    model: TrainableGRD,
    loader: DataLoader,
    threshold: float,
) -> dict[str, float | int]:
    model.eval()
    labels: list[int] = []
    scores: list[float] = []
    losses: list[float] = []
    loss_fn = nn.BCELoss()
    for evidence, claims, batch_labels in loader:
        batch_scores = model(evidence, claims).float()
        target = batch_labels.float().to(batch_scores.device)
        losses.append(float(loss_fn(batch_scores, target).cpu()))
        scores.extend(batch_scores.cpu().tolist())
        labels.extend(batch_labels.tolist())
    metrics = binary_metrics(labels, scores, threshold)
    metrics["loss"] = float(np.mean(losses))
    return metrics


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_checkpoint(
    model: TrainableGRD,
    output: Path,
    selected_step: int,
    training_metadata: dict[str, Any],
) -> None:
    if output.exists():
        raise FileExistsError(f"refusing to overwrite checkpoint: {output}")
    output.mkdir(parents=True)
    torch.save(model.pooler.state_dict(), output / "pma.pt")
    torch.save(model.reader.state_dict(), output / "grd.pt")
    files = [Path("pma.pt"), Path("grd.pt")]
    if model.stage == 2:
        adapter = output / "adapter"
        model.backbone.save_pretrained(adapter)
        files.extend(
            [
                Path("adapter/adapter_config.json"),
                Path("adapter/adapter_model.safetensors"),
            ]
        )

    config = {
        key: model.config[key]
        for key in (
            "model_id",
            "revision",
            "hidden_size",
            "num_attention_heads",
            "num_slots",
            "grd_hidden_size",
            "dropout",
            "classifier_depth",
            "max_length",
            "threshold",
        )
    }
    config["selected_step"] = selected_step
    config["training"] = training_metadata
    (output / "config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    files.insert(0, Path("config.json"))
    manifest = {
        "format_version": 1,
        "checkpoint_name": output.name,
        "selected_step": selected_step,
        "selection": f"stage {model.stage} epoch checkpoint",
        "files": [
            {
                "path": path.as_posix(),
                "bytes": (output / path).stat().st_size,
                "sha256": sha256(output / path),
            }
            for path in files
        ],
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

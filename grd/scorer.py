from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from .checkpoint import load_checkpoint_config, verify_manifest
from .model import GatedResidualDiscrepancy, PoolingByMultiheadAttention


class GRDScorer:
    """Directional scorer for P(evidence entails claim)."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        device: str = "cuda:0",
        batch_size: int = 128,
        verify_hashes: bool = True,
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.config = load_checkpoint_config(self.checkpoint_dir)
        if verify_hashes:
            errors = verify_manifest(self.checkpoint_dir)
            if errors:
                raise RuntimeError("Invalid checkpoint:\n" + "\n".join(errors))
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.model_id,
            revision=self.config.revision,
            trust_remote_code=True,
        )
        backbone = AutoModel.from_pretrained(
            self.config.model_id,
            revision=self.config.revision,
            trust_remote_code=True,
        )
        self.backbone = (
            PeftModel.from_pretrained(backbone, self.checkpoint_dir / "adapter")
            .to(self.device)
            .eval()
        )
        self.pooler = PoolingByMultiheadAttention(
            dim=self.config.hidden_size,
            num_heads=self.config.num_attention_heads,
            num_slots=self.config.num_slots,
        )
        self.pooler.load_state_dict(
            torch.load(
                self.checkpoint_dir / "pma.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
        self.pooler = self.pooler.to(self.device).eval()
        self.reader = GatedResidualDiscrepancy(
            dim=self.config.hidden_size,
            hidden_dim=self.config.grd_hidden_size,
            dropout=self.config.dropout,
            classifier_depth=self.config.classifier_depth,
        )
        self.reader.load_state_dict(
            torch.load(
                self.checkpoint_dir / "grd.pt",
                map_location="cpu",
                weights_only=True,
            )
        )
        self.reader = self.reader.to(self.device).eval()

    @torch.inference_mode()
    def encode(self, texts: Sequence[str]) -> torch.Tensor:
        if not texts:
            return torch.empty(
                (0, self.config.num_slots, self.config.hidden_size),
                device=self.device,
            )
        encoded = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            max_length=self.config.max_length,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        hidden = self.backbone(**encoded).last_hidden_state
        return self.pooler(hidden, encoded["attention_mask"])

    @torch.inference_mode()
    def score_pairs(
        self,
        pairs: Sequence[tuple[str, str]],
        show_progress: bool = False,
    ) -> list[float]:
        scores: list[float] = []
        iterator: Iterable[int] = range(0, len(pairs), self.batch_size)
        if show_progress:
            iterator = tqdm(
                iterator, total=(len(pairs) + self.batch_size - 1) // self.batch_size
            )
        for start in iterator:
            batch = pairs[start : start + self.batch_size]
            evidence = [pair[0] for pair in batch]
            claims = [pair[1] for pair in batch]
            embeddings = self.encode(evidence + claims)
            size = len(batch)
            scores.extend(
                self.reader(embeddings[:size], embeddings[size:]).float().cpu().tolist()
            )
        return scores

    @torch.inference_mode()
    def score_claims_against_evidence(
        self,
        evidence_units: Sequence[str],
        claims: Sequence[str],
    ) -> list[float]:
        """Max-reduce each claim over a shared set of evidence units."""
        if not evidence_units:
            return [0.0] * len(claims)
        evidence_embeddings = self.encode(evidence_units)
        claim_embeddings = self.encode(claims)
        maxima: list[float] = []
        for claim_embedding in claim_embeddings:
            claim_batch = claim_embedding.unsqueeze(0).expand(
                evidence_embeddings.shape[0], -1, -1
            )
            scores: list[torch.Tensor] = []
            for start in range(0, evidence_embeddings.shape[0], self.batch_size):
                end = start + self.batch_size
                scores.append(
                    self.reader(
                        evidence_embeddings[start:end], claim_batch[start:end]
                    ).float()
                )
            maxima.append(float(torch.cat(scores).max().cpu()))
        return maxima

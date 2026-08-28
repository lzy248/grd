from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class MultiheadAttentionBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, layer_norm: bool = True):
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        self.dim = dim
        self.num_heads = num_heads
        self.fc_q = nn.Linear(dim, dim)
        self.fc_k = nn.Linear(dim, dim)
        self.fc_v = nn.Linear(dim, dim)
        self.fc_o = nn.Linear(dim, dim)
        if layer_norm:
            self.ln0 = nn.LayerNorm(dim)
            self.ln1 = nn.LayerNorm(dim)

    def forward(
        self, queries: torch.Tensor, keys: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        batch, num_queries, _ = queries.shape
        num_keys = keys.shape[1]
        head_dim = self.dim // self.num_heads

        def split_heads(value: torch.Tensor, length: int) -> torch.Tensor:
            return (
                value.view(batch, length, self.num_heads, head_dim)
                .transpose(1, 2)
                .reshape(batch * self.num_heads, length, head_dim)
            )

        q = split_heads(self.fc_q(queries), num_queries)
        k = split_heads(self.fc_k(keys), num_keys)
        v = split_heads(self.fc_v(keys), num_keys)
        expanded_mask = (
            mask[:, None, None, :]
            .expand(batch, self.num_heads, num_queries, num_keys)
            .reshape(batch * self.num_heads, num_queries, num_keys)
        )
        scores = q.bmm(k.transpose(1, 2)) / math.sqrt(self.dim)
        scores = scores.masked_fill(expanded_mask == 0, -1e12)
        attention = torch.softmax(scores, dim=-1) * expanded_mask
        output = (
            attention.bmm(v)
            .view(batch, self.num_heads, num_queries, head_dim)
            .transpose(1, 2)
            .reshape(batch, num_queries, self.dim)
        )
        output = queries + output
        if hasattr(self, "ln0"):
            output = self.ln0(output)
        output = output + F.relu(self.fc_o(output))
        if hasattr(self, "ln1"):
            output = self.ln1(output)
        return output


class PoolingByMultiheadAttention(nn.Module):
    def __init__(
        self,
        dim: int = 768,
        num_heads: int = 8,
        num_slots: int = 8,
        layer_norm: bool = True,
        normalize: bool = True,
    ):
        super().__init__()
        self.S = nn.Parameter(torch.empty(1, num_slots, dim))
        nn.init.xavier_uniform_(self.S)
        self.mab = MultiheadAttentionBlock(dim, num_heads, layer_norm)
        self.normalize = normalize

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.S.dtype != torch.bfloat16:
            tokens = tokens.float()
        pooled = self.mab(self.S.expand(tokens.shape[0], -1, -1), tokens, mask)
        if self.normalize:
            pooled = F.normalize(pooled, p=2, dim=-1)
        return pooled


class DifferenceAmplifier(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.1):
        super().__init__()
        input_dim = 2 * dim
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.gate_proj = nn.Linear(input_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, evidence: torch.Tensor, claim: torch.Tensor) -> torch.Tensor:
        directional = evidence - claim
        combined = torch.cat([directional, directional.abs()], dim=-1)
        features = F.relu(self.input_proj(combined))
        gate = torch.sigmoid(self.gate_proj(combined))
        return self.norm(self.dropout(features * gate))


class GatedResidualDiscrepancy(nn.Module):
    def __init__(
        self,
        dim: int = 768,
        hidden_dim: int = 512,
        dropout: float = 0.1,
        classifier_depth: int = 1,
    ):
        super().__init__()
        self.diff_amplifier = DifferenceAmplifier(dim, hidden_dim, dropout)
        layers: list[nn.Module] = []
        for _ in range(classifier_depth):
            layers.extend(
                [nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
            )
        layers.extend([nn.Linear(hidden_dim, 1), nn.Sigmoid()])
        self.classifier = nn.Sequential(*layers)

    def forward(self, evidence: torch.Tensor, claim: torch.Tensor) -> torch.Tensor:
        if evidence.ndim == 2:
            evidence = evidence.unsqueeze(1)
        if claim.ndim == 2:
            claim = claim.unsqueeze(1)
        features = self.diff_amplifier(evidence, claim)
        pooled = features.max(dim=1).values if features.shape[1] > 1 else features[:, 0]
        return self.classifier(pooled).squeeze(-1)

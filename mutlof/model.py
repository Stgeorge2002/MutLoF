"""MutLoF network. Attribute names match the trained checkpoint."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn

from mutlof.tokens import EDIT_WIDTHS, NUMERIC_DIM, REF_MAX_LEN, VOCAB_SIZE


class EditEncoder(nn.Module):
    def __init__(self, hidden_size: int, d_model: int, n_layers: int, n_heads: int, dropout: float):
        super().__init__()
        self.symbol_dim = 32
        self.num_proj = nn.Linear(NUMERIC_DIM, d_model)
        self.symbol = nn.Embedding(VOCAB_SIZE, self.symbol_dim, padding_idx=0)
        self.edit_proj = nn.Linear(d_model + 3 * self.symbol_dim, d_model)
        self.cls_proj = nn.Linear(3, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.to_mean = nn.Linear(d_model, hidden_size)
        self.to_max = nn.Linear(d_model, hidden_size)

    def _pool_symbols(self, ids: torch.Tensor) -> torch.Tensor:
        embedded = self.symbol(ids)
        mask = ids.ne(0).unsqueeze(-1).to(embedded.dtype)
        return (embedded * mask).sum(dim=2) / mask.sum(dim=2).clamp(min=1.0)

    def forward(self, edit_num, edit_mask, inserted_ids, deleted_ids, window_ids, n_edits):
        pieces = torch.cat(
            [
                self.num_proj(edit_num),
                self._pool_symbols(inserted_ids),
                self._pool_symbols(deleted_ids),
                self._pool_symbols(window_ids),
            ],
            dim=-1,
        )
        tokens = self.edit_proj(pieces)
        present = edit_mask.to(torch.bool)
        n_kept = present.sum(dim=1).to(n_edits.dtype)
        overflow = (n_edits - n_kept).clamp(min=0).to(edit_num.dtype)
        cls_in = torch.stack(
            [torch.log1p(n_edits.to(edit_num.dtype)), overflow, present.any(dim=1).to(edit_num.dtype)],
            dim=-1,
        )
        hidden = torch.cat([self.cls_proj(cls_in).unsqueeze(1), tokens], dim=1)
        pad = torch.cat(
            [torch.zeros(present.shape[0], 1, dtype=torch.bool, device=present.device), ~present],
            dim=1,
        )
        encoded = self.transformer(hidden, src_key_padding_mask=pad)
        cls_out = encoded[:, 0]
        edit_out = encoded[:, 1:].masked_fill(~present.unsqueeze(-1), torch.finfo(encoded.dtype).min)
        max_out = edit_out.max(dim=1).values
        max_out = torch.where(~present.any(dim=1, keepdim=True), cls_out, max_out)
        return self.to_mean(cls_out), self.to_max(max_out)


def _sinusoidal(length: int, d_model: int) -> torch.Tensor:
    position = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    angles = position * div
    encoded = torch.zeros(length, d_model)
    encoded[:, 0::2] = torch.sin(angles)
    encoded[:, 1::2] = torch.cos(angles)
    return encoded


class _LatentLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, latents, memory, pad):
        attended, _ = self.attn(self.norm_q(latents), self.norm_kv(memory), self.norm_kv(memory), key_padding_mask=pad, need_weights=False)
        latents = latents + attended
        return latents + self.ff(self.norm_ff(latents))


class ReferenceEncoder(nn.Module):
    def __init__(self, hidden_size: int, d_model: int, n_layers: int, n_heads: int, n_latents: int, dropout: float):
        super().__init__()
        self.max_length = REF_MAX_LEN
        self.token = nn.Embedding(VOCAB_SIZE, d_model, padding_idx=0)
        self.latents = nn.Parameter(torch.randn(1, n_latents, d_model) * 0.02)
        self.register_buffer("pos", _sinusoidal(REF_MAX_LEN, d_model), persistent=False)
        self.layers = nn.ModuleList([_LatentLayer(d_model, n_heads, dropout) for _ in range(n_layers)])
        self.to_mean = nn.Linear(d_model, hidden_size)
        self.to_max = nn.Linear(d_model, hidden_size)

    def forward(self, ref_ids: torch.Tensor):
        present = ref_ids.ne(0)
        length = ref_ids.shape[1]
        memory = self.token(ref_ids.long()) + self.pos[:length].unsqueeze(0).to(dtype=self.token.weight.dtype)
        latents = self.latents.expand(ref_ids.shape[0], -1, -1)
        for layer in self.layers:
            latents = layer(latents, memory, ~present)
        return self.to_mean(latents.mean(dim=1)), self.to_max(latents.max(dim=1).values)


class _Comparison(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        raw = 4 * hidden_size * 2
        self._pre_norm = nn.LayerNorm(raw)
        self._gate = nn.Sequential(
            nn.Linear(raw, raw // 4),
            nn.ReLU(),
            nn.Linear(raw // 4, raw),
            nn.Sigmoid(),
        )
        self._proj = nn.Sequential(
            nn.Linear(raw, 2 * hidden_size),
            nn.GELU(),
            nn.Linear(2 * hidden_size, 4 * hidden_size),
        )

    def forward(self, ref_mean, ref_max, var_mean, var_max):
        ref_pool = torch.cat([ref_mean, ref_max], dim=-1)
        var_pool = torch.cat([var_mean, var_max], dim=-1)
        raw = torch.cat([ref_pool - var_pool, ref_pool * var_pool, ref_pool, var_pool], dim=-1)
        normalized = self._pre_norm(raw)
        return self._proj(normalized * self._gate(normalized))


class _Head(nn.Module):
    def __init__(self, hidden_size: int, head_hidden: int, dropout: float):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(4 * hidden_size + 12, head_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, head_hidden // 2),
            nn.ReLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(head_hidden // 2, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.mlp(features).squeeze(-1))


class _HeadNet(nn.Module):
    def __init__(self, hidden_size: int, head_hidden: int, dropout: float):
        super().__init__()
        self.comparison = _Comparison(hidden_size)
        self.feature_norm = nn.LayerNorm(12)
        self.head = _Head(hidden_size, head_hidden, dropout)

    def forward(self, ref_mean, ref_max, var_mean, var_max, nucleotide_features):
        compared = self.comparison(ref_mean, ref_max, var_mean, var_max)
        return self.head(torch.cat([compared, self.feature_norm(nucleotide_features)], dim=-1))


class LoFModel(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        hidden = int(config["hidden_size"])
        d_model = int(config["code_d_model"])
        dropout = float(config["dropout"])
        encoder_dropout = float(config["code_encoder_dropout"])
        self.encoder = EditEncoder(
            hidden,
            d_model,
            int(config["code_layers"]),
            int(config["code_heads"]),
            encoder_dropout,
        )
        self.reference = ReferenceEncoder(
            hidden,
            d_model,
            int(config["ref_layers"]),
            int(config["ref_heads"]),
            int(config["ref_latents"]),
            float(config["ref_dropout"]),
        )
        self.head_net = _HeadNet(hidden, int(config["head_hidden"]), dropout)

    def score(self, batch: dict) -> torch.Tensor:
        ref_mean, ref_max = self.reference(batch["ref_ids"])
        var_mean, var_max = self.encoder(
            batch["edit_num"],
            batch["edit_mask"],
            batch["inserted_ids"],
            batch["deleted_ids"],
            batch["window_ids"],
            batch["n_edits"],
        )
        return self.head_net(ref_mean, ref_max, var_mean, var_max, batch["nucleotide_features"])


def load_model(path: str | Path, device: torch.device | None = None) -> LoFModel:
    device = device or torch.device("cpu")
    blob = torch.load(path, map_location=device, weights_only=False)
    config = blob.get("model_config") or {}
    if not config.get("encode_reference"):
        raise ValueError(f"{path} is not a MutLoF sequence checkpoint")
    model = LoFModel(config)
    model.load_state_dict(blob["state_dict"])
    model.eval()
    return model.to(device)


def checkpoint_path(directory: str | Path, width: int) -> Path:
    """Find the checkpoint for one ladder width inside a weights directory."""
    if width not in EDIT_WIDTHS:
        raise ValueError(f"edit width must be one of {EDIT_WIDTHS}, got {width}")
    root = Path(directory)
    candidates = (
        root / f"w{width}.pt",
        root / f"w{width}" / "model_best.pt",
        root / f"w{width}" / "seed0" / "checkpoints" / "model_best.pt",
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"no w{width} checkpoint in {root}. "
        f"Expected one of: {', '.join(str(path.relative_to(root)) for path in candidates)}"
    )


def load_ladder(directory: str | Path, device: torch.device | None = None) -> dict[int, LoFModel]:
    """Load w16 through w2048. A list is later scored by the width that holds it."""
    root = Path(directory)
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a directory of width checkpoints")
    missing: list[int] = []
    models: dict[int, LoFModel] = {}
    for width in EDIT_WIDTHS:
        try:
            path = checkpoint_path(root, width)
        except FileNotFoundError:
            missing.append(width)
            continue
        models[width] = load_model(path, device)
    if missing:
        raise FileNotFoundError(
            f"{root} is missing checkpoints for widths {missing}. "
            "Copy each outputs/lof_code_refseq/w<width>/seed0/checkpoints/model_best.pt "
            "to w<width>.pt in this directory."
        )
    return models

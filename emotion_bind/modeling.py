"""Emotion-BIND model definitions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping

import torch
from torch import nn
import torch.nn.functional as F

from emotion_bind.modules.mrope import MultimodalRotaryEmbedding


@dataclass
class EmotionBindConfig:
    """Configuration for the lightweight Emotion-BIND classifier."""

    labels: List[str] = field(
        default_factory=lambda: ["neutral", "angry", "happy", "sad", "worried", "surprise", "fear"]
    )
    modalities: List[str] = field(default_factory=lambda: ["text", "image", "audio", "video"])
    input_dim: int = 1024
    hidden_dim: int = 384
    num_layers: int = 2
    num_heads: int = 6
    dropout: float = 0.1
    use_mrope: bool = True


class EmotionBindClassifier(nn.Module):
    """Classifier over ImageBind modality embeddings.

    The module accepts a dictionary of modality tensors. Each tensor can be
    [batch, input_dim] for pooled features or [batch, tokens, input_dim] for
    token-level features. Token-level position ids can be passed through the
    optional position_ids argument.
    """

    def __init__(self, config: EmotionBindConfig) -> None:
        super().__init__()
        self.config = config
        self.modalities = list(config.modalities)
        self.labels = list(config.labels)
        self.projections = nn.ModuleDict(
            {
                modality: nn.Sequential(
                    nn.LayerNorm(config.input_dim),
                    nn.Linear(config.input_dim, config.hidden_dim),
                    nn.GELU(),
                    nn.Dropout(config.dropout),
                )
                for modality in self.modalities
            }
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_dim,
            nhead=config.num_heads,
            dim_feedforward=config.hidden_dim * 4,
            dropout=config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=config.num_layers)
        self.norm = nn.LayerNorm(config.hidden_dim)
        self.classifier = nn.Linear(config.hidden_dim, len(config.labels))
        self.mrope = (
            MultimodalRotaryEmbedding(config.hidden_dim)
            if config.use_mrope and config.hidden_dim % 6 == 0
            else None
        )

    def forward(
        self,
        features: Mapping[str, torch.Tensor],
        labels: torch.Tensor | None = None,
        position_ids: Mapping[str, torch.Tensor] | None = None,
    ) -> Dict[str, torch.Tensor]:
        sequence_parts: List[torch.Tensor] = []
        position_parts: List[torch.Tensor] = []
        for modality in self.modalities:
            if modality not in features:
                continue
            values = features[modality]
            if values.ndim == 2:
                values = values.unsqueeze(1)
            if values.ndim != 3:
                raise ValueError(f"{modality} features must be [B, D] or [B, T, D].")
            sequence_parts.append(self.projections[modality](values))
            position_parts.append(
                self._positions_for_modality(
                    modality,
                    batch_size=values.shape[0],
                    seq_len=values.shape[1],
                    device=values.device,
                    explicit_positions=None if position_ids is None else position_ids.get(modality),
                )
            )

        if not sequence_parts:
            raise ValueError("No supported modality features were provided.")

        sequence = torch.cat(sequence_parts, dim=1)
        positions = torch.cat(position_parts, dim=1)
        if self.mrope is not None:
            sequence = self.mrope(sequence, positions)

        encoded = self.encoder(sequence)
        pooled = self.norm(encoded.mean(dim=1))
        logits = self.classifier(pooled)
        output: Dict[str, torch.Tensor] = {"logits": logits}
        if labels is not None:
            output["loss"] = F.cross_entropy(logits, labels)
        return output

    @staticmethod
    def _positions_for_modality(
        modality: str,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        explicit_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if explicit_positions is not None:
            if explicit_positions.ndim == 2:
                explicit_positions = explicit_positions.unsqueeze(0).expand(batch_size, -1, -1)
            return explicit_positions.to(device)

        token_ids = torch.arange(seq_len, device=device)
        if modality == "text":
            base = torch.stack((token_ids, token_ids, token_ids), dim=-1)
        elif modality == "image":
            base = torch.stack((torch.zeros_like(token_ids), token_ids, token_ids), dim=-1)
        elif modality == "video":
            base = torch.stack((token_ids, torch.zeros_like(token_ids), torch.zeros_like(token_ids)), dim=-1)
        elif modality == "audio":
            base = torch.stack((token_ids, torch.zeros_like(token_ids), token_ids), dim=-1)
        else:
            base = torch.stack((token_ids, token_ids, torch.zeros_like(token_ids)), dim=-1)
        return base.unsqueeze(0).expand(batch_size, -1, -1)

    def predict_labels(self, features: Mapping[str, torch.Tensor]) -> List[str]:
        with torch.no_grad():
            logits = self(features)["logits"]
            indices = logits.argmax(dim=-1).tolist()
        return [self.labels[index] for index in indices]


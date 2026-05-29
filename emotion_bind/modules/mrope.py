"""Multimodal rotary positional embedding.

The implementation follows the Qwen2-VL idea of decomposing rotary position
embedding into temporal, height, and width axes. Text uses the same position id
for all three axes; images use fixed temporal ids and spatial height/width ids;
videos use all three axes.
"""

from __future__ import annotations

import torch
from torch import nn


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate pairs in the last dimension."""

    half = x.shape[-1] // 2
    first, second = x[..., :half], x[..., half:]
    return torch.cat((-second, first), dim=-1)


def build_text_position_ids(length: int, start: int = 0, device: torch.device | None = None) -> torch.Tensor:
    """Return [length, 3] m-ROPE ids for a text sequence."""

    ids = torch.arange(start, start + length, device=device)
    return torch.stack((ids, ids, ids), dim=-1)


def build_image_position_ids(
    grid_h: int,
    grid_w: int,
    temporal_id: int = 0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Return [grid_h * grid_w, 3] ids for image visual tokens."""

    h_ids = torch.arange(grid_h, device=device)
    w_ids = torch.arange(grid_w, device=device)
    height, width = torch.meshgrid(h_ids, w_ids, indexing="ij")
    time = torch.full_like(height, temporal_id)
    return torch.stack((time.reshape(-1), height.reshape(-1), width.reshape(-1)), dim=-1)


def build_video_position_ids(
    num_frames: int,
    grid_h: int,
    grid_w: int,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Return [num_frames * grid_h * grid_w, 3] ids for video visual tokens."""

    t_ids = torch.arange(num_frames, device=device)
    h_ids = torch.arange(grid_h, device=device)
    w_ids = torch.arange(grid_w, device=device)
    time, height, width = torch.meshgrid(t_ids, h_ids, w_ids, indexing="ij")
    return torch.stack((time.reshape(-1), height.reshape(-1), width.reshape(-1)), dim=-1)


class MultimodalRotaryEmbedding(nn.Module):
    """Apply rotary embedding separately over temporal, height, and width axes."""

    def __init__(self, dim: int, base: float = 10000.0) -> None:
        super().__init__()
        if dim % 6 != 0:
            raise ValueError("m-ROPE dimension must be divisible by 6.")
        self.dim = dim
        self.axis_dim = dim // 3
        inv_freq = 1.0 / (base ** (torch.arange(0, self.axis_dim, 2).float() / self.axis_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        """Apply m-ROPE.

        Args:
            x: Tensor of shape [batch, seq_len, dim].
            position_ids: Tensor of shape [seq_len, 3] or [batch, seq_len, 3].
        """

        if x.ndim != 3:
            raise ValueError("Expected x with shape [batch, seq_len, dim].")
        if x.shape[-1] != self.dim:
            raise ValueError(f"Expected last dimension {self.dim}, got {x.shape[-1]}.")

        batch_size, seq_len, _ = x.shape
        if position_ids.ndim == 2:
            position_ids = position_ids.unsqueeze(0).expand(batch_size, -1, -1)
        if position_ids.shape[:2] != (batch_size, seq_len) or position_ids.shape[-1] != 3:
            raise ValueError("position_ids must have shape [seq_len, 3] or [batch, seq_len, 3].")

        axis_chunks = x.split(self.axis_dim, dim=-1)
        rotated_chunks = []
        for axis, chunk in enumerate(axis_chunks):
            axis_positions = position_ids[..., axis].to(device=x.device, dtype=self.inv_freq.dtype)
            freqs = axis_positions.unsqueeze(-1) * self.inv_freq.to(x.device)
            emb = torch.cat((freqs, freqs), dim=-1).to(dtype=x.dtype)
            rotated_chunks.append((chunk * emb.cos()) + (rotate_half(chunk) * emb.sin()))
        return torch.cat(rotated_chunks, dim=-1)


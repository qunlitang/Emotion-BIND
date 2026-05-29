import torch

from emotion_bind.modules.mrope import (
    MultimodalRotaryEmbedding,
    build_image_position_ids,
    build_text_position_ids,
    build_video_position_ids,
)


def test_position_builders_shape():
    assert build_text_position_ids(5).shape == (5, 3)
    assert build_image_position_ids(2, 3).shape == (6, 3)
    assert build_video_position_ids(4, 2, 3).shape == (24, 3)


def test_mrope_preserves_shape():
    module = MultimodalRotaryEmbedding(dim=384)
    x = torch.randn(2, 7, 384)
    positions = build_text_position_ids(7)
    y = module(x, positions)
    assert y.shape == x.shape


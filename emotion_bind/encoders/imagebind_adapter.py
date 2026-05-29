"""ImageBind adapter used by Emotion-BIND.

This module intentionally imports ImageBind lazily. The upstream ImageBind
package and weights are not redistributed here because they are released under
their own license. Install ImageBind from the official repository before using
this adapter.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Sequence

import torch
import torch.nn.functional as F


@dataclass
class ImageBindFeatureConfig:
    """Runtime options for ImageBind feature extraction."""

    device: str = "cuda"
    pretrained: bool = True
    normalize: bool = True
    aggregate_frames: str = "mean"


class ImageBindEncoder:
    """Thin wrapper around the official ImageBind implementation.

    Expected input is a list of dictionaries. Supported fields are:
    - text: utterance transcript or prompt text.
    - image_path: path to an image or representative frame.
    - frame_paths: list of sampled frame paths for a video clip.
    - audio_path: path to a waveform readable by ImageBind.

    The encoder returns a dictionary mapping modality names to tensors of shape
    [batch, 1024]. Missing modalities are represented as zeros for modalities
    that appear elsewhere in the batch.
    """

    def __init__(self, config: ImageBindFeatureConfig | None = None) -> None:
        self.config = config or ImageBindFeatureConfig()
        self.device = torch.device(self.config.device if torch.cuda.is_available() else "cpu")

        try:
            from imagebind import data as imagebind_data
            from imagebind.models import imagebind_model
            from imagebind.models.imagebind_model import ModalityType
        except ImportError as exc:
            raise ImportError(
                "ImageBind is required for feature extraction. Install it with "
                "`pip install git+https://github.com/facebookresearch/ImageBind.git`."
            ) from exc

        self.data = imagebind_data
        self.modality_type = ModalityType
        self.model = imagebind_model.imagebind_huge(pretrained=self.config.pretrained)
        self.model.eval()
        self.model.to(self.device)

    @torch.no_grad()
    def encode(self, samples: Sequence[Mapping[str, Any]]) -> Dict[str, torch.Tensor]:
        """Encode a batch of manifest samples."""

        if not samples:
            raise ValueError("Cannot encode an empty batch.")

        encoded: MutableMapping[str, tuple[List[int], torch.Tensor]] = {}

        text_indices, texts = self._collect_values(samples, "text")
        if texts:
            inputs = {self.modality_type.TEXT: self.data.load_and_transform_text(texts, self.device)}
            features = self.model(inputs)[self.modality_type.TEXT]
            encoded["text"] = (text_indices, self._postprocess(features))

        image_indices, image_paths = self._collect_paths(samples, "image_path")
        if image_paths:
            inputs = {
                self.modality_type.VISION: self.data.load_and_transform_vision_data(
                    image_paths, self.device
                )
            }
            features = self.model(inputs)[self.modality_type.VISION]
            encoded["image"] = (image_indices, self._postprocess(features))

        audio_indices, audio_paths = self._collect_paths(samples, "audio_path")
        if audio_paths:
            inputs = {
                self.modality_type.AUDIO: self.data.load_and_transform_audio_data(
                    audio_paths, self.device
                )
            }
            features = self.model(inputs)[self.modality_type.AUDIO]
            encoded["audio"] = (audio_indices, self._postprocess(features))

        frame_indices, frame_paths, frame_counts = self._collect_frame_paths(samples)
        if frame_paths:
            inputs = {
                self.modality_type.VISION: self.data.load_and_transform_vision_data(
                    frame_paths, self.device
                )
            }
            frame_features = self.model(inputs)[self.modality_type.VISION]
            video_features = self._aggregate_frame_features(frame_features, frame_counts)
            encoded["video"] = (frame_indices, self._postprocess(video_features))

        if not encoded:
            raise ValueError("No supported modalities were found in the batch.")

        feature_dim = next(iter(encoded.values()))[1].shape[-1]
        batch_size = len(samples)
        output: Dict[str, torch.Tensor] = {}
        for name, (indices, values) in encoded.items():
            dense = values.new_zeros((batch_size, feature_dim))
            dense[torch.tensor(indices, device=values.device)] = values
            output[name] = dense
        return output

    def _postprocess(self, features: torch.Tensor) -> torch.Tensor:
        if self.config.normalize:
            return F.normalize(features, dim=-1)
        return features

    @staticmethod
    def _collect_values(
        samples: Sequence[Mapping[str, Any]], field: str
    ) -> tuple[List[int], List[str]]:
        indices: List[int] = []
        values: List[str] = []
        for index, sample in enumerate(samples):
            value = sample.get(field)
            if value:
                indices.append(index)
                values.append(str(value))
        return indices, values

    @staticmethod
    def _collect_paths(
        samples: Sequence[Mapping[str, Any]], field: str
    ) -> tuple[List[int], List[str]]:
        indices: List[int] = []
        paths: List[str] = []
        for index, sample in enumerate(samples):
            value = sample.get(field)
            if value:
                path = Path(value)
                if not path.exists():
                    raise FileNotFoundError(f"{field} does not exist: {path}")
                indices.append(index)
                paths.append(str(path))
        return indices, paths

    @staticmethod
    def _collect_frame_paths(
        samples: Sequence[Mapping[str, Any]]
    ) -> tuple[List[int], List[str], List[int]]:
        sample_indices: List[int] = []
        paths: List[str] = []
        counts: List[int] = []
        for index, sample in enumerate(samples):
            frame_paths = sample.get("frame_paths") or []
            if isinstance(frame_paths, str):
                frame_paths = [part for part in frame_paths.split(";") if part]
            if not frame_paths:
                continue
            for frame_path in frame_paths:
                path = Path(frame_path)
                if not path.exists():
                    raise FileNotFoundError(f"frame path does not exist: {path}")
                paths.append(str(path))
            sample_indices.append(index)
            counts.append(len(frame_paths))
        return sample_indices, paths, counts

    def _aggregate_frame_features(
        self, frame_features: torch.Tensor, frame_counts: Iterable[int]
    ) -> torch.Tensor:
        outputs: List[torch.Tensor] = []
        cursor = 0
        for count in frame_counts:
            clip_features = frame_features[cursor : cursor + count]
            cursor += count
            if self.config.aggregate_frames == "max":
                outputs.append(clip_features.max(dim=0).values)
            elif self.config.aggregate_frames == "mean":
                outputs.append(clip_features.mean(dim=0))
            else:
                raise ValueError(f"Unknown frame aggregation: {self.config.aggregate_frames}")
        return torch.stack(outputs, dim=0)


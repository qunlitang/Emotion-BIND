"""Run inference on one cached feature file."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from emotion_bind.modeling import EmotionBindClassifier, EmotionBindConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict one sample with Emotion-BIND.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model_cfg = EmotionBindConfig(**checkpoint["model_config"])
    model = EmotionBindClassifier(model_cfg)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    payload = torch.load(Path(args.features), map_location="cpu")
    raw_features = payload.get("features", payload)
    features = {name: value.unsqueeze(0).to(device) for name, value in raw_features.items()}
    with torch.no_grad():
        logits = model(features)["logits"]
        probs = logits.softmax(dim=-1).squeeze(0).cpu()
    index = int(probs.argmax())
    print({"label": model.labels[index], "confidence": float(probs[index])})


if __name__ == "__main__":
    main()


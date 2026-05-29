"""Evaluate an Emotion-BIND checkpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from emotion_bind.data import CachedFeatureDataset, collate_cached_features
from emotion_bind.metrics import compute_metrics
from emotion_bind.modeling import EmotionBindClassifier, EmotionBindConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Emotion-BIND.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", default="results/evaluation.json")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    model_cfg = EmotionBindConfig(**checkpoint["model_config"])
    dataset = CachedFeatureDataset(args.manifest, labels=model_cfg.labels)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_cached_features,
    )
    model = EmotionBindClassifier(model_cfg)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    y_true, y_pred, ids = [], [], []
    with torch.no_grad():
        for batch in loader:
            features = {name: value.to(device) for name, value in batch["features"].items()}
            labels = batch["labels"].to(device)
            logits = model(features)["logits"]
            predictions = logits.argmax(dim=-1)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(predictions.cpu().tolist())
            ids.extend(batch["ids"])

    metrics = compute_metrics(y_true, y_pred, model.labels)
    metrics["predictions"] = [
        {
            "id": sample_id,
            "target": model.labels[target],
            "prediction": model.labels[prediction],
        }
        for sample_id, target, prediction in zip(ids, y_true, y_pred)
    ]
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps({key: metrics[key] for key in ["accuracy", "uar", "war", "weighted_f1"]}, indent=2))


if __name__ == "__main__":
    main()


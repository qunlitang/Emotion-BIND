"""Train Emotion-BIND on cached ImageBind features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import yaml

from emotion_bind.data import CachedFeatureDataset, collate_cached_features
from emotion_bind.metrics import compute_metrics
from emotion_bind.modeling import EmotionBindClassifier, EmotionBindConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Emotion-BIND.")
    parser.add_argument("--config", default="configs/emotion_bind.yaml")
    return parser.parse_args()


def load_config(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def move_features(features: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    return {name: value.to(device) for name, value in features.items()}


def evaluate(model: EmotionBindClassifier, loader: DataLoader, device: torch.device) -> Dict[str, object]:
    model.eval()
    y_true, y_pred = [], []
    with torch.no_grad():
        for batch in loader:
            labels = batch["labels"].to(device)
            outputs = model(move_features(batch["features"], device))
            predictions = outputs["logits"].argmax(dim=-1)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(predictions.cpu().tolist())
    return compute_metrics(y_true, y_pred, model.labels)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed)

    device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")
    output_dir = Path(cfg.get("output_dir", "outputs/emotion_bind"))
    output_dir.mkdir(parents=True, exist_ok=True)

    labels = list(cfg["labels"])
    train_dataset = CachedFeatureDataset(cfg["train_manifest"], labels=labels)
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(cfg.get("batch_size", 16)),
        shuffle=True,
        num_workers=int(cfg.get("num_workers", 4)),
        collate_fn=collate_cached_features,
    )

    val_loader = None
    if cfg.get("val_manifest"):
        val_dataset = CachedFeatureDataset(cfg["val_manifest"], labels=labels)
        val_loader = DataLoader(
            val_dataset,
            batch_size=int(cfg.get("batch_size", 16)),
            shuffle=False,
            num_workers=int(cfg.get("num_workers", 4)),
            collate_fn=collate_cached_features,
        )

    model_cfg = EmotionBindConfig(
        labels=labels,
        modalities=list(cfg.get("modalities", ["text", "image", "audio", "video"])),
        input_dim=int(cfg.get("input_dim", 1024)),
        hidden_dim=int(cfg.get("hidden_dim", 384)),
        num_layers=int(cfg.get("num_layers", 2)),
        num_heads=int(cfg.get("num_heads", 6)),
        dropout=float(cfg.get("dropout", 0.1)),
        use_mrope=bool(cfg.get("use_mrope", True)),
    )
    model = EmotionBindClassifier(model_cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.get("learning_rate", 1e-4)),
        weight_decay=float(cfg.get("weight_decay", 0.01)),
    )

    best_score = -1.0
    epochs = int(cfg.get("epochs", 10))
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in tqdm(train_loader, desc=f"epoch {epoch}/{epochs}"):
            optimizer.zero_grad(set_to_none=True)
            labels_tensor = batch["labels"].to(device)
            outputs = model(move_features(batch["features"], device), labels=labels_tensor)
            loss = outputs["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.get("max_grad_norm", 1.0)))
            optimizer.step()
            total_loss += float(loss.detach().cpu())

        metrics = {"train_loss": total_loss / max(len(train_loader), 1)}
        if val_loader is not None:
            metrics.update(evaluate(model, val_loader, device))
            score = float(metrics["uar"])
        else:
            score = -metrics["train_loss"]

        metrics_path = output_dir / f"epoch_{epoch:03d}_metrics.json"
        metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        if score > best_score:
            best_score = score
            checkpoint = {
                "model_state": model.state_dict(),
                "model_config": model_cfg.__dict__,
                "train_config": cfg,
                "epoch": epoch,
                "metrics": metrics,
            }
            torch.save(checkpoint, output_dir / "best.pt")


if __name__ == "__main__":
    main()


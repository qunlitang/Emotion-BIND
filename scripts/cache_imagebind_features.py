"""Cache ImageBind features for a manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from tqdm import tqdm

from emotion_bind.data.manifest import read_jsonl, write_jsonl
from emotion_bind.encoders import ImageBindEncoder, ImageBindFeatureConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cache ImageBind features.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--output-manifest", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--aggregate-frames", choices=["mean", "max"], default="mean")
    return parser.parse_args()


def safe_id(value: str) -> str:
    return "".join(char if char.isalnum() or char in "-_." else "_" for char in value)


def main() -> None:
    args = parse_args()
    records = read_jsonl(args.manifest)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    encoder = ImageBindEncoder(
        ImageBindFeatureConfig(device=args.device, aggregate_frames=args.aggregate_frames)
    )

    enriched_records = []
    for record in tqdm(records, desc="caching ImageBind features"):
        features = encoder.encode([record])
        cpu_features = {name: value.squeeze(0).detach().cpu() for name, value in features.items()}
        feature_path = output_dir / f"{safe_id(str(record.get('id', len(enriched_records))))}.pt"
        torch.save({"id": record.get("id"), "features": cpu_features, "label": record.get("label")}, feature_path)
        enriched = dict(record)
        enriched["features_path"] = str(feature_path)
        enriched_records.append(enriched)

    write_jsonl(args.output_manifest, enriched_records)


if __name__ == "__main__":
    main()


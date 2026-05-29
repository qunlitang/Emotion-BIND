"""Convert a CSV file into the JSONL manifest expected by Emotion-BIND."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare an Emotion-BIND manifest.")
    parser.add_argument("--input-csv", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--frame-separator", default=";")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with Path(args.input_csv).open("r", encoding="utf-8-sig") as source, output_path.open(
        "w", encoding="utf-8"
    ) as target:
        reader = csv.DictReader(source)
        required = {"id", "label"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise KeyError(f"Missing required CSV columns: {sorted(missing)}")
        for row in reader:
            record = {
                "id": row["id"],
                "label": row["label"],
            }
            for field in ["text", "image_path", "audio_path", "video_path", "split", "dataset"]:
                if row.get(field):
                    record[field] = row[field]
            if row.get("frame_paths"):
                record["frame_paths"] = [
                    value for value in row["frame_paths"].split(args.frame_separator) if value
                ]
            target.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()


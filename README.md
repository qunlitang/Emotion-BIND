# Emotion-BIND

Reference implementation for **Emotion-BIND for Multimodal Emotion Recognition and Reasoning**.

This repository provides a reproducible code structure for the method described
in the manuscript:

- ImageBind-based multimodal feature extraction for text, image/frame, audio,
  and video frame inputs.
- Multimodal rotary positional embedding (m-ROPE) with temporal, height, and
  width position components.
- A lightweight transformer classifier for multimodal emotion recognition.
- Training, evaluation, inference, and feature-caching scripts.

Raw datasets, pretrained third-party checkpoints, and generated experiment logs
are not redistributed here. Obtain them from the original providers and follow
their licenses.

## Repository Status

This repository is intended as an implementation and reproducibility release.
If you use it to support a paper submission, run the training and evaluation
commands on the licensed datasets and archive the exact released version, logs,
configuration files, and checkpoints allowed by license. Do not cite unverified
metrics as reproduced results.

## Data Sources

The datasets used by the manuscript should be obtained from their official
sources:

| Dataset | Link | Notes |
| --- | --- | --- |
| DFEW | https://dfew-dataset.github.io/ | Dynamic Facial Expression in the Wild. Follow the dataset access terms. |
| MELD | https://affective-meld.github.io/ | Multimodal EmotionLines Dataset. Follow the dataset access terms. |
| MERR / Emotion-LLaMA | https://github.com/ZebangCheng/Emotion-LLaMA | Dataset annotations and upstream code. Raw media may have separate restrictions. |

## Third-Party Code and Models

This implementation was prepared with reference to Emotion-LLaMA and uses
ImageBind as an external dependency. ImageBind code and model weights are
released by Meta under CC-BY-NC 4.0, so they are not vendored into this
repository. Qwen2-VL is cited for the m-ROPE design; this repository implements
the positional encoding module directly and does not redistribute Qwen2-VL
weights.

Useful upstream links:

- Emotion-LLaMA: https://github.com/ZebangCheng/Emotion-LLaMA
- ImageBind: https://github.com/facebookresearch/ImageBind
- Qwen2-VL: https://github.com/QwenLM/Qwen2-VL

## Installation

```bash
conda create -n emotion-bind python=3.9 -y
conda activate emotion-bind
pip install -r requirements.txt
pip install git+https://github.com/facebookresearch/ImageBind.git
pip install -e .
```

ImageBind may require additional system libraries for audio/video processing.
Use the official ImageBind installation notes if your local environment differs.

## Manifest Format

Emotion-BIND uses JSONL manifests. Each line is one sample:

```json
{
  "id": "sample_0001",
  "dataset": "MELD",
  "split": "train",
  "label": "neutral",
  "text": "I am fine.",
  "image_path": "/abs/path/to/keyframe.jpg",
  "audio_path": "/abs/path/to/audio.wav",
  "frame_paths": ["/abs/path/to/frame_000.jpg", "/abs/path/to/frame_001.jpg"]
}
```

For video clips, pre-extract a small set of representative frames and put their
paths in `frame_paths`. They are encoded with ImageBind's vision encoder and
pooled into one video embedding.

To convert a CSV file with columns such as `id,label,text,image_path,audio_path,
frame_paths,split,dataset`:

```bash
python scripts/prepare_manifest.py \
  --input-csv data/raw/train.csv \
  --output-jsonl data/processed/train.jsonl
```

## Cache ImageBind Features

```bash
python scripts/cache_imagebind_features.py \
  --manifest data/processed/train.jsonl \
  --output-dir data/processed/features/train \
  --output-manifest data/processed/train_features.jsonl \
  --device cuda
```

Repeat for validation and test manifests. The training scripts consume the
`*_features.jsonl` files rather than raw videos.

## Training

Edit `configs/emotion_bind.yaml`, `configs/dfew.yaml`, or `configs/meld.yaml`
so that manifest paths match your machine.

```bash
python train.py --config configs/meld.yaml
```

The best checkpoint is written to `outputs/<run-name>/best.pt`, with metric JSON
files for each epoch.

## Evaluation

```bash
python evaluate.py \
  --checkpoint outputs/meld/best.pt \
  --manifest data/meld/test_features.jsonl \
  --output results/meld_test.json
```

The evaluator reports accuracy, UAR, WAR, weighted F1, per-class scores, a
confusion matrix, and per-sample predictions.

## Inference

```bash
python infer.py \
  --checkpoint outputs/meld/best.pt \
  --features data/meld/features/test/sample_0001.pt
```

## Reproducibility Checklist

- Commit the exact code version used for experiments.
- Keep the exact YAML config files used for each run.
- Report random seed, hardware, CUDA/PyTorch versions, and dataset split files.
- Archive the release with Zenodo or another DOI-minting repository.
- Do not upload raw dataset videos, proprietary checkpoints, or restricted
  third-party assets.

## License

This repository is released under the BSD 3-Clause license. Third-party
datasets, upstream codebases, and pretrained weights remain under their own
licenses. See `THIRD_PARTY_NOTICES.md`.


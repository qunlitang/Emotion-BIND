# Upstream Base

This repository was prepared after reviewing the user-provided
`Emotion-LLaMA.zip` archive, which contains the public Emotion-LLaMA codebase
and local experimental modifications. The archive showed an incomplete direct
integration of ImageBind into `minigpt4/models/minigpt_base.py`; for example,
the ImageBind path fields and forward return values were inconsistent.

For a cleaner release, Emotion-BIND is organized as a standalone implementation
layer instead of publishing those incomplete local edits directly. The new code
keeps the same research intent:

- use ImageBind to obtain aligned multimodal features;
- introduce m-ROPE-style temporal/height/width positional encoding;
- train and evaluate emotion recognition models on cached multimodal features.

The upstream Emotion-LLaMA repository remains the proper reference for the
original baseline code:

https://github.com/ZebangCheng/Emotion-LLaMA


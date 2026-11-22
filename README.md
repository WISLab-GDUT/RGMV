# RGMV2: Consistency-Guided Multi-View Generation

RGMV2 is an inference pipeline for generating six consistent views of a single object image. It estimates normal-map reliability from repeated Stage1 predictions, then uses that reliability to modulate ControlNet residuals during Stage2 generation.

## How it works

1. Stage1 predicts six normal maps for each of several random seeds.
2. Per-pixel angular disagreement across seeds is converted to a reliability map: `R = exp(-gamma * angular_variance)`.
3. The reliability map scales the official Normal BAE ControlNet residuals while MV-Adapter generates the six RGB views.

The repository includes the inference-specific MV-Adapter pipeline and supporting modules under `mvadapter/`. A separate GeoDec or MV-Adapter checkout is not required.

## Requirements

- Python 3.10 or 3.11
- A CUDA-capable GPU is recommended
- PyTorch with a CUDA build compatible with your system

Install PyTorch from the [official PyTorch installation selector](https://pytorch.org/get-started/locally/), then install the Python dependencies:

```bash
pip install -r requirements.txt
```

## Model weights

Model weights are downloaded from their model repositories at runtime, or from the local Hugging Face cache when available:

- Stable Diffusion 2.1 base: [`Manojb/stable-diffusion-2-1-base`](https://huggingface.co/Manojb/stable-diffusion-2-1-base)
- MV-Adapter: [`huanngzh/mv-adapter`](https://huggingface.co/huanngzh/mv-adapter), file `mvadapter_i2mv_sd21.safetensors`
- Normal BAE ControlNet: [`thibaud/controlnet-sd21-normalbae-diffusers`](https://huggingface.co/thibaud/controlnet-sd21-normalbae-diffusers)
- Stage1 checkpoint: [`xiaoyupeng/rgmv2-stage1`](https://huggingface.co/xiaoyupeng/rgmv2-stage1), file `stage1_2.ckpt`

Download the checkpoint:

```bash
hf download xiaoyupeng/rgmv2-stage1 stage1_2.ckpt --local-dir checkpoints/stage1

Download the checkpoint:

```bash
hf download xiaoyupeng/rgmv2-stage1 stage1_2.ckpt --local-dir checkpoints/stage1
```

Review and follow the license and access terms shown on each model card. This repository contains inference code, not model weights.

## Run inference

Use a square RGBA image with the object on a transparent background for the intended centering behavior:

```bash
python infer.py \
  --image path/to/object_rgba.png \
  --stage1-checkpoint checkpoints/stage1_2.ckpt \
  --output outputs/object
```

The default configuration uses 512×512 images, 30 diffusion steps, guidance scale 3.0, three Stage1 seeds (`0, 1, 2`), `gamma=2`, ControlNet base scale `0.7`, and gate range `[0, 1]`. These can be changed with command-line options; run `python infer.py --help` for the full list.

The output directory contains six view images and `views.png`, a contact sheet of the generated views.

## Vendored source

The inference modules in `mvadapter/` are adapted from the [MV-Adapter](https://github.com/huanngzh/MV-Adapter) and GeoDec project code. The upstream MV-Adapter Apache-2.0 license is included as `LICENSE-MV-Adapter`; see `THIRD_PARTY_NOTICES.md` for details. Other model and software licenses remain with their respective authors.

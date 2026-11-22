# RGMV2 inference release

Minimal inference-only package for the consistency-gated official MV-Adapter + ControlNet protocol. It generates six Stage1 normal predictions with different seeds, computes per-pixel angular disagreement, converts it to reliability `exp(-gamma * angular_variance)`, and gates ControlNet residuals during multi-view generation.

## Contents

- `infer.py`: single-image inference entry point
- `requirements-inference.txt`: Python runtime dependencies

No dataset, training scripts, experiment logs, evaluation code, cached predictions, or checkpoints are included.

## External code and model files

This package relies on the project's MV-Adapter/GeoDec Python modules, which are not vendored here. Make compatible checkouts importable with `PYTHONPATH`; the original server layout used `/data/xyp/GeoDec` and `/data/xyp/MV-Adapter`. The ControlNet pipeline used by this protocol is provided by the GeoDec checkout.

The following pretrained files are downloaded from Hugging Face on first run unless `--local-files-only` is set:

- Base model: `Manojb/stable-diffusion-2-1-base`
- MV-Adapter: `huanngzh/mv-adapter` (`mvadapter_i2mv_sd21.safetensors`)
- ControlNet (official Normal BAE Diffusers weights): [`thibaud/controlnet-sd21-normalbae-diffusers`](https://huggingface.co/thibaud/controlnet-sd21-normalbae-diffusers)

The trained Stage1 checkpoint is a separate, approximately 6.4 GB file and is not included. Supply a compatible checkpoint obtained from the project authors or trained/exported under the applicable project terms. Stage2 fine-tuned weights are not required; the second stage uses the official adapter and ControlNet weights.

## Install and run

Use the compatible GeoDec/MV-Adapter environment, install `requirements-inference.txt`, and set `PYTHONPATH` to the checkouts containing `mvadapter`. For example, with the original server paths:

```bash
export PYTHONPATH=/data/xyp/GeoDec:/data/xyp/MV-Adapter:$PYTHONPATH
python infer.py \
  --image path/to/object_rgba.png \
  --stage1-checkpoint /path/to/stage1_2.ckpt \
  --output outputs/example
```

A CUDA GPU is recommended. Use a square RGBA image with the object on a transparent background for the intended centering behavior. The output contains `view_00_azimuth_000.png` through `view_05_azimuth_315.png` and a six-view contact sheet `views.png`.

Defaults reproduce the reported inference configuration: 512×512, 30 diffusion steps, guidance scale 3.0, K=3 Stage1 seeds (0, 1, 2), gamma=2, base ControlNet scale 0.7, and gate range [0, 1]. Override these with command-line options as needed.

## License and publication

Check the licenses and redistribution terms of GeoDec, MV-Adapter, the pretrained model repositories, and the Stage1 checkpoint before publishing or redistributing a combined package. This directory contains only the wrapper code and dependency list; it does not grant rights to external code or model weights.

# RGMV

RGMV provides inference and training code for consistency-guided multi-view generation. The inference package generates six views from one object image using Stage 1 normal prediction, reliability-guided ControlNet conditioning, and MV-Adapter Stage 2 generation.

## Inference

See [requirements.txt](requirements.txt) for inference dependencies. Install a compatible PyTorch/CUDA build first, then run:

```bash
pip install -r requirements.txt
hf download xiaoyupeng/rgmv2-stage1 stage1_2.ckpt --local-dir checkpoints/stage1
python infer.py --image path/to/object_rgba.png --stage1-checkpoint checkpoints/stage1/stage1_2.ckpt --output outputs/object
```

The other model dependencies are downloaded from their model repositories at runtime or read from the local Hugging Face cache:

- Stable Diffusion 2.1: [Manojb/stable-diffusion-2-1-base](https://huggingface.co/Manojb/stable-diffusion-2-1-base)
- MV-Adapter: [huanngzh/mv-adapter](https://huggingface.co/huanngzh/mv-adapter)
- Normal BAE ControlNet: [thibaud/controlnet-sd21-normalbae-diffusers](https://huggingface.co/thibaud/controlnet-sd21-normalbae-diffusers)
- Stage 1 checkpoint: [xiaoyupeng/rgmv2-stage1](https://huggingface.co/xiaoyupeng/rgmv2-stage1)

Review and follow the license and access terms shown on each model card. This repository does not distribute model weights.

## Training

The Stage 1 and Stage 2 training runner, configurations, and setup instructions are in [TRAINING.md](TRAINING.md). Prepared datasets and pretrained model weights are not included.

## Source and third-party licenses

The `mvadapter/` source includes code adapted from [MV-Adapter](https://github.com/huanngzh/MV-Adapter) and its GeoDec integration. See [LICENSE-MV-Adapter](LICENSE-MV-Adapter) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

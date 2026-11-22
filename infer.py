#!/usr/bin/env python3
"""Minimal inference entry point for the RGMV2 consistency-gated protocol."""
import argparse
import gc
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from diffusers import ControlNetModel, DDPMScheduler

from mvadapter.pipelines.pipeline_mvadapter_i2mv_sd import MVAdapterI2MVSDPipeline
from mvadapter.pipelines.pipeline_mvadapter_i2mv_controlnet_sd import MVAdapterI2MVControlNetSDPipeline
from mvadapter.schedulers.scheduling_shift_snr import ShiftSNRScheduler
from mvadapter.utils.geometry import get_plucker_embeds_from_cameras_ortho
from mvadapter.utils.mesh_utils.camera import get_orthogonal_camera

BASE_MODEL = "Manojb/stable-diffusion-2-1-base"
ADAPTER = "huanngzh/mv-adapter"
ADAPTER_WEIGHT = "mvadapter_i2mv_sd21.safetensors"
CONTROLNET = "thibaud/controlnet-sd21-normalbae-diffusers"
AZIMUTHS = [0, 45, 90, 180, 270, 315]
PROMPT = "high quality"
NEGATIVE_PROMPT = "watermark, ugly, deformed, noisy, blurry, low contrast"


def preprocess(image_path, size=512):
    """Center visible RGBA pixels on the protocol's gray background."""
    image = Image.open(image_path).convert("RGBA").resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(image).copy()
    alpha = arr[..., 3] > 0
    ys, xs = np.where(alpha)
    out = np.zeros((size, size, 4), dtype=np.uint8)
    if len(ys) == 0:
        out[:] = [127, 127, 127, 255]
    else:
        crop = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        h, w = crop.shape[:2]
        top, left = (size - h) // 2, (size - w) // 2
        out[top:top + h, left:left + w] = crop
    alpha_f = out[..., 3:4].astype(np.float32) / 255.0
    rgb = out[..., :3].astype(np.float32) * alpha_f + 127.5 * (1.0 - alpha_f)
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8))


def smart_load_weights(model, state_dict):
    keys = set(model.state_dict())
    prefixes = ("system.unet.", "system.cond_encoder.", "module.", "unet.", "cond_encoder.")
    matched = {}
    for key in keys:
        if key in state_dict:
            matched[key] = state_dict[key]
        else:
            for prefix in prefixes:
                if prefix + key in state_dict:
                    matched[key] = state_dict[prefix + key]
                    break
    rate = len(matched) / max(len(keys), 1)
    if rate < 0.95:
        raise RuntimeError(f"Checkpoint matched only {rate:.1%} of model parameters")
    model.load_state_dict(matched, strict=False)
    print(f"Loaded checkpoint parameters: {rate:.1%}")


def camera_conditions(device, dtype):
    cameras = get_orthogonal_camera(
        elevation_deg=[0] * 6, distance=[1.2] * 6,
        left=-0.55, right=0.55, bottom=-0.55, top=0.55,
        azimuth_deg=[a - 90 for a in AZIMUTHS], device=device,
    )
    plucker = get_plucker_embeds_from_cameras_ortho(cameras.c2w, [1.1] * 6, 512)
    return ((plucker + 1.0) / 2.0).clamp(0, 1).to(device=device, dtype=dtype)


def load_stage1(args, device, dtype):
    pipe = MVAdapterI2MVSDPipeline.from_pretrained(
        args.base_model, torch_dtype=dtype, local_files_only=args.local_files_only
    )
    pipe.scheduler = ShiftSNRScheduler.from_scheduler(
        pipe.scheduler, shift_mode="interpolated", shift_scale=8.0,
        scheduler_class=DDPMScheduler,
    )
    pipe.init_custom_adapter(num_views=6)
    ckpt = torch.load(args.stage1_checkpoint, map_location="cpu", weights_only=False)
    state = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    smart_load_weights(pipe.unet, {k: v for k, v in state.items() if "unet" in k})
    smart_load_weights(pipe.cond_encoder, {k: v for k, v in state.items() if "cond_encoder" in k})
    pipe.to(device)
    return pipe


def load_stage2(args, device, dtype):
    controlnet = ControlNetModel.from_pretrained(
        args.controlnet, torch_dtype=dtype, local_files_only=args.local_files_only
    )
    pipe = MVAdapterI2MVControlNetSDPipeline.from_pretrained(
        args.base_model, controlnet=controlnet, torch_dtype=dtype,
        safety_checker=None, local_files_only=args.local_files_only,
    )
    pipe.scheduler = ShiftSNRScheduler.from_scheduler(
        pipe.scheduler, shift_mode="interpolated", shift_scale=8.0,
        scheduler_class=DDPMScheduler,
    )
    pipe.init_custom_adapter(num_views=6)
    pipe.load_custom_adapter(
        args.adapter, weight_name=args.adapter_weight,
        local_files_only=args.local_files_only,
    )
    pipe.to(device)
    return pipe


def reliability_from_normals(normals, gamma):
    vectors = np.stack([np.asarray(n.convert("RGB"), dtype=np.float32) for n in normals]) / 127.5 - 1.0
    vectors /= np.linalg.norm(vectors, axis=-1, keepdims=True) + 1e-8
    mean = vectors.mean(axis=0)
    mean /= np.linalg.norm(mean, axis=-1, keepdims=True) + 1e-8
    dot = np.clip((vectors * mean[None]).sum(axis=-1), -1.0, 1.0)
    angular_variance = np.arccos(dot).mean(axis=0)
    return np.exp(-gamma * angular_variance).astype(np.float32)


def gate_controlnet(pipe, reliability, base_scale, min_scale, max_scale):
    original_forward = pipe.controlnet.forward

    def gated_forward(sample, timestep, encoder_hidden_states, controlnet_cond,
                      conditioning_scale=1.0, guess_mode=False, return_dict=False, **kwargs):
        down, mid = original_forward(
            sample, timestep, encoder_hidden_states, controlnet_cond,
            conditioning_scale=1.0, guess_mode=False, return_dict=False, **kwargs,
        )
        r = F.interpolate(reliability, size=sample.shape[-2:], mode="bilinear", align_corners=False)
        if sample.shape[0] > 6:  # CFG duplicates the six view maps.
            r = torch.cat([r, r], dim=0)
        down_gated = []
        for residual in down:
            r_i = F.interpolate(r, size=residual.shape[-2:], mode="bilinear", align_corners=False)
            scale = min_scale + (max_scale - min_scale) * r_i
            down_gated.append(base_scale * scale * residual)
        r_mid = F.interpolate(r, size=mid.shape[-2:], mode="bilinear", align_corners=False)
        mid_scale = min_scale + (max_scale - min_scale) * r_mid
        return tuple(down_gated), base_scale * mid_scale * mid

    pipe.controlnet.forward = gated_forward
    return original_forward


def main():
    parser = argparse.ArgumentParser(description="Six-view consistency-gated inference")
    parser.add_argument("--image", required=True, help="RGBA object image; transparent background recommended")
    parser.add_argument("--stage1-checkpoint", required=True, help="Path to trained Stage1 checkpoint")
    parser.add_argument("--output", default="outputs/inference")
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--adapter", default=ADAPTER)
    parser.add_argument("--adapter-weight", default=ADAPTER_WEIGHT)
    parser.add_argument("--controlnet", default=CONTROLNET)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42, help="Seed for final generation")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="Stage1 seeds for reliability; at least 2")
    parser.add_argument("--gamma", type=float, default=2.0)
    parser.add_argument("--base-scale", type=float, default=0.7)
    parser.add_argument("--min-scale", type=float, default=0.0)
    parser.add_argument("--max-scale", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--local-files-only", action="store_true", help="Do not download model files")
    args = parser.parse_args()
    if len(args.seeds) < 2:
        parser.error("--seeds requires at least two seeds")
    if not 0 <= args.min_scale <= args.max_scale:
        parser.error("require 0 <= --min-scale <= --max-scale")

    device = torch.device(args.device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    ref = preprocess(args.image)
    ref.save(output / "input_processed.png")
    conditions = camera_conditions(device, dtype)

    print("Generating multi-seed Stage1 normals...")
    stage1 = load_stage1(args, device, dtype)
    normals_by_seed = []
    for seed in args.seeds:
        generator = torch.Generator(device=device).manual_seed(seed)
        normals = stage1(
            prompt=PROMPT, height=512, width=512, num_inference_steps=args.steps,
            guidance_scale=3.0, num_images_per_prompt=6,
            control_image=conditions, reference_image=ref, reference_conditioning_scale=1.0,
            negative_prompt=NEGATIVE_PROMPT, generator=generator,
        ).images
        normals_by_seed.append(normals)
    del stage1
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    normals = normals_by_seed[0]
    reliability = torch.from_numpy(np.stack([
        reliability_from_normals([seed_normals[i] for seed_normals in normals_by_seed], args.gamma)
        for i in range(6)
    ])).unsqueeze(1).to(device=device, dtype=dtype)
    del normals_by_seed

    print("Running official MV-Adapter + ControlNet with consistency gate...")
    pipe = load_stage2(args, device, dtype)
    original_forward = gate_controlnet(pipe, reliability, args.base_scale, args.min_scale, args.max_scale)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    try:
        images = pipe(
            prompt=PROMPT, height=512, width=512, num_inference_steps=args.steps,
            guidance_scale=3.0, num_images_per_prompt=6,
            control_image=conditions, reference_image=ref,
            normal_maps=[n.convert("RGB") for n in normals], controlnet_conditioning_scale=1.0,
            negative_prompt=NEGATIVE_PROMPT, generator=generator,
        ).images
    finally:
        pipe.controlnet.forward = original_forward

    grid = Image.new("RGB", (512 * 6, 512), "white")
    for i, image in enumerate(images):
        image.save(output / f"view_{i:02d}_azimuth_{AZIMUTHS[i]:03d}.png")
        grid.paste(image.convert("RGB").resize((512, 512)), (512 * i, 0))
    grid.save(output / "views.png")
    print(f"Saved six views and contact sheet to {output.resolve()}")


if __name__ == "__main__":
    main()

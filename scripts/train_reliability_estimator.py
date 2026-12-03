#!/usr/bin/env python3
"""Train learned reliability estimator.

Inputs from cached data: pred_normal + ref_image + gradient → oracle reliability label.
Loss: L1 on foreground mask + TV regularization + optional BCE.

Usage:
  python scripts/train_reliability_estimator.py \
    --cache_dir outputs/rgmv2_learned_reliability/cache \
    --epochs 20 --batch_size 8 --lr 1e-4 --beta 2 \
    --output_dir outputs/rgmv2_learned_reliability/train
"""

import argparse, json, os, sys, csv, numpy as np, torch, torch.nn as nn
from pathlib import Path
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgmv.reliability.learned_estimator import LearnedReliabilityEstimator, compute_normal_gradient

VIEW_ORDER = ["0000", "0004", "0001", "0002", "0003", "0005"]


class ReliabilityDataset(Dataset):
    def __init__(self, cache_dir, split="train", resolution=256):
        self.samples = []
        split_dir = os.path.join(cache_dir, split)
        if not os.path.isdir(split_dir): return
        for oid in sorted(os.listdir(split_dir)):
            sample_dir = os.path.join(split_dir, oid)
            meta_path = os.path.join(sample_dir, "metadata.json")
            if not os.path.exists(meta_path): continue
            self.samples.append(sample_dir)
        self.resolution = resolution

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        sample_dir = self.samples[idx]
        # Load ALL 6 views
        pred_normals = []
        oracle_rels = []
        fg_masks = []
        for vi in range(6):
            pn = np.array(Image.open(os.path.join(sample_dir, f"pred_normal_{vi:04d}.png"))).astype(np.float32)
            pn = pn.transpose(2, 0, 1) / 127.5 - 1.0  # (3, H, W) in [-1, 1]
            pred_normals.append(torch.from_numpy(pn))

            or_path = os.path.join(sample_dir, f"oracle_reliability_{vi:04d}.npy")
            oracle_r = np.load(or_path)  # (H, W)
            oracle_rels.append(torch.from_numpy(oracle_r).unsqueeze(0))  # (1, H, W)

            fg_path = os.path.join(sample_dir, f"foreground_mask_{vi:04d}.npy")
            fg = np.load(fg_path)  # (H, W) bool
            fg_masks.append(torch.from_numpy(fg).unsqueeze(0))  # (1, H, W)

        # Reference image (shared across views)
        ref = np.array(Image.open(os.path.join(sample_dir, "ref_image.png"))).astype(np.float32)
        ref = ref.transpose(2, 0, 1) / 127.5 - 1.0  # (3, H, W) in [-1, 1]
        ref_t = torch.from_numpy(ref)

        # Resize to target resolution
        R = self.resolution
        pred_normals = [F.interpolate(pn.unsqueeze(0), size=(R, R), mode="bilinear", align_corners=False).squeeze(0) for pn in pred_normals]
        oracle_rels = [F.interpolate(or_r.unsqueeze(0), size=(R, R), mode="bilinear", align_corners=False).squeeze(0) for or_r in oracle_rels]
        fg_masks = [F.interpolate(fg.unsqueeze(0).float(), size=(R, R), mode="nearest").squeeze(0).bool() for fg in fg_masks]
        ref_t = F.interpolate(ref_t.unsqueeze(0), size=(R, R), mode="bilinear", align_corners=False).squeeze(0)

        return {
            "pred_normals": torch.stack(pred_normals),  # (6, 3, R, R)
            "oracle_rels": torch.stack(oracle_rels),    # (6, 1, R, R)
            "fg_masks": torch.stack(fg_masks),          # (6, 1, R, R)
            "ref_image": ref_t,                         # (3, R, R)
        }


def reliability_loss(pred_rel, oracle_rel, fg_mask, tv_weight=0.01):
    """L1 on foreground + TV regularization."""
    fg = fg_mask.float()
    l1 = (torch.abs(pred_rel - oracle_rel) * fg).sum() / (fg.sum() + 1e-8)
    # TV loss
    tv_x = torch.abs(pred_rel[:, :, :, 1:] - pred_rel[:, :, :, :-1]).mean()
    tv_y = torch.abs(pred_rel[:, :, 1:, :] - pred_rel[:, :, :-1, :]).mean()
    return l1 + tv_weight * (tv_x + tv_y), {"l1": l1.item(), "tv_x": tv_x.item(), "tv_y": tv_y.item()}


def compute_metrics(pred_rel, oracle_rel, fg_mask, error_threshold_deg=22.5):
    """Compute reliability quality metrics."""
    fg = fg_mask.flatten().bool()
    p = pred_rel.flatten()[fg].detach().cpu().numpy()
    o = oracle_rel.flatten()[fg].detach().cpu().numpy()
    if len(p) < 4: return {}
    corr = np.corrcoef(p, o)[0, 1] if len(p) > 1 else float("nan")
    # Binary: high error = positive
    threshold = np.exp(-2.0 * error_threshold_deg * np.pi / 180.0)
    labels = (o < threshold).astype(int)
    try:
        from sklearn.metrics import roc_auc_score
        auroc = roc_auc_score(labels, p) if len(np.unique(labels)) > 1 else float("nan")
        auroc = float(auroc) if not np.isnan(auroc) else float("nan")
    except: auroc = float("nan")
    return {"pearson_corr": float(corr), "auroc": auroc}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=str, default="outputs/rgmv2_learned_reliability/cache")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--tv_weight", type=float, default=0.01)
    parser.add_argument("--output_dir", type=str, default="outputs/rgmv2_learned_reliability/train")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = args.device

    train_ds = ReliabilityDataset(args.cache_dir, "train", args.resolution)
    val_ds = ReliabilityDataset(args.cache_dir, "val", args.resolution)
    print(f"Train: {len(train_ds)} samples, Val: {len(val_ds)} samples")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = LearnedReliabilityEstimator(in_channels=7, base_channels=64).to(device)
    print(f"Model: {model.get_trainable_param_count():,} params")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    train_log, val_log = [], []
    best_auroc = 0.0; best_path = os.path.join(args.output_dir, "best_reliability_estimator.pt")

    for epoch in range(args.epochs):
        model.train()
        total_loss, total_l1 = 0.0, 0.0
        for batch in train_loader:
            pn = batch["pred_normals"].to(device)        # (B, 6, 3, R, R)
            oracle = batch["oracle_rels"].to(device)     # (B, 6, 1, R, R)
            fg = batch["fg_masks"].to(device)            # (B, 6, 1, R, R)
            ref = batch["ref_image"].to(device)          # (B, 3, R, R)

            B, V = pn.shape[:2]
            pn_flat = pn.view(B * V, 3, args.resolution, args.resolution)
            ref_rep = ref.unsqueeze(1).expand(-1, V, -1, -1, -1).reshape(B * V, 3, args.resolution, args.resolution)
            oracle_flat = oracle.view(B * V, 1, args.resolution, args.resolution)
            fg_flat = fg.view(B * V, 1, args.resolution, args.resolution)

            grad = compute_normal_gradient(pn_flat)
            pred = model(pn_flat, ref_rep, grad)
            loss, loss_parts = reliability_loss(pred, oracle_flat, fg_flat, args.tv_weight)

            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total_loss += loss.item(); total_l1 += loss_parts["l1"]

        scheduler.step()
        train_log.append({"epoch": epoch, "loss": total_loss / len(train_loader), "l1": total_l1 / len(train_loader)})

        # Validation
        model.eval()
        val_metrics = {"pearson_corr": [], "auroc": []}
        with torch.no_grad():
            for batch in val_loader:
                pn = batch["pred_normals"].to(device)
                oracle = batch["oracle_rels"].to(device)
                fg = batch["fg_masks"].to(device)
                ref = batch["ref_image"].to(device)
                B, V = pn.shape[:2]
                pn_flat = pn.view(B * V, 3, args.resolution, args.resolution)
                ref_rep = ref.unsqueeze(1).expand(-1, V, -1, -1, -1).reshape(B * V, 3, args.resolution, args.resolution)
                oracle_flat = oracle.view(B * V, 1, args.resolution, args.resolution)
                fg_flat = fg.view(B * V, 1, args.resolution, args.resolution)

                grad = compute_normal_gradient(pn_flat)
                pred = model(pn_flat, ref_rep, grad)
                metrics = compute_metrics(pred, oracle_flat, fg_flat)
                for k in val_metrics: val_metrics[k].append(metrics.get(k, float("nan")))
        val_row = {"epoch": epoch, "auroc": float(np.nanmean(val_metrics["auroc"])),
                   "pearson_corr": float(np.nanmean(val_metrics["pearson_corr"]))}
        val_log.append(val_row)
        print(f"Epoch {epoch:2d}: loss={train_log[-1]['loss']:.4f}, l1={train_log[-1]['l1']:.4f}, val_auroc={val_row['auroc']:.4f}, val_corr={val_row['pearson_corr']:.4f}")

        if val_row["auroc"] > best_auroc:
            best_auroc = val_row["auroc"]
            torch.save(model.state_dict(), best_path)
            print(f"  → saved best (auroc={best_auroc:.4f})")

    # Save logs
    with open(os.path.join(args.output_dir, "train_log.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=train_log[0].keys()); w.writeheader(); w.writerows(train_log)
    with open(os.path.join(args.output_dir, "val_metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=val_log[0].keys()); w.writeheader(); w.writerows(val_log)
    print(f"\nBest val AUROC: {best_auroc:.4f} → {best_path}")


if __name__ == "__main__":
    main()

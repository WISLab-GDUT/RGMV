#!/usr/bin/env python3
"""Train learned reliability estimator v2 — with improved label normalization.

Key changes from v1:
  - R_oracle = 1 - normalize(AE, max=90deg)  (linearized, well-distributed)
  - BCE loss for binary reliable class (error < 22.5°)
  - Weighted L1 + BCE + TV
"""

import argparse, json, os, sys, csv, numpy as np, torch, torch.nn as nn
from pathlib import Path
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgmv.reliability.learned_estimator import LearnedReliabilityEstimator, compute_normal_gradient


class ReliabilityDatasetV2(Dataset):
    def __init__(self, cache_dir, split="train", resolution=256, beta=2.0):
        self.samples = []
        split_dir = os.path.join(cache_dir, split)
        if not os.path.isdir(split_dir): return
        for oid in sorted(os.listdir(split_dir)):
            sample_dir = os.path.join(split_dir, oid)
            meta_path = os.path.join(sample_dir, "metadata.json")
            if not os.path.exists(meta_path): continue
            self.samples.append(sample_dir)
        self.resolution = resolution
        self.beta = beta

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        sample_dir = self.samples[idx]
        pred_normals, oracle_rels, reliable_binaries, fg_masks = [], [], [], []
        for vi in range(6):
            pn = np.array(Image.open(os.path.join(sample_dir, f"pred_normal_{vi:04d}.png"))).astype(np.float32)
            pn = pn.transpose(2, 0, 1) / 127.5 - 1.0
            pred_normals.append(torch.from_numpy(pn))

            ae = np.load(os.path.join(sample_dir, f"normal_error_{vi:04d}.npy"))  # radians
            # Normalize: R = 1 - min(AE, 90deg) / 90deg
            ae_deg = np.degrees(ae).clip(0, 90)
            oracle_r = 1.0 - ae_deg / 90.0  # [0, 1], linear
            oracle_rels.append(torch.from_numpy(oracle_r).unsqueeze(0))

            # Binary reliable: AE < 22.5°
            reliable = (ae_deg < 22.5).astype(np.float32)
            reliable_binaries.append(torch.from_numpy(reliable).unsqueeze(0))

            fg = np.load(os.path.join(sample_dir, f"foreground_mask_{vi:04d}.npy"))
            fg_masks.append(torch.from_numpy(fg).unsqueeze(0))

        ref = np.array(Image.open(os.path.join(sample_dir, "ref_image.png"))).astype(np.float32)
        ref = ref.transpose(2, 0, 1) / 127.5 - 1.0
        ref_t = torch.from_numpy(ref)

        R = self.resolution
        pred_normals = [F.interpolate(pn.unsqueeze(0), size=(R, R), mode="bilinear", align_corners=False).squeeze(0) for pn in pred_normals]
        oracle_rels = [F.interpolate(r.unsqueeze(0), size=(R, R), mode="bilinear", align_corners=False).squeeze(0) for r in oracle_rels]
        reliable_binaries = [F.interpolate(r.unsqueeze(0), size=(R, R), mode="nearest").squeeze(0) for r in reliable_binaries]
        fg_masks = [F.interpolate(fg.unsqueeze(0).float(), size=(R, R), mode="nearest").squeeze(0).bool() for fg in fg_masks]
        ref_t = F.interpolate(ref_t.unsqueeze(0), size=(R, R), mode="bilinear", align_corners=False).squeeze(0)

        return {
            "pred_normals": torch.stack(pred_normals),
            "oracle_rels": torch.stack(oracle_rels),
            "reliable_binaries": torch.stack(reliable_binaries),
            "fg_masks": torch.stack(fg_masks),
            "ref_image": ref_t,
        }


def loss_v2(pred_rel, oracle_rel, reliable_binary, fg_mask, tv_weight=0.01, bce_weight=0.5):
    fg = fg_mask.float()
    l1 = (torch.abs(pred_rel - oracle_rel) * fg).sum() / (fg.sum() + 1e-8)
    bce = F.binary_cross_entropy(pred_rel, reliable_binary, weight=fg, reduction="sum") / (fg.sum() + 1e-8)
    tv_x = torch.abs(pred_rel[:, :, :, 1:] - pred_rel[:, :, :, :-1]).mean()
    tv_y = torch.abs(pred_rel[:, :, 1:, :] - pred_rel[:, :, :-1, :]).mean()
    return l1 + bce_weight * bce + tv_weight * (tv_x + tv_y), {"l1": l1.item(), "bce": bce.item()}


def compute_metrics_v2(pred_rel, oracle_rel, fg_mask, ae_err_mask=None):
    fg = fg_mask.flatten().bool()
    p = pred_rel.flatten()[fg].detach().cpu().numpy()
    o = oracle_rel.flatten()[fg].detach().cpu().numpy()
    if len(p) < 4: return {"auroc": float("nan"), "pearson": float("nan")}
    # AUROC: low oracle = unreliable (positive class = high error = low R_oracle)
    labels = (o < 0.5).astype(int)  # unreliable if R < 0.5
    if len(np.unique(labels)) < 2: return {"auroc": float("nan"), "pearson": float("nan")}
    from sklearn.metrics import roc_auc_score
    auroc = float(roc_auc_score(labels, 1.0 - p))
    pearson = float(np.corrcoef(p, o)[0, 1])
    return {"auroc": auroc, "pearson": pearson}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=str, default="outputs/rgmv2_learned_reliability/cache")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--tv_weight", type=float, default=0.01)
    parser.add_argument("--bce_weight", type=float, default=0.5)
    parser.add_argument("--output_dir", type=str, default="outputs/rgmv2_learned_reliability/train_v2")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = args.device

    train_ds = ReliabilityDatasetV2(args.cache_dir, "train", args.resolution, args.beta)
    val_ds = ReliabilityDatasetV2(args.cache_dir, "val", args.resolution, args.beta)
    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")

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
        total_loss, total_l1, total_bce = 0.0, 0.0, 0.0
        for batch in train_loader:
            pn = batch["pred_normals"].to(device)
            oracle = batch["oracle_rels"].to(device)
            reliable = batch["reliable_binaries"].to(device)
            fg = batch["fg_masks"].to(device)
            ref = batch["ref_image"].to(device)

            B, V = pn.shape[:2]; R = args.resolution
            pn_flat = pn.view(B*V, 3, R, R)
            ref_rep = ref.unsqueeze(1).expand(-1, V, -1, -1, -1).reshape(B*V, 3, R, R)
            oracle_flat = oracle.view(B*V, 1, R, R)
            reliable_flat = reliable.view(B*V, 1, R, R)
            fg_flat = fg.view(B*V, 1, R, R)

            grad = compute_normal_gradient(pn_flat)
            pred = model(pn_flat, ref_rep, grad)
            loss, parts = loss_v2(pred, oracle_flat, reliable_flat, fg_flat, args.tv_weight, args.bce_weight)

            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total_loss += loss.item(); total_l1 += parts["l1"]; total_bce += parts["bce"]

        scheduler.step()
        n_batches = len(train_loader)
        train_log.append({"epoch": epoch, "loss": total_loss/n_batches, "l1": total_l1/n_batches, "bce": total_bce/n_batches})

        model.eval()
        val_metrics = {"auroc": [], "pearson": []}
        with torch.no_grad():
            for batch in val_loader:
                pn = batch["pred_normals"].to(device)
                oracle = batch["oracle_rels"].to(device)
                fg = batch["fg_masks"].to(device)
                ref = batch["ref_image"].to(device)
                B, V = pn.shape[:2]; R = args.resolution
                pn_flat = pn.view(B*V, 3, R, R)
                ref_rep = ref.unsqueeze(1).expand(-1, V, -1, -1, -1).reshape(B*V, 3, R, R)
                oracle_flat = oracle.view(B*V, 1, R, R)
                fg_flat = fg.view(B*V, 1, R, R)
                grad = compute_normal_gradient(pn_flat)
                pred = model(pn_flat, ref_rep, grad)
                m = compute_metrics_v2(pred, oracle_flat, fg_flat)
                for k in val_metrics: val_metrics[k].append(m.get(k, float("nan")))

        val_row = {"epoch": epoch, "auroc": float(np.nanmean(val_metrics["auroc"])),
                   "pearson": float(np.nanmean(val_metrics["pearson"]))}
        val_log.append(val_row)
        print(f"Epoch {epoch:2d}: loss={train_log[-1]['loss']:.4f} l1={train_log[-1]['l1']:.4f} val_auroc={val_row['auroc']:.4f} val_pearson={val_row['pearson']:.4f}")

        if val_row["auroc"] > best_auroc:
            best_auroc = val_row["auroc"]
            torch.save(model.state_dict(), best_path)
            print(f"  → best (auroc={best_auroc:.4f})")

    with open(os.path.join(args.output_dir, "train_log.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=train_log[0].keys()); w.writeheader(); w.writerows(train_log)
    with open(os.path.join(args.output_dir, "val_metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=val_log[0].keys()); w.writeheader(); w.writerows(val_log)
    print(f"\nBest val AUROC: {best_auroc:.4f} → {best_path}")


if __name__ == "__main__":
    main()

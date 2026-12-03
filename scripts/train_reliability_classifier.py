#!/usr/bin/env python3
"""Train learned reliability classifier (rescue R1).

Replaces L1 regression with focal-BCE + pairwise ranking loss.
Labels: positive (err<45° or R>0.3), negative (err>75° or R<0.05), ignore (middle).
Class-balanced per-view pixel sampling.

Usage:
  python scripts/train_reliability_classifier.py \
    --cache_dir outputs/rgmv2_learned_reliability/cache_smoke \
    --epochs 10 --batch_size 4 --lr 1e-4 \
    --output_dir outputs/rgmv2_learned_reliability/train_classifier_smoke
"""

import argparse, json, os, sys, csv, numpy as np, torch, torch.nn as nn
from pathlib import Path
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rgmv.reliability.learned_estimator import LearnedReliabilityEstimator, compute_normal_gradient

VIEW_ORDER = ["0000", "0004", "0001", "0002", "0003", "0005"]


def make_binary_labels(err_deg, oracle_r, pos_err=45.0, pos_r=0.3, neg_err=75.0, neg_r=0.05):
    """Construct ternary labels from error and oracle reliability.

    Returns: labels (H,W) with 1=positive, 0=negative, -1=ignore
    """
    positive = (err_deg < pos_err) | (oracle_r > pos_r)
    negative = (err_deg > neg_err) | (oracle_r < neg_r)
    labels = np.full_like(err_deg, -1, dtype=np.int8)  # ignore default
    labels[positive] = 1
    labels[negative] = 0
    # If a pixel satisfies both criteria (shouldn't happen normally), resolve: positive takes priority
    ambiguous = positive & negative
    if ambiguous.any():
        # For ambiguous pixels: use error alone as tiebreaker
        labels[ambiguous] = (err_deg[ambiguous] < pos_err).astype(np.int8)
    return labels


class ClassifierReliabilityDataset(Dataset):
    """Dataset with class-balanced pixel sampling for reliability classification."""

    def __init__(self, cache_dir, split="train", resolution=256,
                 samples_per_view=4096, pos_err=45.0, pos_r=0.3,
                 neg_err=75.0, neg_r=0.05):
        self.samples = []
        self.resolution = resolution
        self.samples_per_view = samples_per_view
        self.pos_err = pos_err
        self.pos_r = pos_r
        self.neg_err = neg_err
        self.neg_r = neg_r

        split_dir = os.path.join(cache_dir, split)
        if not os.path.isdir(split_dir):
            return
        for oid in sorted(os.listdir(split_dir)):
            sample_dir = os.path.join(split_dir, oid)
            meta_path = os.path.join(sample_dir, "metadata.json")
            if not os.path.exists(meta_path):
                continue
            self.samples.append(sample_dir)

    def __len__(self):
        return len(self.samples) * 6  # 6 views per sample

    def _load_and_sample(self, sample_dir, vi):
        """Load a single view and return class-balanced pixel samples."""
        # Load pred normal (512) then resize to resolution
        pn = np.array(Image.open(os.path.join(sample_dir, f"pred_normal_{vi:04d}.png"))).astype(np.float32)
        pn = pn.transpose(2, 0, 1) / 127.5 - 1.0  # (3, 512, 512) in [-1, 1]
        pn_t = torch.from_numpy(pn).unsqueeze(0)
        pn_t = F.interpolate(pn_t, size=(self.resolution, self.resolution), mode="bilinear", align_corners=False).squeeze(0)

        # Load reference (shared across views, 512)
        ref = np.array(Image.open(os.path.join(sample_dir, "ref_image.png"))).astype(np.float32)
        ref = ref.transpose(2, 0, 1) / 127.5 - 1.0
        ref_t = torch.from_numpy(ref).unsqueeze(0)
        ref_t = F.interpolate(ref_t, size=(self.resolution, self.resolution), mode="bilinear", align_corners=False).squeeze(0)

        # Load normal error (original resolution, need resize)
        err = np.load(os.path.join(sample_dir, f"normal_error_{vi:04d}.npy"))  # (H, W) radians
        err_t = torch.from_numpy(err).unsqueeze(0).unsqueeze(0).float()
        err_t = F.interpolate(err_t, size=(self.resolution, self.resolution), mode="bilinear", align_corners=False).squeeze(0).squeeze(0)
        err_deg = torch.rad2deg(err_t).numpy()

        # Load oracle reliability
        rel = np.load(os.path.join(sample_dir, f"oracle_reliability_{vi:04d}.npy"))
        rel_t = torch.from_numpy(rel).unsqueeze(0).unsqueeze(0).float()
        rel_t = F.interpolate(rel_t, size=(self.resolution, self.resolution), mode="bilinear", align_corners=False).squeeze(0).squeeze(0).numpy()

        # Load foreground mask (nearest neighbor interpolation for binary)
        fg = np.load(os.path.join(sample_dir, f"foreground_mask_{vi:04d}.npy"))
        fg_t = torch.from_numpy(fg).unsqueeze(0).unsqueeze(0).float()
        fg_t = F.interpolate(fg_t, size=(self.resolution, self.resolution), mode="nearest").squeeze(0).squeeze(0).bool().numpy()

        # Build labels on FG only
        labels = np.full((self.resolution, self.resolution), -1, dtype=np.int8)
        if fg_t.any():
            labels_binary = make_binary_labels(err_deg, rel_t, self.pos_err, self.pos_r, self.neg_err, self.neg_r)
            labels[fg_t] = labels_binary[fg_t]

        # Class-balanced sampling
        pos_mask = labels == 1
        neg_mask = labels == 0
        pos_idx = np.where(pos_mask)
        neg_idx = np.where(neg_mask)

        n_pos = len(pos_idx[0])
        n_neg = len(neg_idx[0])

        # Sample from each class (up to samples_per_view each, or minimum if too few)
        n_sample = min(self.samples_per_view // 2, n_pos, n_neg, 1)
        if n_sample < 1:
            # Fallback: take whatever is available
            n_sample = min(1, n_pos, n_neg)

        sampled_pixels = {}
        for class_name, mask, n_total in [("pos", pos_mask, n_pos), ("neg", neg_mask, n_neg)]:
            idx = np.where(mask)
            if n_total >= n_sample:
                choice = np.random.choice(n_total, n_sample, replace=False)
            else:
                choice = np.random.choice(n_total, n_sample, replace=True)
            sampled_pixels[class_name] = (idx[0][choice], idx[1][choice])

        return {
            "pred_normal": pn_t,          # (3, R, R)
            "ref_image": ref_t,           # (3, R, R)
            "gt_normal": None,            # not used
            "labels": labels,             # (R, R) int8: 1=pos, 0=neg, -1=ignore
            "pos_pixels": sampled_pixels["pos"],
            "neg_pixels": sampled_pixels["neg"],
            "n_pos_sample": len(sampled_pixels["pos"][0]),
            "n_neg_sample": len(sampled_pixels["neg"][0]),
        }

    def __getitem__(self, idx):
        sample_idx = idx // 6
        view_idx = idx % 6
        sample_dir = self.samples[sample_idx]
        return self._load_and_sample(sample_dir, view_idx)


def focal_bce_loss(pred_scores, labels, gamma=2.0):
    """Focal BCE loss for class-balanced training.

    pred_scores: (N,) sigmoid outputs in [0,1]
    labels: (N,) 0 or 1
    """
    bce = F.binary_cross_entropy(pred_scores, labels.float(), reduction="none")
    pt = torch.where(labels == 1, pred_scores, 1 - pred_scores)
    focal_weight = (1 - pt) ** gamma
    return (focal_weight * bce).mean()


def pairwise_ranking_loss(pos_scores, neg_scores, margin=0.1):
    """Pairwise ranking: score(pos) > score(neg) + margin.

    pos_scores: (N,) scores for positive pixels
    neg_scores: (N,) scores for negative pixels
    """
    diff = pos_scores - neg_scores
    loss = F.relu(margin - diff).mean()
    return loss


def tv_loss(x):
    """Total variation regularization."""
    tv_x = torch.abs(x[:, :, :, 1:] - x[:, :, :, :-1]).mean()
    tv_y = torch.abs(x[:, :, 1:, :] - x[:, :, :-1, :]).mean()
    return tv_x + tv_y


def compute_metrics_at_threshold(pred_scores, labels):
    """Compute AUROC given per-pixel scores and binary labels.

    pred_scores: (N,) scores in [0,1]
    labels: (N,) 0 or 1
    """
    from sklearn.metrics import roc_auc_score, average_precision_score
    p = pred_scores.flatten().detach().cpu().numpy()
    l = labels.flatten().cpu().numpy()
    if len(np.unique(l)) < 2 or len(l) < 4:
        return {"auroc": float("nan"), "auprc": float("nan")}
    try:
        auroc = float(roc_auc_score(l, p))
        auprc = float(average_precision_score(l, p))
    except:
        auroc = float("nan")
        auprc = float("nan")
    return {"auroc": auroc, "auprc": auprc}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_dir", type=str, default="outputs/rgmv2_learned_reliability/cache_smoke")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--samples_per_view", type=int, default=4096, help="total sampled pixels per view (half pos, half neg)")
    parser.add_argument("--focal_gamma", type=float, default=2.0)
    parser.add_argument("--ranking_margin", type=float, default=0.1)
    parser.add_argument("--ranking_weight", type=float, default=0.1)
    parser.add_argument("--tv_weight", type=float, default=0.01)
    parser.add_argument("--output_dir", type=str, default="outputs/rgmv2_learned_reliability/train_classifier_smoke")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = args.device

    train_ds = ClassifierReliabilityDataset(args.cache_dir, "train", args.resolution, args.samples_per_view)
    val_ds = ClassifierReliabilityDataset(args.cache_dir, "val", args.resolution, args.samples_per_view)
    print(f"Train: {len(train_ds)} views, Val: {len(val_ds)} views")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0,
                              collate_fn=lambda batch: batch)  # list of dicts
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0,
                            collate_fn=lambda batch: batch)

    model = LearnedReliabilityEstimator(in_channels=7, base_channels=64).to(device)
    print(f"Model: {model.get_trainable_param_count():,} params")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    train_log, val_log = [], []
    best_auroc = 0.0
    best_path = os.path.join(args.output_dir, "best_reliability_classifier.pt")

    for epoch in range(args.epochs):
        # --- Training ---
        model.train()
        total_focal, total_ranking, total_tv = 0.0, 0.0, 0.0
        n_batches = 0

        for batch in train_loader:
            all_pos_scores = []
            all_neg_scores = []

            for item in batch:
                pn = item["pred_normal"].unsqueeze(0).to(device)       # (1, 3, R, R)
                ref = item["ref_image"].unsqueeze(0).to(device)        # (1, 3, R, R)

                grad = compute_normal_gradient(pn)
                score_map = model(pn, ref, grad)                       # (1, 1, R, R)

                # Extract sampled pixels
                pos_y, pos_x = item["pos_pixels"]
                neg_y, neg_x = item["neg_pixels"]

                if len(pos_y) == 0 or len(neg_y) == 0:
                    continue

                pos_scores = score_map[0, 0, pos_y, pos_x]
                neg_scores = score_map[0, 0, neg_y, neg_x]

                all_pos_scores.append(pos_scores)
                all_neg_scores.append(neg_scores)

            if len(all_pos_scores) == 0:
                continue

            pos_scores = torch.cat(all_pos_scores)  # (N,)
            neg_scores = torch.cat(all_neg_scores)  # (N,)
            all_scores = torch.cat([pos_scores, neg_scores])
            all_labels = torch.cat([torch.ones_like(pos_scores), torch.zeros_like(neg_scores)])

            # Losses
            foc = focal_bce_loss(all_scores, all_labels, args.focal_gamma)
            rank = pairwise_ranking_loss(pos_scores, neg_scores, args.ranking_margin)
            tv = 0.0  # TV on full score maps not practical with sampled pixels

            loss = foc + args.ranking_weight * rank

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_focal += foc.item()
            total_ranking += rank.item() if isinstance(rank, torch.Tensor) else rank
            n_batches += 1

        scheduler.step()

        avg_focal = total_focal / max(n_batches, 1)
        avg_ranking = total_ranking / max(n_batches, 1)
        train_log.append({"epoch": epoch, "focal_loss": avg_focal, "ranking_loss": avg_ranking})

        # --- Validation ---
        model.eval()
        all_val_pos, all_val_neg = [], []
        val_score_hist = []

        with torch.no_grad():
            for batch in val_loader:
                for item in batch:
                    pn = item["pred_normal"].unsqueeze(0).to(device)
                    ref = item["ref_image"].unsqueeze(0).to(device)
                    grad = compute_normal_gradient(pn)
                    score_map = model(pn, ref, grad)

                    pos_y, pos_x = item["pos_pixels"]
                    neg_y, neg_x = item["neg_pixels"]

                    if len(pos_y) > 0:
                        all_val_pos.append(score_map[0, 0, pos_y, pos_x].cpu())
                    if len(neg_y) > 0:
                        all_val_neg.append(score_map[0, 0, neg_y, neg_x].cpu())

                    # Full score map histogram (FG only)
                    labels = item["labels"]
                    fg_mask = labels != -1
                    if fg_mask.any():
                        val_score_hist.append(score_map[0, 0][fg_mask].cpu())

        if len(all_val_pos) > 0 and len(all_val_neg) > 0:
            val_pos = torch.cat(all_val_pos).numpy()
            val_neg = torch.cat(all_val_neg).numpy()
            val_all = np.concatenate([val_pos, val_neg])
            val_labels = np.concatenate([np.ones_like(val_pos), np.zeros_like(val_neg)])

            metrics = compute_metrics_at_threshold(torch.from_numpy(val_all), torch.from_numpy(val_labels))
            val_auroc = metrics.get("auroc", float("nan"))
            val_auprc = metrics.get("auprc", float("nan"))

            # Pearson/Spearman on scores vs binary labels
            from scipy.stats import pearsonr, spearmanr
            pearson, _ = pearsonr(val_all, val_labels)
            spearman, _ = spearmanr(val_all, val_labels)
        else:
            val_auroc = float("nan")
            val_auprc = float("nan")
            pearson = float("nan")
            spearman = float("nan")

        val_row = {
            "epoch": epoch,
            "auroc": val_auroc,
            "auprc": val_auprc,
            "pearson_corr": float(pearson) if not np.isnan(pearson) else float("nan"),
            "spearman_corr": float(spearman) if not np.isnan(spearman) else float("nan"),
            "pos_score_mean": float(val_pos.mean()) if len(all_val_pos) > 0 else float("nan"),
            "neg_score_mean": float(val_neg.mean()) if len(all_val_neg) > 0 else float("nan"),
        }
        val_log.append(val_row)

        print(f"Epoch {epoch:2d}: focal={avg_focal:.4f} ranking={avg_ranking:.4f} "
              f"val_auroc={val_auroc:.4f} val_auprc={val_auprc:.4f} "
              f"pearson={pearson:.4f} "
              f"pos_mean={val_row['pos_score_mean']:.4f} neg_mean={val_row['neg_score_mean']:.4f}")

        if val_auroc > best_auroc and not np.isnan(val_auroc):
            best_auroc = val_auroc
            torch.save(model.state_dict(), best_path)
            print(f"  → saved best (auroc={best_auroc:.4f})")

    # Save logs
    with open(os.path.join(args.output_dir, "train_log.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=train_log[0].keys())
        w.writeheader()
        w.writerows(train_log)
    with open(os.path.join(args.output_dir, "val_metrics.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=val_log[0].keys())
        w.writeheader()
        w.writerows(val_log)
    print(f"\nBest val AUROC: {best_auroc:.4f} → {best_path}")


if __name__ == "__main__":
    main()

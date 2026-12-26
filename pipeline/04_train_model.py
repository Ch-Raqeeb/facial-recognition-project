"""
Step 4 (Part B3 & B4): Train the Siamese CNN with triplet loss and save the checkpoint.

Example usage:
  python pipeline/04_train_model.py --mining semi --epochs 25 --emb-size 64 --margin 0.3
  python pipeline/04_train_model.py --mining hard --epochs 25 --emb-size 64 --margin 0.3
  python pipeline/04_train_model.py --mining easy --epochs 25 --emb-size 64 --margin 0.3

What gets saved:
  1. saved_models/siamese_<mining>.pt   (weights + config + preprocessing + val threshold)
  2. outputs/history_<mining>.json      (per-epoch metrics for comparison plots)
  3. outputs/training_<mining>.png      (loss curves, accuracy/AUC curves, distance gap)
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from face_utils import (
    CROPPED_DIR,
    IMAGE_SIZE,
    MODELS_DIR,
    NORM_MEAN,
    NORM_STD,
    OUTPUTS_DIR,
    get_device,
)
from siamese_net import SiameseTripletNet, count_parameters
from triplet_data import LFWTripletDataset
from triplet_loss import CustomTripletLoss, select_mined_negatives


def find_best_threshold(same_dists, diff_dists):
    """
    Search thresholds from 0.0 to 2.0 to pick the value that maximizes
    balanced verification accuracy on the validation set.
    """
    best_acc = 0.0
    best_th = 0.5
    for th in np.linspace(0.0, 2.0, 201):
        tpr = (same_dists < th).mean()     # same-person pairs correctly accepted
        tnr = (diff_dists >= th).mean()    # diff-person pairs correctly rejected
        acc = 0.5 * (tpr + tnr)
        if acc > best_acc:
            best_acc = float(acc)
            best_th = float(th)
    return best_acc, best_th


@torch.no_grad()
def run_validation(model, val_loader, loss_fn, device):
    """Measure validation triplet loss, verification accuracy, ROC AUC, and distances."""
    model.eval()
    val_losses = []
    same_list = []
    diff_list = []

    for anchor, positive, negative, _, _ in val_loader:
        anchor = anchor.to(device)
        positive = positive.to(device)
        negative = negative.to(device)

        emb_a, emb_p, emb_n = model(anchor, positive, negative)
        loss, _, _, _ = loss_fn(emb_a, emb_p, emb_n)
        val_losses.append(loss.item())

        same_list.extend(torch.norm(emb_a - emb_p, p=2, dim=1).cpu().tolist())
        diff_list.extend(torch.norm(emb_a - emb_n, p=2, dim=1).cpu().tolist())

    same_arr = np.array(same_list)
    diff_arr = np.array(diff_list)
    val_acc, best_th = find_best_threshold(same_arr, diff_arr)

    labels = np.concatenate([np.ones_like(same_arr), np.zeros_like(diff_arr)])
    scores = -np.concatenate([same_arr, diff_arr])   # smaller distance = higher similarity score
    val_auc = float(roc_auc_score(labels, scores))

    return {
        "val_loss": float(np.mean(val_losses)),
        "val_acc": val_acc,
        "val_auc": val_auc,
        "best_threshold": best_th,
        "mean_same_dist": float(same_arr.mean()),
        "mean_diff_dist": float(diff_arr.mean()),
    }


def save_training_plot(history, mining_mode, save_path):
    """Generate a clean 3-panel chart showing how training progressed."""
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))

    # Panel 1: Loss curves
    axes[0].plot(epochs, history["train_loss"], label="Train loss", color="#0F766E", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], label="Val loss", color="#F59E0B", linewidth=2)
    axes[0].set_title(f"Triplet Loss ({mining_mode.title()} Mining)")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(linestyle="--", alpha=0.35)

    # Panel 2: Validation verification metrics
    axes[1].plot(epochs, history["val_acc"], label="Val Accuracy", color="#1D4ED8", linewidth=2)
    axes[1].plot(epochs, history["val_auc"], label="Val ROC AUC", color="#7C3AED", linewidth=2)
    axes[1].set_title("Validation Verification Metrics")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylim(0.45, 1.02)
    axes[1].legend()
    axes[1].grid(linestyle="--", alpha=0.35)

    # Panel 3: Average Euclidean distance gap (same vs different people)
    axes[2].plot(epochs, history["mean_same_dist"], label="Same person d(A,P)", color="#10B981", linewidth=2)
    axes[2].plot(epochs, history["mean_diff_dist"], label="Different person d(A,N)", color="#EF4444", linewidth=2)
    axes[2].set_title("Embedding Distance Separation")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Mean L2 Distance")
    axes[2].legend()
    axes[2].grid(linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Train Siamese CNN with triplet loss.")
    parser.add_argument("--mining", choices=["easy", "semi", "hard"], default="semi")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-samples", type=int, default=4800)
    parser.add_argument("--val-samples", type=int, default=1000)
    parser.add_argument("--emb-size", type=int, default=64)
    parser.add_argument("--margin", type=float, default=0.30)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--cropped-dir", type=str, default=str(CROPPED_DIR))
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = get_device()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    train_dataset = LFWTripletDataset(
        split_name="train",
        num_samples=args.train_samples,
        cropped_dir=args.cropped_dir,
        augment=True,
    )
    val_dataset = LFWTripletDataset(
        split_name="val",
        num_samples=args.val_samples,
        cropped_dir=args.cropped_dir,
        augment=False,
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = SiameseTripletNet(embedding_size=args.emb_size).to(device)
    loss_fn = CustomTripletLoss(margin=args.margin)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    print(
        f"Training | mining={args.mining} | epochs={args.epochs} | emb_size={args.emb_size} | "
        f"margin={args.margin} | params={count_parameters(model):,} | device={device}"
    )

    history = {
        "mining": args.mining,
        "margin": args.margin,
        "emb_size": args.emb_size,
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "val_auc": [],
        "active_pct": [],
        "mean_same_dist": [],
        "mean_diff_dist": [],
    }

    best_auc = -1.0
    model_path = MODELS_DIR / f"siamese_{args.mining}.pt"

    for epoch in range(1, args.epochs + 1):
        start_time = time.time()
        model.train()
        running_loss = 0.0
        running_active = 0.0

        for anchor, positive, negative, pos_id, neg_id in train_loader:
            batch_len = anchor.size(0)

            # Combine A, P, N into one forward pass so online mining can search the full batch
            combined_images = torch.cat([anchor, positive, negative], dim=0).to(device)
            combined_labels = torch.cat([pos_id, pos_id, neg_id], dim=0).to(device)

            all_embeddings = model.encode_one(combined_images)

            anchor_idx = torch.arange(batch_len, device=device)
            pos_idx = anchor_idx + batch_len
            neg_idx = select_mined_negatives(
                all_embeddings,
                combined_labels,
                anchor_idx,
                pos_idx,
                strategy=args.mining,
                margin=args.margin,
            )

            loss, active_frac, _, _ = loss_fn(
                all_embeddings[anchor_idx],
                all_embeddings[pos_idx],
                all_embeddings[neg_idx],
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            running_active += active_frac.item()

        scheduler.step()

        train_loss = running_loss / len(train_loader)
        active_pct = 100.0 * running_active / len(train_loader)
        val_stats = run_validation(model, val_loader, loss_fn, device)

        history["train_loss"].append(round(train_loss, 5))
        history["val_loss"].append(round(val_stats["val_loss"], 5))
        history["val_acc"].append(round(val_stats["val_acc"], 5))
        history["val_auc"].append(round(val_stats["val_auc"], 5))
        history["active_pct"].append(round(active_pct, 2))
        history["mean_same_dist"].append(round(val_stats["mean_same_dist"], 4))
        history["mean_diff_dist"].append(round(val_stats["mean_diff_dist"], 4))

        elapsed = time.time() - start_time
        print(
            f"Epoch {epoch:02d}/{args.epochs} ({elapsed:.1f}s) | "
            f"train_loss={train_loss:.4f} (active={active_pct:.1f}%) | "
            f"val_loss={val_stats['val_loss']:.4f} | "
            f"val_acc={val_stats['val_acc']:.4f} | "
            f"val_auc={val_stats['val_auc']:.4f} | th={val_stats['best_threshold']:.2f}"
        )

        # Save the best model along with every setting needed for testing & serving
        if val_stats["val_auc"] > best_auc:
            best_auc = val_stats["val_auc"]
            checkpoint = {
                "model_state": model.state_dict(),
                "architecture": "SiameseTripletNet-ResidualCNN",
                "embedding_size": args.emb_size,
                "image_size": IMAGE_SIZE,
                "norm_mean": NORM_MEAN,
                "norm_std": NORM_STD,
                "margin": args.margin,
                "mining_mode": args.mining,
                "best_threshold": round(val_stats["best_threshold"], 3),
                "best_val_acc": round(val_stats["val_acc"], 4),
                "best_val_auc": round(val_stats["val_auc"], 4),
                "best_epoch": epoch,
            }
            torch.save(checkpoint, model_path)

    (OUTPUTS_DIR / f"history_{args.mining}.json").write_text(json.dumps(history, indent=2))
    save_training_plot(history, args.mining, OUTPUTS_DIR / f"training_{args.mining}.png")
    print(f"Finished! Best checkpoint saved to {model_path} (best val AUC = {best_auc:.4f})")


if __name__ == "__main__":
    main()

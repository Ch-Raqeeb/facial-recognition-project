"""
Step 6 (Part A4 comparison): Compare Easy, Semi-hard, and Hard triplet mining.

Reads history_<mode>.json and eval_report_<mode>.json produced by steps 4 and 5
and draws a clean 4-panel comparison chart:
  1. Validation triplet loss over epochs
  2. Validation ROC AUC over epochs
  3. Percentage of active (non-zero loss) triplets per epoch
  4. Test metrics bar chart (Verif Acc, ROC AUC, Centroid Rank-1, 1-NN Rank-1)
"""

import json
import matplotlib.pyplot as plt
import numpy as np

from face_utils import OUTPUTS_DIR

STRATEGIES = [
    ("easy", "Easy", "#94A3B8"),
    ("semi", "Semi-hard", "#0F766E"),
    ("hard", "Hard", "#F59E0B"),
]


def main():
    histories = {}
    reports = {}

    for key, label, _ in STRATEGIES:
        hist_file = OUTPUTS_DIR / f"history_{key}.json"
        rep_file = OUTPUTS_DIR / f"eval_report_{key}.json"
        if hist_file.exists():
            histories[key] = json.loads(hist_file.read_text())
        if rep_file.exists():
            reports[key] = json.loads(rep_file.read_text())

    if not histories:
        raise FileNotFoundError("No history_*.json files found in outputs/. Run 04_train_model.py first.")

    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))

    # Panel 1: Validation Loss
    for key, label, color in STRATEGIES:
        if key in histories:
            axes[0, 0].plot(histories[key]["val_loss"], label=label, color=color, linewidth=2.2)
    axes[0, 0].set_title("Validation Triplet Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")
    axes[0, 0].legend()
    axes[0, 0].grid(linestyle="--", alpha=0.35)

    # Panel 2: Validation ROC AUC
    for key, label, color in STRATEGIES:
        if key in histories:
            axes[0, 1].plot(histories[key]["val_auc"], label=label, color=color, linewidth=2.2)
    axes[0, 1].set_title("Validation ROC AUC")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylim(0.45, 1.02)
    axes[0, 1].legend()
    axes[0, 1].grid(linestyle="--", alpha=0.35)

    # Panel 3: Active (non-zero loss) triplet percentage
    for key, label, color in STRATEGIES:
        if key in histories:
            axes[1, 0].plot(histories[key]["active_pct"], label=label, color=color, linewidth=2.2)
    axes[1, 0].set_title("Active Triplets with Non-Zero Gradient (%)")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("Active %")
    axes[1, 0].legend()
    axes[1, 0].grid(linestyle="--", alpha=0.35)

    # Panel 4: Test set comparison bars
    avail = [(k, lbl) for k, lbl, _ in STRATEGIES if k in reports]
    if avail:
        x = np.arange(len(avail))
        width = 0.19
        verif_accs = [reports[k]["verification"]["accuracy"] for k, _ in avail]
        aucs = [reports[k]["verification"]["roc_auc"] for k, _ in avail]
        cent_r1 = [reports[k]["identification"]["centroid"]["rank1_acc"] for k, _ in avail]
        nn_r1 = [reports[k]["identification"]["1nn"]["rank1_acc"] for k, _ in avail]

        axes[1, 1].bar(x - 1.5 * width, verif_accs, width, label="Verif Acc", color="#0F172A")
        axes[1, 1].bar(x - 0.5 * width, aucs, width, label="ROC AUC", color="#0F766E")
        axes[1, 1].bar(x + 0.5 * width, cent_r1, width, label="Centroid Rank-1", color="#2563EB")
        axes[1, 1].bar(x + 1.5 * width, nn_r1, width, label="1-NN Rank-1", color="#F59E0B")
        axes[1, 1].set_xticks(x, [lbl for _, lbl in avail])
        axes[1, 1].set_ylim(0, 1.05)
        axes[1, 1].set_title("Unseen Test Set Performance")
        axes[1, 1].legend(fontsize=8)
        axes[1, 1].grid(axis="y", linestyle="--", alpha=0.35)
    else:
        axes[1, 1].text(0.5, 0.5, "Run 05_evaluate_model.py\nto populate test bars",
                        ha="center", va="center")
        axes[1, 1].axis("off")

    plt.suptitle("Easy vs Semi-Hard vs Hard Triplet Mining Comparison", fontsize=13, fontweight="bold")
    plt.tight_layout()
    out_file = OUTPUTS_DIR / "mining_comparison.png"
    plt.savefig(out_file, dpi=150)
    plt.close()
    print(f"Saved comparison chart to {out_file}")


if __name__ == "__main__":
    main()

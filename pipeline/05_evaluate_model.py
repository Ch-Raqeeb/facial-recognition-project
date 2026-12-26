"""
Step 5 (Part C): SEPARATE Testing & Evaluation Script (NO training code here).

What this script evaluates on UNSEEN test identities:
  1. Verification (1-to-1: "Are these two faces the same person?"):
       - Accuracy (using the distance threshold chosen on the validation set)
       - ROC curve, AUC, and Equal Error Rate (EER)
       - Distance histogram for same-person vs different-person pairs
       - Visual grids of correct and wrong pair predictions
  2. Identification (1-to-N gallery matching with "Unknown" rejection):
       - Compares Class Centroids vs Nearest Neighbour (1-NN) side-by-side
       - Chooses open-set "Unknown" threshold on VALIDATION identities
       - Reports Rank-1 accuracy, known accuracy, and stranger rejection rate
  3. Embedding Space Visualization:
       - Side-by-side PCA and t-SNE scatter plots of test identities

Example usage:
  python pipeline/05_evaluate_model.py --model saved_models/siamese_hard.pt --gallery 2
"""

import argparse
import json
import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score, roc_curve

from face_utils import CROPPED_DIR, OUTPUTS_DIR, get_device, preprocess_face
from siamese_net import SiameseTripletNet


def load_saved_model(checkpoint_path, device):
    """Restore architecture and weights strictly from the saved checkpoint."""
    ck = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = SiameseTripletNet(embedding_size=ck["embedding_size"]).to(device)
    model.load_state_dict(ck["model_state"])
    model.eval()
    return model, ck


@torch.no_grad()
def compute_embeddings(model, image_paths, image_size, device, batch_size=128):
    """Run inference in batches to convert a list of face photos into vectors."""
    all_vecs = []
    for start in range(0, len(image_paths), batch_size):
        chunk = image_paths[start:start + batch_size]
        tensors = [preprocess_face(cv2.imread(str(p)), image_size=image_size) for p in chunk]
        batch = torch.stack(tensors).to(device)
        vecs = model.encode_one(batch).cpu().numpy()
        all_vecs.append(vecs)
    return np.vstack(all_vecs)


def save_pair_grid(pairs, title, save_path):
    """Draw up to 8 face pairs side by side with their embedding distance."""
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax in axes.flat:
        ax.axis("off")

    for ax, (path_a, path_b, dist, tag) in zip(axes.flat, pairs[:8]):
        img_a = cv2.imread(str(path_a))
        img_b = cv2.imread(str(path_b))
        # Put a thin white divider between the two faces
        divider = np.full((img_a.shape[0], 4, 3), 255, dtype=np.uint8)
        combined = np.hstack([img_a, divider, img_b])
        ax.imshow(cv2.cvtColor(combined, cv2.COLOR_BGR2RGB))
        ax.set_title(f"{tag} | d={dist:.2f}", fontsize=9)

    fig.suptitle(title, fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def evaluate_gallery_method(people_list, files_by_person, emb_lookup, gallery_count, method="centroid"):
    """
    Build a gallery of known people + a list of probe photos (known + strangers).
    method:
      - 'centroid' : average all enrolled photos of a person into 1 unit vector
      - '1nn'      : compare against EVERY enrolled photo individually, take closest
    """
    known_people = [p for p in people_list if len(files_by_person[p]) > gallery_count]
    stranger_people = [p for p in people_list if len(files_by_person[p]) == 1]

    # Build probe list: leftover photos of known people + 1 photo of each stranger
    probes = []
    for person in known_people:
        for fpath in files_by_person[person][gallery_count:]:
            probes.append((fpath, person))
    for stranger in stranger_people:
        probes.append((files_by_person[stranger][0], "Unknown"))

    probe_matrix = np.vstack([emb_lookup[fp] for fp, _ in probes])
    true_labels = np.array([lbl for _, lbl in probes])

    if method == "centroid":
        centroids = []
        for person in known_people:
            enrolled_vecs = np.vstack([emb_lookup[fp] for fp in files_by_person[person][:gallery_count]])
            mean_vec = enrolled_vecs.mean(axis=0)
            mean_vec = mean_vec / np.linalg.norm(mean_vec)
            centroids.append(mean_vec)
        gallery_matrix = np.vstack(centroids)
        gallery_labels = np.array(known_people)
    elif method == "1nn":
        vecs, lbls = [], []
        for person in known_people:
            for fp in files_by_person[person][:gallery_count]:
                vecs.append(emb_lookup[fp])
                lbls.append(person)
        gallery_matrix = np.vstack(vecs)
        gallery_labels = np.array(lbls)
    else:
        raise ValueError(f"Unknown identification method: {method}")

    distances = cdist(probe_matrix, gallery_matrix, metric="euclidean")
    best_idx = distances.argmin(axis=1)
    min_dists = distances.min(axis=1)
    pred_names = gallery_labels[best_idx]
    return pred_names, min_dists, true_labels, len(known_people)


def score_open_set(pred_names, min_dists, true_labels, threshold):
    """Score known-person accuracy and stranger ('Unknown') rejection accuracy."""
    is_known = true_labels != "Unknown"
    known_correct = (pred_names == true_labels) & (min_dists <= threshold)
    known_acc = float(known_correct[is_known].mean())
    unknown_acc = float((min_dists > threshold)[~is_known].mean())
    balanced = 0.5 * (known_acc + unknown_acc)
    return known_acc, unknown_acc, balanced


def main():
    parser = argparse.ArgumentParser(description="Evaluate a saved Siamese model (no training code).")
    parser.add_argument("--model", required=True, help="Path to saved .pt checkpoint.")
    parser.add_argument("--cropped-dir", type=str, default=str(CROPPED_DIR))
    parser.add_argument("--pairs", type=int, default=2500, help="Pairs per class (same / diff).")
    parser.add_argument("--gallery", type=int, default=2, help="Enrolled images per gallery person.")
    args = parser.parse_args()

    device = get_device()
    model_path = Path(args.model)
    tag = model_path.stem.replace("siamese_", "")
    model, ck = load_saved_model(model_path, device)

    image_size = ck.get("image_size", 96)
    verif_threshold = float(ck["best_threshold"])
    print(f"Loaded {model_path} | emb_size={ck['embedding_size']} | val_threshold={verif_threshold:.3f} | device={device}")

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    splits = json.loads((OUTPUTS_DIR / "identity_splits.json").read_text())
    val_people = splits["val"]
    test_people = splits["test"]

    cropped_dir = Path(args.cropped_dir)
    files_by_person = {}
    for person in val_people + test_people:
        folder = cropped_dir / person
        if folder.exists():
            imgs = sorted(folder.glob("*.jpg"))
            if imgs:
                files_by_person[person] = imgs

    all_paths = [fp for p in files_by_person for fp in files_by_person[p]]
    print(f"Computing embeddings for {len(all_paths)} val+test face images...")
    all_vecs = compute_embeddings(model, all_paths, image_size, device)
    emb_lookup = dict(zip(all_paths, all_vecs))

    # ================================================================
    # 1. VERIFICATION (same person vs different people)
    # ================================================================
    rng = random.Random(77)
    test_with_files = [p for p in test_people if p in files_by_person]
    multi_test = [p for p in test_with_files if len(files_by_person[p]) >= 2]

    pairs = []
    for _ in range(args.pairs):
        same_person = rng.choice(multi_test)
        a, b = rng.sample(files_by_person[same_person], 2)
        pairs.append((a, b, 1))

        p1, p2 = rng.sample(test_with_files, 2)
        pairs.append((rng.choice(files_by_person[p1]), rng.choice(files_by_person[p2]), 0))

    dists = np.array([float(np.linalg.norm(emb_lookup[a] - emb_lookup[b])) for a, b, _ in pairs])
    labels = np.array([lbl for _, _, lbl in pairs])

    verif_acc = float(((dists < verif_threshold) == (labels == 1)).mean())
    roc_auc = float(roc_auc_score(labels, -dists))
    fpr, tpr, _ = roc_curve(labels, -dists)
    fnr = 1.0 - tpr
    eer_idx = int(np.nanargmin(np.abs(fpr - fnr)))
    eer = float(0.5 * (fpr[eer_idx] + fnr[eer_idx]))

    print(f"\n[Verification - Unseen Test Set]")
    print(f"  Threshold (from val): {verif_threshold:.3f}")
    print(f"  Accuracy:             {verif_acc * 100:.2f}%")
    print(f"  ROC AUC:              {roc_auc:.4f}")
    print(f"  Equal Error Rate:     {eer * 100:.2f}%")

    # Plot ROC curve
    plt.figure(figsize=(5.5, 5))
    plt.plot(fpr, tpr, color="#0F766E", linewidth=2, label=f"ROC (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], "--", color="#94A3B8", label="Random guess")
    plt.scatter(fpr[eer_idx], tpr[eer_idx], color="#F59E0B", zorder=5, label=f"EER = {eer*100:.1f}%")
    plt.xlabel("False Positive Rate (FAR)")
    plt.ylabel("True Positive Rate (1 - FRR)")
    plt.title(f"Verification ROC Curve ({tag.title()} Mining)")
    plt.legend(loc="lower right")
    plt.grid(linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / f"eval_roc_{tag}.png", dpi=150)
    plt.close()

    # Plot same vs different distance histogram
    plt.figure(figsize=(7.5, 4.3))
    plt.hist(dists[labels == 1], bins=45, alpha=0.65, color="#10B981", label="Same person")
    plt.hist(dists[labels == 0], bins=45, alpha=0.65, color="#EF4444", label="Different people")
    plt.axvline(verif_threshold, color="#0F172A", linestyle="--", linewidth=2,
                label=f"Val threshold ({verif_threshold:.2f})")
    plt.xlabel("Euclidean Embedding Distance")
    plt.ylabel("Pair count")
    plt.title(f"Distance Distribution ({tag.title()} Mining)")
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / f"eval_histogram_{tag}.png", dpi=150)
    plt.close()

    # Save correct and wrong visual examples
    packed = [(a, b, float(dd), int(lbl)) for (a, b, lbl), dd in zip(pairs, dists)]
    ok_same = [(a, b, dd, "OK Same") for a, b, dd, l in packed if l == 1 and dd < verif_threshold][:4]
    ok_diff = [(a, b, dd, "OK Diff") for a, b, dd, l in packed if l == 0 and dd >= verif_threshold][:4]
    bad_same = [(a, b, dd, "False Rej") for a, b, dd, l in packed if l == 1 and dd >= verif_threshold][:4]
    bad_diff = [(a, b, dd, "False Acc") for a, b, dd, l in packed if l == 0 and dd < verif_threshold][:4]

    save_pair_grid(ok_same + ok_diff, f"Correct Predictions ({tag.title()})", OUTPUTS_DIR / f"eval_correct_{tag}.png")
    save_pair_grid(bad_same + bad_diff, f"Wrong Predictions ({tag.title()})", OUTPUTS_DIR / f"eval_wrong_{tag}.png")

    # ================================================================
    # 2. IDENTIFICATION (compare Class Centroids vs 1-NN + "Unknown")
    # ================================================================
    id_results = {}
    val_with_files = [p for p in val_people if p in files_by_person]
    print(f"\n[Identification - Gallery Comparison (--gallery {args.gallery})]")

    for method in ("centroid", "1nn"):
        v_pred, v_dist, v_true, _ = evaluate_gallery_method(
            val_with_files, files_by_person, emb_lookup, args.gallery, method=method
        )
        # Tune open-set threshold strictly on VALIDATION people
        best_id_th = max(
            np.linspace(0.20, 1.50, 131),
            key=lambda t: score_open_set(v_pred, v_dist, v_true, t)[2],
        )

        t_pred, t_dist, t_true, num_known = evaluate_gallery_method(
            test_with_files, files_by_person, emb_lookup, args.gallery, method=method
        )
        is_known = t_true != "Unknown"
        rank1 = float((t_pred == t_true)[is_known].mean())
        known_acc, unknown_acc, bal_acc = score_open_set(t_pred, t_dist, t_true, best_id_th)

        id_results[method] = {
            "gallery_people": num_known,
            "known_probes": int(is_known.sum()),
            "unknown_probes": int((~is_known).sum()),
            "id_threshold": round(float(best_id_th), 3),
            "rank1_acc": round(rank1, 4),
            "known_open_set_acc": round(known_acc, 4),
            "unknown_rejection_acc": round(unknown_acc, 4),
            "balanced_open_set_acc": round(bal_acc, 4),
        }
        print(
            f"  Method={method:8s} | Rank-1={rank1*100:.1f}% | id_th={best_id_th:.2f} | "
            f"Known={known_acc*100:.1f}% | Unknown={unknown_acc*100:.1f}% | Balanced={bal_acc*100:.1f}%"
        )

    # ================================================================
    # 3. EMBEDDING SPACE VISUALIZATION (PCA + t-SNE side by side)
    # ================================================================
    top_people = sorted(multi_test, key=lambda p: len(files_by_person[p]), reverse=True)[:12]
    emb_matrix = np.vstack([emb_lookup[fp] for p in top_people for fp in files_by_person[p]])
    person_labels = [idx for idx, p in enumerate(top_people) for _ in files_by_person[p]]

    pca_2d = PCA(n_components=2, random_state=123).fit_transform(emb_matrix)
    tsne_2d = TSNE(
        n_components=2,
        perplexity=min(25, max(5, len(emb_matrix) // 5)),
        random_state=123,
    ).fit_transform(emb_matrix)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    axes[0].scatter(pca_2d[:, 0], pca_2d[:, 1], c=person_labels, cmap="tab20", s=22, alpha=0.85)
    axes[0].set_title(f"PCA Projection ({tag.title()} Mining)")
    axes[0].set_xlabel("PC 1")
    axes[0].set_ylabel("PC 2")
    axes[0].grid(linestyle="--", alpha=0.25)

    scatter = axes[1].scatter(tsne_2d[:, 0], tsne_2d[:, 1], c=person_labels, cmap="tab20", s=22, alpha=0.85)
    axes[1].set_title(f"t-SNE Projection ({tag.title()} Mining)")
    axes[1].set_xlabel("t-SNE 1")
    axes[1].set_ylabel("t-SNE 2")
    axes[1].grid(linestyle="--", alpha=0.25)

    fig.suptitle("Embedding Clusters for Top 12 Unseen Test Identities", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / f"eval_embeddings_{tag}.png", dpi=150)
    plt.close()

    report = {
        "model_path": str(model_path),
        "mining": tag,
        "embedding_size": ck["embedding_size"],
        "margin": ck["margin"],
        "verification": {
            "threshold_from_val": round(verif_threshold, 3),
            "accuracy": round(verif_acc, 4),
            "roc_auc": round(roc_auc, 4),
            "eer": round(eer, 4),
            "num_pairs": len(pairs),
        },
        "identification": id_results,
    }
    report_path = OUTPUTS_DIR / f"eval_report_{tag}.json"
    report_path.write_text(json.dumps(report, indent=2))
    print(f"\nSaved all evaluation plots and {report_path.name} inside outputs/")


if __name__ == "__main__":
    main()

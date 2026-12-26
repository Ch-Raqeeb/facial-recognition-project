"""
Step 1 (Part A1): Explore the LFW dataset and create summary plots.

This script inspects:
  - Total number of identities (people) and total images
  - How many photos each person has (showing severe class imbalance)
  - Image resolutions (width x height) and color modes
  - Sample face grid so we can visually verify the raw dataset

Outputs saved in outputs/:
  - eda_class_imbalance.png
  - eda_top_identities.png
  - eda_sample_faces.png
  - eda_summary.json
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from face_utils import OUTPUTS_DIR, resolve_lfw_dir


def main():
    parser = argparse.ArgumentParser(description="Explore LFW dataset statistics and plot graphs.")
    parser.add_argument("--lfw-dir", type=str, default=None, help="Path to lfw_funneled directory.")
    args = parser.parse_args()

    lfw_dir = resolve_lfw_dir(args.lfw_dir)
    if not lfw_dir.exists():
        raise FileNotFoundError(
            f"LFW folder not found at {lfw_dir}. Run 00_download_lfw.py or pass --lfw-dir."
        )

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # Count how many .jpg images belong to each person folder
    person_dirs = sorted(p for p in lfw_dir.iterdir() if p.is_dir())
    counts_by_person = {}
    all_images = []
    image_sizes = Counter()
    color_modes = Counter()

    for person_dir in person_dirs:
        imgs = sorted(person_dir.glob("*.jpg"))
        if not imgs:
            continue
        counts_by_person[person_dir.name] = len(imgs)
        all_images.extend(imgs)
        for img_path in imgs:
            with Image.open(img_path) as im:
                image_sizes[im.size] += 1
                color_modes[im.mode] += 1

    counts = np.array(list(counts_by_person.values()))
    total_people = len(counts_by_person)
    total_images = int(counts.sum())
    one_photo = int((counts == 1).sum())
    multi_photo = int((counts >= 2).sum())
    five_plus = int((counts >= 5).sum())
    ten_plus = int((counts >= 10).sum())

    summary = {
        "total_identities": total_people,
        "total_images": total_images,
        "single_image_identities": one_photo,
        "single_image_percent": round(100.0 * one_photo / total_people, 2),
        "multi_image_identities_2plus": multi_photo,
        "multi_image_identities_5plus": five_plus,
        "multi_image_identities_10plus": ten_plus,
        "min_images_per_person": int(counts.min()),
        "median_images_per_person": float(np.median(counts)),
        "mean_images_per_person": round(float(counts.mean()), 2),
        "max_images_per_person": int(counts.max()),
        "most_frequent_person": max(counts_by_person, key=counts_by_person.get),
        "image_sizes": {f"{w}x{h}": n for (w, h), n in image_sizes.items()},
        "color_modes": dict(color_modes),
    }

    (OUTPUTS_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2))

    print("=== LFW Dataset Summary ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    # Plot 1: Class imbalance (histogram on log scale + category bar chart)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].hist(counts, bins=45, color="#0F766E", edgecolor="white", linewidth=0.5)
    axes[0].set_yscale("log")
    axes[0].set_title("Distribution of Images per Person (Log Scale)")
    axes[0].set_xlabel("Number of photos for one person")
    axes[0].set_ylabel("Number of people (log scale)")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    buckets = ["1 photo", "2-4 photos", "5-9 photos", "10-49 photos", "50+ photos"]
    bucket_vals = [
        int((counts == 1).sum()),
        int(((counts >= 2) & (counts <= 4)).sum()),
        int(((counts >= 5) & (counts <= 9)).sum()),
        int(((counts >= 10) & (counts <= 49)).sum()),
        int((counts >= 50).sum()),
    ]
    bars = axes[1].bar(buckets, bucket_vals, color=["#F59E0B", "#14B8A6", "#0F766E", "#1E3A5F", "#0F172A"])
    axes[1].set_title("Identity Counts by Photo Frequency")
    axes[1].set_ylabel("Number of identities")
    axes[1].tick_params(axis="x", rotation=18)
    for bar, val in zip(bars, bucket_vals):
        axes[1].text(bar.get_x() + bar.get_width() / 2, val + 60, str(val), ha="center", fontsize=9)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "eda_class_imbalance.png", dpi=150)
    plt.close()

    # Plot 2: Top 15 identities with the most photos
    top_15 = sorted(counts_by_person.items(), key=lambda x: x[1], reverse=True)[:15]
    names = [name.replace("_", " ") for name, _ in top_15]
    values = [val for _, val in top_15]

    plt.figure(figsize=(9, 6))
    y_pos = np.arange(len(names))
    plt.barh(y_pos, values, color="#1E3A5F")
    plt.yticks(y_pos, names)
    plt.gca().invert_yaxis()
    plt.xlabel("Total images")
    plt.title("Top 15 Most Frequent Identities in LFW")
    for idx, val in enumerate(values):
        plt.text(val + 5, idx, str(val), va="center", fontsize=9)
    plt.grid(axis="x", linestyle="--", alpha=0.35)
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "eda_top_identities.png", dpi=150)
    plt.close()

    # Plot 3: Visual grid of 12 random sample images
    rng = random.Random(123)
    sample_paths = rng.sample(all_images, min(12, len(all_images)))
    fig, axes = plt.subplots(3, 4, figsize=(10, 7.5))
    for ax, img_path in zip(axes.flat, sample_paths):
        with Image.open(img_path) as im:
            ax.imshow(im)
        clean_name = img_path.parent.name.replace("_", " ")
        ax.set_title(clean_name, fontsize=9)
        ax.axis("off")
    fig.suptitle("Random Sample Faces from LFW (250x250 RGB)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / "eda_sample_faces.png", dpi=150)
    plt.close()

    print("Saved EDA plots and eda_summary.json inside outputs/")


if __name__ == "__main__":
    main()

"""
Step 3: Detect and crop faces from raw LFW images before training.

Why do we pre-crop faces once?
  1. Training becomes much faster (no face detector running every epoch).
  2. The CNN focuses strictly on facial features instead of backgrounds/hats.
  3. If a very blurry/side-profile image is missed by YuNet, we fall back to
     a 130x130 center crop (LFW funneled faces are centered in 250x250 frames).
"""

import argparse
import json
import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from face_utils import CROPPED_DIR, IMAGE_SIZE, OUTPUTS_DIR, FaceDetector, crop_face, resolve_lfw_dir


def main():
    parser = argparse.ArgumentParser(description="Crop LFW faces using OpenCV detector.")
    parser.add_argument("--lfw-dir", type=str, default=None, help="Path to raw lfw_funneled folder.")
    parser.add_argument("--out-dir", type=str, default=str(CROPPED_DIR), help="Where to save cropped faces.")
    parser.add_argument("--detector", choices=["yunet", "haar"], default="yunet")
    parser.add_argument("--size", type=int, default=IMAGE_SIZE, help="Output crop size (square).")
    parser.add_argument("--limit", type=int, default=0, help="Optional max images for a quick test run.")
    args = parser.parse_args()

    lfw_dir = resolve_lfw_dir(args.lfw_dir)
    out_dir = Path(args.out_dir)
    if not lfw_dir.exists():
        raise FileNotFoundError(f"LFW folder not found at {lfw_dir}.")

    detector = FaceDetector(method=args.detector)
    all_files = sorted(lfw_dir.glob("*/*.jpg"))
    if args.limit > 0:
        all_files = all_files[:args.limit]

    print(f"Cropping {len(all_files)} images with detector='{detector.method}' to {args.size}x{args.size}...")

    detected_count = 0
    fallback_count = 0
    preview_samples = []

    for idx, img_path in enumerate(all_files, start=1):
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        box = detector.pick_largest(img, padding_ratio=0.08)
        used_fallback = False
        if box is not None:
            face = crop_face(img, box)
            detected_count += 1
        else:
            # LFW images are 250x250 and pre-centered, so center crop is a safe backup
            h, w = img.shape[:2]
            side = min(130, h, w)
            x1 = (w - side) // 2
            y1 = (h - side) // 2
            face = img[y1:y1 + side, x1:x1 + side]
            fallback_count += 1
            used_fallback = True

        face_resized = cv2.resize(face, (args.size, args.size), interpolation=cv2.INTER_AREA)
        save_path = out_dir / img_path.parent.name / img_path.name
        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_path), face_resized)

        if len(preview_samples) < 8 and not used_fallback and idx % 200 == 0:
            preview_samples.append((img_path.parent.name, face_resized))

        if idx % 2000 == 0 or idx == len(all_files):
            print(f"  Processed {idx}/{len(all_files)} (detector={detected_count}, fallback={fallback_count})")

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    stats = {
        "detector_used": detector.method,
        "image_size": args.size,
        "total_processed": detected_count + fallback_count,
        "detected_by_model": detected_count,
        "center_crop_fallback": fallback_count,
    }
    (OUTPUTS_DIR / "crop_stats.json").write_text(json.dumps(stats, indent=2))

    # Save a quick visual verification strip of cropped faces
    if preview_samples:
        fig, axes = plt.subplots(2, 4, figsize=(10, 5.2))
        for ax in axes.flat:
            ax.axis("off")
        for ax, (person, crop_bgr) in zip(axes.flat, preview_samples):
            ax.imshow(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))
            ax.set_title(person.replace("_", " "), fontsize=8)
        fig.suptitle(f"Cropped Face Samples ({args.size}x{args.size}, {detector.method})")
        plt.tight_layout()
        plt.savefig(OUTPUTS_DIR / "crop_preview.png", dpi=150)
        plt.close()

    print("Done! Crop stats saved to outputs/crop_stats.json")


if __name__ == "__main__":
    main()

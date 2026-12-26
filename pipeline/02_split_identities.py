"""
Step 2 (Part A2): Split identities into disjoint train / val / test sets.

KEY CONCEPT FOR VIVA:
We split BY PERSON (identity), NOT by random images.
That guarantees the model NEVER sees test identities during training.
Real face recognition systems must recognize brand-new people it has never met.

Split ratios: 75% train / 12.5% val / 12.5% test (fixed seed = 123).
We stratify single-image people and multi-image (2+) people separately so every
split has plenty of multi-image identities for forming anchor-positive pairs.
"""

import argparse
import json
import random
from pathlib import Path

from face_utils import OUTPUTS_DIR, resolve_lfw_dir


def split_list(items, train_ratio=0.75, val_ratio=0.125):
    """Slice a shuffled list into train, val, and test chunks."""
    total = len(items)
    train_end = int(total * train_ratio)
    val_end = int(total * (train_ratio + val_ratio))
    return items[:train_end], items[train_end:val_end], items[val_end:]


def main():
    parser = argparse.ArgumentParser(description="Create disjoint train/val/test identity splits.")
    parser.add_argument("--lfw-dir", type=str, default=None, help="Path to lfw_funneled directory.")
    parser.add_argument("--seed", type=int, default=123, help="Random seed for reproducibility.")
    args = parser.parse_args()

    lfw_dir = resolve_lfw_dir(args.lfw_dir)
    if not lfw_dir.exists():
        raise FileNotFoundError(f"LFW folder not found at {lfw_dir}.")

    rng = random.Random(args.seed)

    # Separate identities with 2+ photos from identities with only 1 photo
    multi_photo_people = []
    single_photo_people = []
    for person_dir in sorted(p for p in lfw_dir.iterdir() if p.is_dir()):
        num_imgs = len(list(person_dir.glob("*.jpg")))
        if num_imgs >= 2:
            multi_photo_people.append(person_dir.name)
        elif num_imgs == 1:
            single_photo_people.append(person_dir.name)

    rng.shuffle(multi_photo_people)
    rng.shuffle(single_photo_people)

    m_tr, m_va, m_te = split_list(multi_photo_people)
    s_tr, s_va, s_te = split_list(single_photo_people)

    splits = {
        "seed": args.seed,
        "ratios": {"train": 0.75, "val": 0.125, "test": 0.125},
        "train": sorted(m_tr + s_tr),
        "val": sorted(m_va + s_va),
        "test": sorted(m_te + s_te),
    }

    # Safety checks: zero identity leakage between any two splits
    train_set, val_set, test_set = set(splits["train"]), set(splits["val"]), set(splits["test"])
    assert train_set.isdisjoint(val_set), "Data leakage detected between train and val!"
    assert train_set.isdisjoint(test_set), "Data leakage detected between train and test!"
    assert val_set.isdisjoint(test_set), "Data leakage detected between val and test!"

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUTPUTS_DIR / "identity_splits.json"
    out_file.write_text(json.dumps(splits, indent=2))

    print(f"Saved identity splits to {out_file}")
    print(f"  Train: {len(splits['train'])} people ({len(m_tr)} with 2+ photos, {len(s_tr)} with 1 photo)")
    print(f"  Val:   {len(splits['val'])} people ({len(m_va)} with 2+ photos, {len(s_va)} with 1 photo)")
    print(f"  Test:  {len(splits['test'])} people ({len(m_te)} with 2+ photos, {len(s_te)} with 1 photo)")
    print("  Overlap check: PASSED (0 shared identities across splits)")


if __name__ == "__main__":
    main()

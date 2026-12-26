"""
Custom PyTorch Dataset for producing (Anchor, Positive, Negative) face triplets.

How a triplet works:
  - Anchor   (A): A photo of person X.
  - Positive (P): A DIFFERENT photo of the SAME person X.
  - Negative (N): A photo of a DIFFERENT person Y (Y != X).

The Siamese network learns to pull A and P closer together in embedding space
while pushing A and N farther apart.
"""

import json
import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import Dataset

from face_utils import CROPPED_DIR, IMAGE_SIZE, OUTPUTS_DIR, preprocess_face


class LFWTripletDataset(Dataset):
    """Produces (anchor_tensor, positive_tensor, negative_tensor, pos_id, neg_id)."""

    def __init__(
        self,
        split_name="train",
        num_samples=4800,
        cropped_dir=CROPPED_DIR,
        splits_file=OUTPUTS_DIR / "identity_splits.json",
        image_size=IMAGE_SIZE,
        augment=True,
    ):
        self.split_name = split_name
        self.num_samples = num_samples
        self.cropped_dir = Path(cropped_dir)
        self.image_size = image_size
        self.augment = augment

        # Load the list of people assigned to this split (no overlap between splits)
        split_data = json.loads(Path(splits_file).read_text())
        self.people = split_data[split_name]

        # Map each person name -> list of their cropped image paths
        self.images_by_person = {}
        for person in self.people:
            folder = self.cropped_dir / person
            if folder.exists():
                files = sorted(folder.glob("*.jpg"))
                if files:
                    self.images_by_person[person] = files

        # Only people who actually have photos on disk
        self.available_people = list(self.images_by_person.keys())
        # Anchor + Positive need 2 DIFFERENT photos of the same person
        self.anchor_candidates = [
            p for p in self.available_people if len(self.images_by_person[p]) >= 2
        ]
        if not self.anchor_candidates:
            raise RuntimeError(
                f"No identities with 2+ photos found in {self.cropped_dir} for split '{split_name}'."
            )

        # Assign each person an integer label (used during online triplet mining)
        self.person_to_id = {name: idx for idx, name in enumerate(self.available_people)}

    def __len__(self):
        return self.num_samples

    def _apply_light_augmentation(self, img_bgr):
        """
        Simple, fast augmentations that mimic real webcam variations:
          - 50% chance horizontal mirror flip
          - Mild brightness and contrast jitter
        """
        if random.random() < 0.5:
            img_bgr = cv2.flip(img_bgr, 1)

        if random.random() < 0.6:
            contrast = random.uniform(0.88, 1.12)   # alpha: contrast factor
            brightness = random.uniform(-16, 16)    # beta: brightness shift
            img_bgr = cv2.convertScaleAbs(img_bgr, alpha=contrast, beta=brightness)

        return img_bgr

    def _read_and_prepare(self, img_path):
        img = cv2.imread(str(img_path))
        if img is None:
            raise FileNotFoundError(f"Could not read image: {img_path}")
        if self.augment:
            img = self._apply_light_augmentation(img)
        return preprocess_face(img, image_size=self.image_size)

    def __getitem__(self, index):
        # For validation, use a fixed RNG per index so every epoch sees the SAME triplets
        rng = random if self.augment else random.Random(10000 + index)

        pos_person = rng.choice(self.anchor_candidates)
        neg_person = rng.choice(self.available_people)
        while neg_person == pos_person:
            neg_person = rng.choice(self.available_people)

        anchor_path, positive_path = rng.sample(self.images_by_person[pos_person], 2)
        negative_path = rng.choice(self.images_by_person[neg_person])

        anchor_tensor = self._read_and_prepare(anchor_path)
        positive_tensor = self._read_and_prepare(positive_path)
        negative_tensor = self._read_and_prepare(negative_path)

        pos_id = self.person_to_id[pos_person]
        neg_id = self.person_to_id[neg_person]
        return anchor_tensor, positive_tensor, negative_tensor, pos_id, neg_id


def save_triplet_preview(num_rows=4, save_path=OUTPUTS_DIR / "triplet_samples.png"):
    """Quick visualization helper so you can inspect Anchor-Positive-Negative triplets."""
    ds = LFWTripletDataset(split_name="train", num_samples=num_rows, augment=False)
    fig, axes = plt.subplots(num_rows, 3, figsize=(7.5, 2.3 * num_rows))
    titles = ["Anchor (A)", "Positive (P - same)", "Negative (N - different)"]

    for row in range(num_rows):
        a, p, n, pid, nid = ds[row]
        for col, tensor in enumerate((a, p, n)):
            # Undo [-1, 1] normalization back to [0, 1] for matplotlib display
            img = (tensor.permute(1, 2, 0).numpy() * 0.5) + 0.5
            img = np.clip(img, 0, 1)
            axes[row, col].imshow(img)
            axes[row, col].axis("off")
            if row == 0:
                axes[row, col].set_title(titles[col], fontsize=10, fontweight="bold")

    plt.suptitle("Sample Training Triplets from LFWTripletDataset", fontsize=12)
    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved triplet preview to {save_path}")


if __name__ == "__main__":
    save_triplet_preview()

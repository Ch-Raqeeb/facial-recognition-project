"""
Simple JSON-based gallery storage for enrolled identities.

For each enrolled person we save:
  - centroid : L2-normalized mean of their face embeddings
  - samples  : list of up to 20 individual embeddings (so '1nn' mode also works!)
  - count    : total number of photos enrolled
  - avatar   : small base64 JPEG thumbnail to show in the Gallery tab
"""

import base64
import json
from pathlib import Path

import cv2
import numpy as np

from server.config import GALLERY_DIR, GALLERY_FILE, MAX_SAMPLES_PER_PERSON


class GalleryStore:
    def __init__(self, db_path=GALLERY_FILE):
        self.db_path = Path(db_path)
        self.records = {}
        self.load()

    def load(self):
        """Read existing gallery records from disk, or start empty."""
        if self.db_path.exists():
            try:
                self.records = json.loads(self.db_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self.records = {}
        else:
            self.records = {}

    def save(self):
        """Persist gallery records safely to disk."""
        GALLERY_DIR.mkdir(parents=True, exist_ok=True)
        self.db_path.write_text(json.dumps(self.records), encoding="utf-8")

    @staticmethod
    def _make_avatar_data_url(face_bgr, size=96):
        """Encode a small face thumbnail as a base64 JPEG for clean UI preview."""
        thumb = cv2.resize(face_bgr, (size, size), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return None
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"

    def add_or_update(self, name, new_embeddings, sample_face_bgr=None):
        """
        Add a new person or merge extra photos into an existing person's record.
        Automatically recomputes the L2-normalized class centroid.
        """
        clean_name = name.strip()
        existing = self.records.get(clean_name)

        new_list = [np.asarray(e, dtype=np.float32).tolist() for e in new_embeddings]
        if existing:
            combined_samples = (existing.get("samples", []) + new_list)[-MAX_SAMPLES_PER_PERSON:]
            old_centroid = np.asarray(existing["centroid"], dtype=np.float32)
            old_count = int(existing["count"])
            total_vec = old_centroid * old_count + np.sum(new_embeddings, axis=0)
            total_count = old_count + len(new_embeddings)
            avatar = existing.get("avatar")
        else:
            combined_samples = new_list[-MAX_SAMPLES_PER_PERSON:]
            total_vec = np.sum(new_embeddings, axis=0)
            total_count = len(new_embeddings)
            avatar = None

        if sample_face_bgr is not None and avatar is None:
            avatar = self._make_avatar_data_url(sample_face_bgr)

        centroid = total_vec / total_count
        norm = np.linalg.norm(centroid)
        if norm > 1e-12:
            centroid = centroid / norm

        self.records[clean_name] = {
            "centroid": centroid.tolist(),
            "samples": combined_samples,
            "count": total_count,
            "avatar": avatar,
        }
        self.save()
        return self.records[clean_name]

    def remove(self, name):
        """Delete a person from the gallery. Returns True if removed."""
        if name not in self.records:
            return False
        del self.records[name]
        self.save()
        return True

    def list_public(self):
        """Return lightweight person metadata for the frontend (without raw vectors)."""
        items = []
        for name in sorted(self.records.keys(), key=str.lower):
            rec = self.records[name]
            items.append({
                "name": name,
                "images": rec["count"],
                "stored_samples": len(rec.get("samples", [])),
                "avatar": rec.get("avatar"),
            })
        return items

    def match(self, query_emb, threshold, method="centroid"):
        """
        Compare one query embedding against the gallery.
        Returns (name_or_unknown, min_distance_or_none).
        """
        if not self.records:
            return "Unknown", None

        query = np.asarray(query_emb, dtype=np.float32)

        if method == "1nn":
            best_name, best_dist = "Unknown", float("inf")
            for name, rec in self.records.items():
                samples = np.asarray(rec.get("samples", [rec["centroid"]]), dtype=np.float32)
                dists = np.linalg.norm(samples - query, axis=1)
                local_min = float(dists.min())
                if local_min < best_dist:
                    best_dist = local_min
                    best_name = name
        else:
            # Default: Class Centroid matching (fast, noise-resistant, constant per person)
            names = list(self.records.keys())
            centroids = np.asarray([self.records[n]["centroid"] for n in names], dtype=np.float32)
            dists = np.linalg.norm(centroids - query, axis=1)
            idx = int(dists.argmin())
            best_dist = float(dists[idx])
            best_name = names[idx]

        if best_dist <= threshold:
            return best_name, best_dist
        return "Unknown", best_dist

"""
Face recognition engine loaded ONCE when FastAPI starts up.

Combines:
  - FaceDetector (OpenCV YuNet/Haar ONLY to find & crop face boxes)
  - Our own trained PyTorch SiameseTripletNet (for embeddings & matching)
  - GalleryStore (enrolled known identities)
"""

import sys
import cv2
import numpy as np
import torch

from server.config import MODEL_CANDIDATES, ROOT_DIR
from server.gallery_store import GalleryStore

# Make pipeline modules importable
PIPELINE_DIR = str(ROOT_DIR / "pipeline")
if PIPELINE_DIR not in sys.path:
    sys.path.insert(0, PIPELINE_DIR)

from face_utils import IMAGE_SIZE, FaceDetector, crop_face, get_device, preprocess_face  # noqa: E402
from siamese_net import SiameseTripletNet  # noqa: E402


class FaceRecognizerService:
    def __init__(self):
        self.device = get_device()
        self.detector = FaceDetector(method="yunet", min_face_size=38, score_threshold=0.72)
        self.gallery = GalleryStore()
        self.model = None
        self.model_path = None
        self.image_size = IMAGE_SIZE
        self.default_threshold = 0.65
        self.model_meta = {}
        self.load_model()

    def _pick_checkpoint(self):
        for candidate in MODEL_CANDIDATES:
            if candidate.exists():
                return candidate
        return None

    def load_model(self):
        """Load the trained Siamese model checkpoint once at startup."""
        ckpt_path = self._pick_checkpoint()
        if ckpt_path is None:
            print("[WARN] No trained .pt model found in saved_models/. Run pipeline/04_train_model.py first.")
            self.model = None
            return

        ck = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        model = SiameseTripletNet(embedding_size=ck["embedding_size"]).to(self.device)
        model.load_state_dict(ck["model_state"])
        model.eval()

        self.model = model
        self.model_path = ckpt_path
        self.image_size = int(ck.get("image_size", IMAGE_SIZE))
        self.default_threshold = round(float(ck.get("best_threshold", 0.65)), 2)
        self.model_meta = {
            "file": ckpt_path.name,
            "mining": ck.get("mining_mode", "unknown"),
            "embedding_size": ck.get("embedding_size"),
            "margin": ck.get("margin"),
            "image_size": self.image_size,
            "val_acc": ck.get("best_val_acc"),
            "val_auc": ck.get("best_val_auc"),
        }
        print(
            f"[OK] Loaded {ckpt_path.name} on {self.device} | "
            f"default_th={self.default_threshold} | gallery={len(self.gallery.records)} people"
        )

    def detect_boxes(self, bgr_frame, max_width=640):
        """
        Resize wide frames temporarily for faster detection, then scale boxes back
        to the original image dimensions.
        """
        orig_h, orig_w = bgr_frame.shape[:2]
        scale = min(1.0, max_width / float(orig_w))
        work_img = cv2.resize(bgr_frame, None, fx=scale, fy=scale) if scale < 1.0 else bgr_frame

        boxes = []
        for x, y, w, h in self.detector.detect(work_img, padding_ratio=0.06):
            x1 = max(0, int(round(x / scale)))
            y1 = max(0, int(round(y / scale)))
            x2 = min(orig_w, int(round((x + w) / scale)))
            y2 = min(orig_h, int(round((y + h) / scale)))
            if x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2 - x1, y2 - y1))
        return boxes

    @torch.no_grad()
    def encode_crops(self, bgr_frame, boxes):
        """Run our Siamese embedder on a list of detected face boxes."""
        if self.model is None:
            raise RuntimeError("Trained model is not loaded. Train a model first.")
        tensors = [preprocess_face(crop_face(bgr_frame, box), image_size=self.image_size) for box in boxes]
        batch = torch.stack(tensors).to(self.device)
        return self.model.encode_one(batch).cpu().numpy()

    def recognize_frame(self, bgr_frame, threshold, match_method="centroid"):
        """Detect all faces in a frame and match each against the gallery."""
        boxes = self.detect_boxes(bgr_frame)
        if not boxes:
            return []

        embeddings = self.encode_crops(bgr_frame, boxes)
        results = []

        for box, emb in zip(boxes, embeddings):
            name, dist = self.gallery.match(emb, threshold=threshold, method=match_method)
            # Simple linear score relative to threshold (1.0 when d=0, 0.0 at threshold)
            if name == "Unknown" or dist is None:
                confidence = 0.0
            else:
                confidence = round(max(0.0, min(1.0, 1.0 - dist / threshold)), 3)

            # For L2-normalized vectors, cosine similarity = 1 - (d^2 / 2)
            cosine_sim = None if dist is None else round(max(-1.0, min(1.0, 1.0 - (dist ** 2) / 2.0)), 3)

            results.append({
                "box": [int(v) for v in box],
                "name": name,
                "distance": None if dist is None else round(float(dist), 3),
                "confidence": confidence,
                "cosine_sim": cosine_sim,
            })

        return results

    def enroll_images(self, name, bgr_images):
        """Extract face embeddings from multiple photos and save the person into the gallery."""
        if self.model is None:
            raise RuntimeError("Trained model is not loaded. Train a model first.")

        embeddings = []
        first_face = None
        for img in bgr_images:
            boxes = self.detect_boxes(img)
            if not boxes:
                continue
            # Use the biggest detected face in each enrolment photo
            best_box = max(boxes, key=lambda b: b[2] * b[3])
            vec = self.encode_crops(img, [best_box])[0]
            embeddings.append(vec)
            if first_face is None:
                first_face = crop_face(img, best_box)

        if not embeddings:
            return 0, None

        record = self.gallery.add_or_update(name, embeddings, sample_face_bgr=first_face)
        return len(embeddings), record

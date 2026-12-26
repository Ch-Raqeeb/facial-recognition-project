"""
Shared helper functions used across preprocessing, training, testing, and the web server.

Keeping face detection and image preprocessing in one place guarantees that
training, testing, and live webcam frames always see the exact same input format.
"""

from pathlib import Path
import cv2
import numpy as np
import torch

# Base paths (calculated relative to this file so scripts work from any folder)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
LFW_RAW_DIR = DATA_DIR / "lfw_home" / "lfw_funneled"
CROPPED_DIR = DATA_DIR / "cropped_faces"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = PROJECT_ROOT / "saved_models"
YUNET_MODEL_PATH = MODELS_DIR / "detector" / "face_detection_yunet_2023mar.onnx"

# Shared image settings (saved inside every model checkpoint too)
IMAGE_SIZE = 96          # 96x96 RGB faces train quickly on CPU and keep facial details
NORM_MEAN = 0.5          # Used to shift pixel values from [0, 1] into [-1, 1]
NORM_STD = 0.5


def get_device():
    """Return 'cuda' if an NVIDIA GPU is available, otherwise fall back to 'cpu'."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class FaceDetector:
    """
    Wrapper around OpenCV's YuNet face detector (with Haar Cascade fallback).

    IMPORTANT RULE CHECK:
    This class is ONLY used to locate and crop face bounding boxes.
    It does NOT generate embeddings or recognize anyone's identity.
    All recognition is done by our own PyTorch Siamese CNN.
    """

    def __init__(self, method="yunet", min_face_size=36, score_threshold=0.72):
        self.method = method
        self.min_face_size = min_face_size
        self.score_threshold = score_threshold
        self._yunet = None
        self._haar = None

        # Try loading YuNet first because it handles tilted faces and dim lighting well
        if method == "yunet" and YUNET_MODEL_PATH.exists():
            self._yunet = cv2.FaceDetectorYN.create(
                str(YUNET_MODEL_PATH),
                "",
                (320, 320),
                score_threshold=self.score_threshold,
                nms_threshold=0.30,
                top_k=500,
            )
        else:
            # Simple built-in OpenCV Haar Cascade fallback if YuNet file is missing or requested
            self.method = "haar"
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self._haar = cv2.CascadeClassifier(cascade_path)

    def detect(self, bgr_image, padding_ratio=0.08):
        """
        Detect faces in a BGR OpenCV image.

        Returns a list of (x, y, width, height) tuples clamped inside the image.
        A small padding margin keeps the chin and forehead inside the crop.
        """
        if bgr_image is None or bgr_image.size == 0:
            return []

        img_h, img_w = bgr_image.shape[:2]
        raw_boxes = []

        if self.method == "yunet" and self._yunet is not None:
            # YuNet expects (width, height) order
            self._yunet.setInputSize((img_w, img_h))
            _, detections = self._yunet.detect(bgr_image)
            if detections is not None:
                for det in detections:
                    x, y, w, h = det[:4]
                    raw_boxes.append((float(x), float(y), float(w), float(h)))
        else:
            gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
            found = self._haar.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(self.min_face_size, self.min_face_size),
            )
            for (x, y, w, h) in found:
                raw_boxes.append((float(x), float(y), float(w), float(h)))

        clean_boxes = []
        for x, y, w, h in raw_boxes:
            # Add gentle padding around the detected face so features aren't clipped
            pad_x = w * padding_ratio
            pad_y = h * padding_ratio

            x1 = max(0, int(round(x - pad_x)))
            y1 = max(0, int(round(y - pad_y)))
            x2 = min(img_w, int(round(x + w + pad_x)))
            y2 = min(img_h, int(round(y + h + pad_y)))

            box_w = x2 - x1
            box_h = y2 - y1
            if box_w >= self.min_face_size and box_h >= self.min_face_size:
                clean_boxes.append((x1, y1, box_w, box_h))

        return clean_boxes

    def pick_largest(self, bgr_image, padding_ratio=0.08):
        """Helper that returns only the biggest face box, or None if no face is found."""
        boxes = self.detect(bgr_image, padding_ratio=padding_ratio)
        if not boxes:
            return None
        return max(boxes, key=lambda b: b[2] * b[3])


def crop_face(bgr_image, box):
    """Safely slice a face region out of a BGR image using (x, y, w, h)."""
    x, y, w, h = box
    return bgr_image[y:y + h, x:x + w]


def preprocess_face(face_bgr, image_size=IMAGE_SIZE):
    """
    Convert a cropped BGR face image into a normalized PyTorch tensor (3, H, W).

    Steps:
      1. Resize to (image_size, image_size)
      2. Convert OpenCV BGR colors to standard RGB
      3. Scale pixel values from [0, 255] to [0, 1]
      4. Normalize to [-1, 1] using (pixel - 0.5) / 0.5
      5. Rearrange dimensions from (H, W, C) to PyTorch's (C, H, W)
    """
    resized = cv2.resize(face_bgr, (image_size, image_size), interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    arr = rgb.astype(np.float32) / 255.0
    arr = (arr - NORM_MEAN) / NORM_STD
    tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    return tensor


def resolve_lfw_dir(custom_path=None):
    """
    Locate the extracted lfw_funneled folder.
    Checks --data-dir argument first, then data/lfw_home/lfw_funneled.
    """
    if custom_path:
        path = Path(custom_path)
        if (path / "lfw_funneled").exists():
            return path / "lfw_funneled"
        return path
    return LFW_RAW_DIR

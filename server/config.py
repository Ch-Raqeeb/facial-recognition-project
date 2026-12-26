"""
Central configuration for the FastAPI backend.

Keeping paths and default knobs in one file makes it easy to adjust settings
during testing or live demo/viva (e.g., changing frame_skip or threshold).
"""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT_DIR / "saved_models"
OUTPUTS_DIR = ROOT_DIR / "outputs"
WEB_DIR = ROOT_DIR / "web"
GALLERY_DIR = ROOT_DIR / "enrolled_gallery"
GALLERY_FILE = GALLERY_DIR / "people_db.json"

# Preferred trained model order (first file found is loaded automatically)
MODEL_CANDIDATES = [
    MODELS_DIR / "siamese_hard.pt",
    MODELS_DIR / "siamese_semi.pt",
    MODELS_DIR / "siamese_easy.pt",
]

# Safety limit for uploaded video processing on CPU laptops
MAX_VIDEO_FRAMES = 2400
MAX_SAMPLES_PER_PERSON = 20

# Live runtime settings (can be changed through /config without restarting)
RUNTIME_CONFIG = {
    "threshold": 0.65,        # Max Euclidean distance to accept a known identity
    "frame_skip": 3,          # Run the Siamese model every Nth frame (2 to 4 recommended)
    "match_method": "centroid",  # 'centroid' or '1nn'
}

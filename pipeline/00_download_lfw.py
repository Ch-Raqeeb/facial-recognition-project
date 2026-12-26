"""
Step 0: Download the LFW (Labeled Faces in the Wild) dataset.

Uses scikit-learn's built-in fetcher to download and extract the raw
lfw_funneled folder inside data/lfw_home/.
The data/ folder is listed in .gitignore so it is never pushed to GitHub.
"""

from pathlib import Path
from sklearn.datasets import fetch_lfw_people
from face_utils import DATA_DIR, LFW_RAW_DIR


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    lfw_home = DATA_DIR / "lfw_home"

    if LFW_RAW_DIR.exists() and any(LFW_RAW_DIR.iterdir()):
        print(f"LFW is already downloaded at: {LFW_RAW_DIR}")
        return

    print("Downloading LFW dataset (~230 MB). Please wait...")
    # download_if_missing=True saves the extracted folders under data/lfw_home/lfw_funneled
    fetch_lfw_people(data_home=str(lfw_home), funneled=True, download_if_missing=True)
    print(f"Download complete! Raw images are inside: {LFW_RAW_DIR}")


if __name__ == "__main__":
    main()

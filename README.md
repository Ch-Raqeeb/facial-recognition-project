# VisionID — End-to-End Facial Recognition System on LFW

An end-to-end facial recognition web application built from scratch in **PyTorch** (Residual Siamese CNN with custom Triplet Loss), evaluated in a **separate testing script**, served via **FastAPI**, and presented in a clean **HTML / JavaScript / jQuery / Bootstrap 5 / custom CSS** interface.

- **Course:** Artificial Neural Network & Deep Learning (Lab) — Semester Project
- **Institution:** Institute of Space Technology, Islamabad (Department of Computing)
- **GitHub Naming Note:** Push this folder to a repository named **exactly** `facial-recognition-project`.
- **Rules Compliance:**
  - No ready-made recognition models (`FaceNet`, `DeepFace`, `InsightFace`, `face_recognition`, `facenet-pytorch`) are used.
  - **OpenCV YuNet** (with Haar Cascade fallback) is used **only** to detect and crop face bounding boxes.
  - Frontend uses **only** HTML, JavaScript, jQuery, Bootstrap 5, and custom CSS (no React, Vue, Angular, Streamlit, or Gradio).

---

## Folder Structure

```text
facial-recognition-project/
├── pipeline/
│   ├── __init__.py
│   ├── face_utils.py              # Shared FaceDetector (YuNet/Haar) + preprocess_face()
│   ├── 00_download_lfw.py         # Downloads raw LFW dataset into data/lfw_home/
│   ├── 01_explore_lfw.py          # Part A1: LFW EDA & imbalance plots
│   ├── 02_split_identities.py     # Part A2: Disjoint 75 / 12.5 / 12.5 identity split
│   ├── 03_crop_faces.py           # Pre-crops LFW faces to 96x96 with gentle padding
│   ├── triplet_data.py            # Part A3: Custom PyTorch LFWTripletDataset + preview tool
│   ├── siamese_net.py             # Part B1: Residual Siamese CNN (shared weights, L2-norm)
│   ├── triplet_loss.py            # Part A4/B2: Custom Triplet Loss + easy/semi/hard mining
│   ├── 04_train_model.py          # Part B3/B4: Training loop, curves & full checkpoint save
│   ├── 05_evaluate_model.py       # Part C: Standalone evaluation script (no training code)
│   └── 06_compare_strategies.py   # Part A4: 4-panel easy vs semi-hard vs hard comparison
├── server/
│   ├── __init__.py
│   ├── config.py                  # Paths, model candidates & live default settings
│   ├── gallery_store.py           # JSON gallery store (centroids + 1-NN samples + avatars)
│   ├── recognizer.py              # Loads trained model once at startup & matches faces
│   └── app.py                     # FastAPI routes + /ws/live real-time WebSocket stream
├── web/
│   ├── index.html                 # 5-tab UI (Image, Video, Webcam, Enrol, Gallery)
│   ├── styles.css                 # Custom Navy/Teal dashboard styling
│   └── client.js                  # jQuery, Canvas overlays, smooth tracking, error alerts
├── saved_models/
│   └── detector/
│       └── face_detection_yunet_2023mar.onnx   # Face detector ONLY (no recognition)
├── outputs/                       # Generated EDA, training, evaluation & comparison plots
├── .gitignore                     # Ignores data/, venv/, enrolled_gallery/, __pycache__/
├── requirements.txt
├── VIVA_GUIDE.md                  # Easy viva explanation & quick modification guide
└── README.md
```

*(The `data/` and `enrolled_gallery/` folders are excluded via `.gitignore` so the dataset and personal enrolment photos are never pushed to GitHub.)*

---

## How to Install

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Step-by-Step: Data Preparation & Training

If you already have `lfw_funneled` extracted elsewhere, pass `--lfw-dir <path>` to steps 1–3 instead of downloading again.

```powershell
# 1. Download LFW into data/lfw_home/
python pipeline/00_download_lfw.py

# 2. Explore dataset & generate imbalance plots (outputs/eda_*.png)
python pipeline/01_explore_lfw.py

# 3. Create disjoint train / val / test split by person (outputs/identity_splits.json)
python pipeline/02_split_identities.py

# 4. Crop detected faces to 96x96 (data/cropped_faces/)
python pipeline/03_crop_faces.py

# Optional: save a sample grid of anchor-positive-negative triplets
python pipeline/triplet_data.py

# 5. Train all three triplet mining strategies (saves saved_models/siamese_*.pt)
python pipeline/04_train_model.py --mining easy --epochs 25 --emb-size 64 --margin 0.30
python pipeline/04_train_model.py --mining semi --epochs 25 --emb-size 64 --margin 0.30
python pipeline/04_train_model.py --mining hard --epochs 25 --emb-size 64 --margin 0.30
```

---

## How to Test (Separate Script — No Training Code)

```powershell
python pipeline/05_evaluate_model.py --model saved_models/siamese_easy.pt --gallery 2
python pipeline/05_evaluate_model.py --model saved_models/siamese_semi.pt --gallery 2
python pipeline/05_evaluate_model.py --model saved_models/siamese_hard.pt --gallery 2

# Combined 4-panel comparison across all three mining modes
python pipeline/06_compare_strategies.py
```

---

## How to Run the Full Web App

```powershell
uvicorn server.app:app --reload
```

Open **`http://127.0.0.1:8000`** in your browser:
1. Open the **Enrol Person** tab, enter your name, and upload clear photos or click **Capture 6 Webcam Shots**.
2. Open **Gallery** to view, search, or remove enrolled people.
3. Switch between **Image Scan**, **Video Scan**, and **Live Webcam**.
4. Adjust **Match Threshold**, **Frame Skip Interval (1–8)**, and **Matching Method (Class Centroids vs 1-NN)** live from the sidebar without restarting the server.

---

## Design Choices & Justifications

- **Residual Siamese CNN (`FaceEmbedder`):** Uses 4 stages of residual blocks (`32 -> 64 -> 128 -> 256`) with `BatchNorm`, `LeakyReLU(0.1)`, `Dropout(0.2)`, global average pooling, and L2 normalization. Skip connections stabilize gradient flow compared to plain stacked convolutions.
- **Embedding Size (`64`):** Compact enough to reduce overfitting on LFW (where most people have very few photos) and fast for real-time CPU distance calculations while still separating thousands of identities on a unit sphere.
- **Margin (`0.30`):** Because embeddings are L2-normalized, Euclidean distances lie strictly in `[0, 2]`. A margin of `0.30` enforces a clear gap between same-person pairs and different-person pairs without destabilizing hard mining.
- **Image Size (`96x96`):** Keeps important facial geometry (eyes, nose, jaw) while training significantly faster on a standard laptop CPU.
- **Gallery Matching (`Class Centroids` vs `1-NN`):** `05_evaluate_model.py` compares both methods quantitatively, and the live app supports switching between them on the fly. Class centroids are the default because averaging multiple photos reduces noise from single blurry/dim frames and keeps comparison cost constant per person.
- **Frame Skipping (`frame_skip = 3` default, configurable `1–8`):** Running detection + embedding inference every 3rd frame keeps CPU usage smooth while the frontend interpolates face boxes smoothly across the frames in between.

---

## Results

*(Fill this table with your exact generated numbers from `outputs/eda_summary.json`, `outputs/eval_report_*.json`, and `outputs/mining_comparison.png` after running training & evaluation.)*

| Mining Mode | Val Threshold | Verif Accuracy | ROC AUC | EER | Centroid Rank-1 | 1-NN Rank-1 | Unknown Rejection |
|---|---:|---:|---:|---:|---:|---:|---:|
| Easy | — | — | — | — | — | — | — |
| Semi-hard | — | — | — | — | — | — | — |
| Hard | — | — | — | — | — | — | — |

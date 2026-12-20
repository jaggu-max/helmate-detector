# YOLOv8 Helmet Detection

A real-time AI helmet detection system supporting **PC webcam** (`webcam.py`), **mobile phone browser via QR code** (`phone_app.py`), and **public internet sharing via Cloudflare Tunnel**.

It provides two operating modes:
- **TEST MODE (All People):** Detects helmet usage for all people in the frame (pedestrians, indoor webcam, riders).
- **REAL-WORLD MODE (Riders):** Filters detections to people riding a **bicycle** or **motorcycle**.

**Bounding Box Colors:**
- **Green:** `With Helmet`
- **Red:** `Without Helmet`
- **Yellow:** `Helmet Status Unknown` (when no detection passes the confidence threshold)

---

## 1. Trained Model Checkpoints

All three trained YOLOv8 helmet detection checkpoints are stored under `runs/detect/`:

| Model Checkpoint Path | Role & Usage |
| :--- | :--- |
| `runs/detect/helmet_detection/weights/best.pt` | **Real-World Mode** road-rider detector (used by `webcam.py`, `phone_app.py`, `predict.py`, and `system_check.py`) |
| `runs/detect/test_helmet_detection/weights/best.pt` | **Trial Mode** detector (used by `webcam.py` and `phone_app.py` for all-people detection) |
| `runs/detect/runs/detect/test_helmet_detection_combined/weights/best.pt` | **Combined fine-tuned checkpoint** trained across `trial_dataset_ready` + `VOC2028` (`combined_dataset_ready`) |

Additional model files used by the pipeline:
- `yolov8n.pt` — COCO-pretrained YOLOv8 Nano scene detector (`person`, `bicycle`, `motorcycle`).
- `runs/head_classifier/best_head_cls.pt` — Optional stage-2 head-crop classifier loaded by `webcam.py` when present.

---

## 2. Frameworks, ML Models, and Tools Used

- **Python 3.11** — Core runtime.
- **PyTorch (`torch`)** — Deep learning backend for training and CPU inference.
- **Ultralytics YOLOv8 (`ultralytics`)** — Object detection framework for training, validation, and inference.
- **OpenCV (`opencv-python`)** — Webcam capture, image resizing/padding, desktop GUI mode menu, bounding-box rendering, and QR window display.
- **NumPy & Pillow (`pillow`)** — Numerical operations and image handling.
- **PyYAML & Matplotlib** — Dataset configuration parsing and evaluation plots.
- **Flask (`flask`)** — Web server powering the mobile/browser interface (`phone_app.py`).
- **QR Code (`qrcode`)** — Generates scannable QR codes for connecting a phone on the same Wi-Fi.
- **Cryptography (`cryptography`)** — Generates a local self-signed SSL certificate (`.ssl_cert/`) for local mobile HTTPS camera access.
- **Cloudflare Tunnel (`cloudflared`)** — Creates a free, stable public `https://` link to share the app over the internet.
- **Git LFS (`git-lfs`)** — Tracks and downloads the large `.pt` model checkpoints without requiring retraining.

---

## 3. How the System Works

1. **Scene Detection (`yolov8n.pt`):** Detects `person` boxes (and `bicycle`/`motorcycle` boxes in Real-World Mode). In Real-World Mode, `is_rider()` keeps only people associated with a bicycle or motorcycle.
2. **Multi-Scale Helmet Inference (`classify_people`):**
   - Distant/regular people (`person_height / frame_height < 0.45`) are analyzed at **`1.0x`** full frame.
   - Close-up people (`person_height / frame_height >= 0.45`) are analyzed on a **`0.25x` letterboxed frame** so close-up webcam/phone faces match the head scale in the training data.
3. **Head Association & Confidence Filtering:** Each helmet/no-helmet detection (`HELMET_CONFIDENCE = 0.45`) is matched to the closest person's upper 45% head region (`box_center_in_head()`). Missing or low-confidence detections are shown as **Unknown** instead of assuming no helmet.
4. **Fast Mobile Upload:** In `phone_app.py`, uploaded or captured phone photos are resized in the browser to `640px` wide (~35 KB JPEG) before sending to `/api/detect` so analysis completes in under a second.

---

## 4. Datasets & Project Structure

### Datasets
- **`Helmet Detection_YOLOv8.v1i.yolov8/`** — Original Roboflow YOLOv8 dataset (`0 = With Helmet`, `1 = Without Helmet`).
- **`trial_dataset_ready/`** — Prepared by `prepare_trial_dataset.py` (`0 = without_helmet`, `1 = with_helmet`): `train`: 1,216 images / 2,505 boxes, `val`: 372 images / 660 boxes, `test`: 149 images / 274 boxes.
- **`VOC2028/`** — Pascal VOC XML safety-helmet dataset (7,581 images).
- **`combined_dataset_ready/`** — Prepared by `prepare_combined_dataset.py`, merging `trial_dataset_ready` with 1,200 balanced `VOC2028` samples (`train`: 2,216 images / 15,882 boxes, `val`: 572 images / 3,475 boxes, `test`: 149 images / 274 boxes).

### Files
| File | Description |
| :--- | :--- |
| `webcam.py` | PC desktop app with mode selection UI, live webcam detection, and FPS display |
| `phone_app.py` | Mobile web server & QR code app supporting live camera (front/back flip), camera capture, and gallery upload |
| `predict.py` | Single-image prediction script using `runs/detect/helmet_detection/weights/best.pt` |
| `train_test_model.py` | Validates `trial_dataset_ready`, trains the 3-epoch CPU demo model, and prints `val`/`test` metrics |
| `prepare_trial_dataset.py` | Converts `Helmet Detection_YOLOv8.v1i.yolov8` into `trial_dataset_ready/` |
| `prepare_combined_dataset.py` | Merges `trial_dataset_ready` and `VOC2028` into `combined_dataset_ready/` |
| `train.py` | Original 30-epoch training script for Real-World Mode (`helmet_detection`) |
| `system_check.py` | Verifies Python, PyTorch, CUDA, Ultralytics, OpenCV, and `helmet_detection` model availability |
| `test_installation.py` | Quick library import test (`torch`, `cv2`, `ultralytics`) |
| `requirements.txt` | Core Python package dependencies |

---

## 5. Windows Installation & Model Download (Git LFS)

### Step 1: Install Git LFS and Download the Repository + Models
Install Git LFS on Windows (using `winget` or from [git-lfs.com](https://git-lfs.com/)):
```powershell
winget install --id GitHub.GitLFS -e --accept-package-agreements --accept-source-agreements
git lfs install
```

Clone the repository and pull all `.pt` model checkpoints without retraining:
```powershell
git clone <your-repo-url>
cd "helmate detector"
git lfs pull
```

### Step 2: Install Python Dependencies
```powershell
pip install -r requirements.txt
pip install flask qrcode cryptography
python test_installation.py
python system_check.py
```

---

## 6. How to Run (Windows PowerShell)

### Option A: Run on PC (Desktop Webcam)
```powershell
python webcam.py
```
- Press **`1`** (or click **TEST MODE**) for all people.
- Press **`2`** (or click **REAL-WORLD MODE**) for bicycle/motorcycle riders.
- Press **`M`** to return to the mode menu, or **`Q`** / **`Esc`** to quit.

### Option B: Run on Phone (Same Wi-Fi QR Code Scanner)
```powershell
python phone_app.py
```
1. Connect your phone to the **same Wi-Fi** as your PC.
2. Scan the QR code shown in the **Scan QR Code - Helmet Detector** window (or in the terminal) to open `https://<your-pc-ip>:5000`.
3. If your phone browser shows a self-signed certificate warning, tap **Advanced → Proceed** (required for live camera access).
4. Choose **Test Mode (All People)** or **Real-World (Riders)**, then use **Start Live Camera**, **Camera: Back/Front (Flip)**, **Take Photo**, or **Upload from Gallery**.
5. Press **`Q`** in the PC QR window to stop the server.

### Option C: Share Online with Anyone (Public Cloudflare HTTPS Link)
Install Cloudflare Tunnel once:
```powershell
winget install --id Cloudflare.cloudflared -e --accept-package-agreements --accept-source-agreements
```

Start the public link in two PowerShell terminals:
1. **Terminal 1** — start the server in HTTP headless mode:
   ```powershell
   python phone_app.py --http --headless
   ```
2. **Terminal 2** — start the Cloudflare Tunnel:
   ```powershell
   & "C:\Program Files (x86)\cloudflared\cloudflared.exe" tunnel --url http://127.0.0.1:5000
   ```
3. Copy and share the **`https://....trycloudflare.com`** link printed in Terminal 2. Keep both terminals open while the link is in use.

### Option D: Single-Image Prediction & Optional Retraining
```powershell
python predict.py
python train_test_model.py
```

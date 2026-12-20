# YOLOv8 Helmet Detection

A real-time AI helmet detection application that runs on a **PC webcam**, a **mobile phone browser via QR code**, or **over the internet via a public Cloudflare HTTPS link**.

It supports two operating modes:
- **TEST MODE (All People):** Detects helmet usage for every person in the frame (pedestrians, indoor webcam, riders).
- **REAL-WORLD MODE (Riders):** Filters detections to people riding a **bicycle** or **motorcycle**.

**Bounding Box Colors:**
- **Green:** `With Helmet`
- **Red:** `Without Helmet`
- **Yellow:** `Helmet Status Unknown` (when no helmet/no-helmet detection passes the confidence threshold)

---

## 1. Frameworks, ML Models, and Tools Used

### Frameworks & Libraries
- **Python 3.11** — Core programming language.
- **PyTorch (`torch`)** — Deep learning backend for training and CPU inference.
- **Ultralytics YOLOv8 (`ultralytics`)** — Object detection framework used for training, validation, and real-time inference.
- **OpenCV (`opencv-python`)** — Webcam capture, image resizing/padding, desktop GUI mode menu, bounding-box drawing, and QR window display.
- **NumPy & Pillow (`pillow`)** — Numerical operations and image handling.
- **PyYAML & Matplotlib** — Dataset configuration parsing and training/evaluation plots.
- **Flask (`flask`)** — Lightweight web server powering the mobile/browser interface (`phone_app.py`).
- **QR Code (`qrcode`)** — Generates a scannable QR code for connecting a phone on the same Wi-Fi.
- **Cryptography (`cryptography`)** — Generates a local self-signed SSL certificate (`.ssl_cert/`) so phone browsers allow live camera access over local HTTPS.
- **Cloudflare Tunnel (`cloudflared`)** — Creates a free, stable public `https://` URL to share the app with anyone on any network.

### Machine Learning Models
1. **`yolov8n.pt` (YOLOv8 Nano — COCO Pretrained)**
   - Acts as the **scene detector** to find `person`, `bicycle`, and `motorcycle` bounding boxes.
2. **`runs/detect/test_helmet_detection/weights/best.pt` (Trial Mode Model)**
   - Custom-trained 2-class YOLOv8 Nano helmet detector (`0: without_helmet`, `1: with_helmet`) trained on `trial_dataset_ready` and fine-tuned on `combined_dataset_ready`.
3. **`runs/detect/helmet_detection/weights/best.pt` (Real-World Mode Model)**
   - Dedicated road-rider checkpoint used by Real-World Mode (not tracked in Git; generated via `train.py` or placed at this path).

---

## 2. How the System Works

1. **Scene Detection (`yolov8n.pt`):** Locates all `person` boxes (and `bicycle`/`motorcycle` boxes in Real-World Mode). In Real-World Mode, `is_rider()` keeps only people associated with a bicycle or motorcycle.
2. **Multi-Scale Helmet Detection (`classify_people`):**
   - Distant/regular people (`person_height / frame_height < 0.45`) are analyzed at **`1.0x`** full frame.
   - Close-up people (`person_height / frame_height >= 0.45`) are analyzed on a **`0.25x` letterboxed frame** so close-up webcam/phone faces match the head scale in the training dataset.
3. **Head Association & Confidence Filtering:** Each helmet/no-helmet detection (`HELMET_CONFIDENCE = 0.50`) is matched to the closest person's upper 45% head region (`box_center_in_head()`). Missing or low-confidence detections are marked **Unknown** instead of assuming no helmet.
4. **Fast Mobile Upload:** In `phone_app.py`, uploaded or captured phone photos are resized in the browser to `640px` wide (~35 KB JPEG) before uploading so analysis completes in under a second.

---

## 3. Datasets & Training

- **`Helmet Detection_YOLOv8.v1i.yolov8/`** — Original Roboflow YOLOv8 dataset (`0 = With Helmet`, `1 = Without Helmet`).
- **`trial_dataset_ready/`** — Prepared by `prepare_trial_dataset.py` with remapped classes (`0 = without_helmet`, `1 = with_helmet`):
  - `train`: 1,216 images / 2,505 boxes
  - `val`: 372 images / 660 boxes
  - `test`: 149 images / 274 boxes
- **`VOC2028/`** — Pascal VOC XML safety-helmet dataset (7,581 images; `person` → `0: without_helmet`, `hat` → `1: with_helmet`).
- **`combined_dataset_ready/`** — Prepared by `prepare_combined_dataset.py`, merging `trial_dataset_ready` with 1,200 balanced `VOC2028` samples (`train`: 2,216 images / 15,882 boxes, `val`: 572 images / 3,475 boxes, `test`: 149 images / 274 boxes).

---

## 4. Project Folders & Files

### Folders
| Folder | Description |
| :--- | :--- |
| `trial_dataset_ready/` | Validated YOLOv8 dataset (`train`, `val`, `test`, `data.yaml`) |
| `combined_dataset_ready/` | Combined `trial_dataset_ready` + `VOC2028` dataset used for fine-tuning |
| `Helmet Detection_YOLOv8.v1i.yolov8/` | Raw Roboflow dataset source |
| `VOC2028/` | Raw Pascal VOC XML helmet dataset |
| `helmet detection test dataset/` | Legacy dataset `data.yaml` configuration |
| `runs/` | Training logs, evaluation metrics, plots, and saved model weights (`best.pt`) |
| `.ssl_cert/` | Auto-generated self-signed SSL files (`cert.pem`, `key.pem`) for local phone HTTPS |

### Files
| File | Description |
| :--- | :--- |
| `webcam.py` | PC desktop app with mode selection UI, live webcam detection, and FPS display |
| `phone_app.py` | Mobile web server & QR code app supporting live camera (front/back flip), camera capture, and gallery upload |
| `train_test_model.py` | Validates `trial_dataset_ready`, trains the 3-epoch CPU demo model, and prints `val`/`test` metrics |
| `prepare_trial_dataset.py` | Converts `Helmet Detection_YOLOv8.v1i.yolov8` into `trial_dataset_ready/` |
| `prepare_combined_dataset.py` | Merges `trial_dataset_ready` and `VOC2028` into `combined_dataset_ready/` |
| `train.py` | Original 30-epoch training script for Real-World Mode (`helmet_detection`) |
| `predict.py` | Single-image inference example (`test_bike.png`) |
| `system_check.py` | Verifies Python, PyTorch, CUDA, Ultralytics, OpenCV, and model availability |
| `test_installation.py` | Quick library import test (`torch`, `cv2`, `ultralytics`) |
| `requirements.txt` | Core Python package dependencies |
| `yolov8n.pt` | Pretrained YOLOv8 Nano weights |

---

## 5. Step-by-Step Guide: How to Run

### Step 1: First-Time Setup
Open PowerShell in the project folder and install the required packages:
```powershell
cd "C:\VS CODE PROJECTS\helmate detector"
pip install -r requirements.txt
pip install flask qrcode cryptography
python test_installation.py
```

---

### Option A: Run on PC (Desktop Webcam)
```powershell
cd "C:\VS CODE PROJECTS\helmate detector"
python webcam.py
```
1. A **Helmet Detection - Choose Mode** window opens.
2. Press **`1`** (or click **TEST MODE**) for all people, or **`2`** (or click **REAL-WORLD MODE**) for riders.
3. Press **`M`** to return to the mode menu, or **`Q`** / **`Esc`** to quit.

---

### Option B: Run on Phone (Same Wi-Fi QR Code Scanner)
```powershell
cd "C:\VS CODE PROJECTS\helmate detector"
python phone_app.py
```
1. Connect your phone to the **same Wi-Fi** as your PC.
2. Scan the QR code displayed in the **Scan QR Code - Helmet Detector** window (or in the terminal) to open `https://<your-pc-ip>:5000`.
3. If your phone browser shows a self-signed certificate warning, tap **Advanced → Proceed** (required for live camera access).
4. In the mobile web page:
   - Choose **Test Mode (All People)** or **Real-World (Riders)**.
   - Tap **Start Live Camera** for real-time detection, and **Camera: Back (Flip)** / **Camera: Front (Flip)** to switch cameras.
   - Or use **Take Photo** / **Upload from Gallery** to test individual images.
5. Press **`Q`** in the PC QR window to stop the server.

---

### Option C: Share Online with Anyone (Public Cloudflare HTTPS Link)
Use this to share the app with someone on a different network (e.g., a teacher, friend, or reviewer).

**One-time install of Cloudflare Tunnel (`cloudflared`):**
```powershell
winget install --id Cloudflare.cloudflared -e --accept-package-agreements --accept-source-agreements
```

**Start the public link using 2 PowerShell terminals:**
1. **Terminal 1** — start the server in HTTP headless mode:
   ```powershell
   cd "C:\VS CODE PROJECTS\helmate detector"
   python phone_app.py --http --headless
   ```
   Wait until you see `* Running on http://127.0.0.1:5000`.

2. **Terminal 2** — start the Cloudflare Tunnel:
   ```powershell
   & "C:\Program Files (x86)\cloudflared\cloudflared.exe" tunnel --url http://127.0.0.1:5000
   ```
3. Copy the **`https://....trycloudflare.com`** URL printed in Terminal 2 and share it. Keep **both** terminals open while the link is in use.

---

### Optional: Re-train & Evaluate the Trial Model
```powershell
cd "C:\VS CODE PROJECTS\helmate detector"
python train_test_model.py
```
This validates `trial_dataset_ready`, trains the 3-epoch preliminary CPU model, saves weights to `runs/detect/test_helmet_detection/weights/best.pt`, and prints Precision, Recall, mAP50, mAP50-95, and Confusion Matrix metrics.

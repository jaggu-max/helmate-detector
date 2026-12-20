from datetime import datetime, timedelta, timezone
import ipaddress
from pathlib import Path
import socket
import sys
import threading

import cv2
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID
from flask import Flask, jsonify, render_template_string, request
import numpy as np
import qrcode
from ultralytics import YOLO

import webcam

ROOT = Path(__file__).resolve().parent
CERT_DIR = ROOT / ".ssl_cert"
PORT = 5000

app = Flask(__name__)
inference_lock = threading.Lock()

scene_model: YOLO | None = None
person_id: int = 0
bicycle_id: int = 1
motorcycle_id: int = 3
helmet_models: dict[str, tuple[YOLO, int, int]] = {}


def get_local_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("8.8.8.8", 80))
            return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def ensure_ssl_cert(local_ip: str) -> tuple[str, str]:
    CERT_DIR.mkdir(parents=True, exist_ok=True)
    cert_path = CERT_DIR / "cert.pem"
    key_path = CERT_DIR / "key.pem"

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name(
        [x509.NameAttribute(NameOID.COMMON_NAME, local_ip)]
    )
    now = datetime.now(timezone.utc)
    san_list: list[x509.GeneralName] = [
        x509.DNSName("localhost"),
        x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
    ]
    try:
        san_list.append(x509.IPAddress(ipaddress.ip_address(local_ip)))
    except ValueError:
        pass

    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5))
        .not_valid_after(now + timedelta(days=365))
        .add_extension(x509.SubjectAlternativeName(san_list), critical=False)
        .sign(key, hashes.SHA256())
    )

    key_path.write_bytes(
        key.private_bytes(
            encoding=serialization.Encoding.PEM,
            format=serialization.PrivateFormat.TraditionalOpenSSL,
            encryption_algorithm=serialization.NoEncryption(),
        )
    )
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return str(cert_path), str(key_path)


def get_helmet_model(mode: str) -> tuple[YOLO, int, int]:
    if mode in helmet_models:
        return helmet_models[mode]

    model_path = (
        webcam.TEST_HELMET_MODEL_PATH
        if mode == "test"
        else webcam.ROAD_HELMET_MODEL_PATH
    )
    if not model_path.is_file():
        if mode == "road" and webcam.TEST_HELMET_MODEL_PATH.is_file():
            model_path = webcam.TEST_HELMET_MODEL_PATH
        else:
            raise FileNotFoundError(f"Model not found: {model_path}")

    model = YOLO(str(model_path))
    bundle = (
        model,
        webcam.class_id_for_name(model, "without_helmet"),
        webcam.class_id_for_name(model, "with_helmet"),
    )
    helmet_models[mode] = bundle
    return bundle


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no" />
  <title>Helmet Detector Mobile</title>
  <style>
    * { box-sizing: border-box; font-family: system-ui, -apple-system, sans-serif; }
    body { margin: 0; background: #0f172a; color: #f8fafc; display: flex; flex-direction: column; align-items: center; padding: 12px; }
    h1 { font-size: 1.2rem; margin: 6px 0 10px; color: #38bdf8; }
    .controls { display: flex; gap: 8px; flex-wrap: wrap; justify-content: center; margin-bottom: 10px; width: 100%; max-width: 560px; }
    button, label.btn {
      background: #1e293b; color: #f8fafc; border: 1px solid #334155;
      padding: 10px 14px; border-radius: 10px; font-size: 0.9rem; font-weight: 600; cursor: pointer;
    }
    button.active { background: #0284c7; border-color: #38bdf8; }
    button.primary { background: #16a34a; border-color: #22c55e; }
    button.stop { background: #dc2626; border-color: #ef4444; }
    input[type="file"] { display: none; }
    .stage { position: relative; width: 100%; max-width: 560px; background: #020617; border-radius: 12px; overflow: hidden; border: 1px solid #334155; min-height: 260px; display: flex; align-items: center; justify-content: center; }
    video, img#preview { width: 100%; display: block; }
    canvas#overlay { position: absolute; top: 0; left: 0; width: 100%; height: 100%; pointer-events: none; }
    .stats { display: flex; gap: 12px; margin-top: 10px; font-weight: 700; font-size: 0.95rem; flex-wrap: wrap; justify-content: center; }
    .green { color: #4ade80; }
    .red { color: #f87171; }
    .yellow { color: #facc15; }
    .status { margin-top: 8px; font-size: 0.85rem; color: #94a3b8; text-align: center; }
  </style>
</head>
<body>
  <h1>YOLOv8 Helmet Detection</h1>
  <div class="controls">
    <button id="btnTest" class="active" onclick="setMode('test')">Test Mode (All People)</button>
    <button id="btnRoad" onclick="setMode('road')">Real-World (Riders)</button>
  </div>
  <div class="controls">
    <button id="btnStart" class="primary" onclick="toggleCamera()">Start Live Camera</button>
    <button id="btnFlip" onclick="flipCamera()">Camera: Back (Flip)</button>
    <label class="btn" for="cameraInput">Take Photo</label>
    <input id="cameraInput" type="file" accept="image/*" capture="environment" onchange="handlePhoto(event)" />
    <label class="btn" for="galleryInput">Upload from Gallery</label>
    <input id="galleryInput" type="file" accept="image/*" onchange="handlePhoto(event)" />
  </div>

  <div class="stage">
    <video id="video" autoplay playsinline muted style="display:none;"></video>
    <img id="preview" style="display:none;" />
    <canvas id="overlay"></canvas>
  </div>

  <div class="stats">
    <span class="green">With Helmet: <span id="cWith">0</span></span>
    <span class="red">Without Helmet: <span id="cWithout">0</span></span>
    <span class="yellow">Unknown: <span id="cUnknown">0</span></span>
  </div>
  <div class="status" id="statusText">Tap "Start Live Camera" or "Take / Upload Photo"</div>

  <script>
    let mode = 'test';
    let stream = null;
    let running = false;
    let facingMode = 'environment';
    let loopToken = 0;
    let activeController = null;
    let isStarting = false;
    const video = document.getElementById('video');
    const preview = document.getElementById('preview');
    const overlay = document.getElementById('overlay');
    const ctx = overlay.getContext('2d');
    const captureCanvas = document.createElement('canvas');

    function setMode(nextMode) {
      mode = nextMode;
      document.getElementById('btnTest').classList.toggle('active', mode === 'test');
      document.getElementById('btnRoad').classList.toggle('active', mode === 'road');
    }

    function updateFlipButton() {
      document.getElementById('btnFlip').textContent =
        facingMode === 'environment' ? 'Camera: Back (Flip)' : 'Camera: Front (Flip)';
    }

    async function toggleCamera() {
      if (running) {
        stopCamera();
        return;
      }
      await startCamera();
    }

    function stopCamera() {
      running = false;
      loopToken++;
      if (activeController) {
        activeController.abort();
        activeController = null;
      }
      if (stream) {
        stream.getTracks().forEach(t => t.stop());
        stream = null;
      }
      video.pause();
      video.srcObject = null;
      video.style.display = 'none';
      ctx.clearRect(0, 0, overlay.width, overlay.height);
      document.getElementById('btnStart').textContent = 'Start Live Camera';
      document.getElementById('btnStart').className = 'primary';
      document.getElementById('statusText').textContent = 'Camera stopped.';
    }

    async function openCameraStream() {
      const devices = await navigator.mediaDevices.enumerateDevices();
      const videoDevices = devices.filter(d => d.kind === 'videoinput');
      const wantFront = facingMode === 'user';

      let matchedDevice = null;
      if (videoDevices.length > 1) {
        matchedDevice = videoDevices.find(d => {
          const label = (d.label || '').toLowerCase();
          return wantFront
            ? (label.includes('front') || label.includes('user') || label.includes('selfie'))
            : (label.includes('back') || label.includes('rear') || label.includes('environment'));
        });
        if (!matchedDevice) {
          matchedDevice = wantFront ? videoDevices[0] : videoDevices[videoDevices.length - 1];
        }
      }

      const attempts = [];
      if (matchedDevice && matchedDevice.deviceId) {
        attempts.push({ video: { deviceId: { exact: matchedDevice.deviceId }, width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
      }
      attempts.push({ video: { facingMode: { exact: facingMode }, width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
      attempts.push({ video: { facingMode: { ideal: facingMode }, width: { ideal: 640 }, height: { ideal: 480 } }, audio: false });
      attempts.push({ video: true, audio: false });

      let lastErr = null;
      for (const constraints of attempts) {
        try {
          return await navigator.mediaDevices.getUserMedia(constraints);
        } catch (err) {
          lastErr = err;
        }
      }
      throw lastErr || new Error('Unable to access camera');
    }

    async function startCamera() {
      if (isStarting) return;
      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        document.getElementById('statusText').textContent =
          'Live camera requires HTTPS (accept the browser security warning) or use "Take / Upload Photo".';
        return;
      }
      isStarting = true;
      stopCamera();
      document.getElementById('statusText').textContent = 'Starting camera...';
      try {
        await new Promise(res => setTimeout(res, 200));
        stream = await openCameraStream();
        preview.style.display = 'none';
        video.style.display = 'block';
        video.srcObject = stream;
        await new Promise(resolve => {
          if (video.readyState >= 1) {
            resolve();
          } else {
            video.onloadedmetadata = () => resolve();
          }
        });
        try {
          await video.play();
        } catch (playErr) {
          if (playErr.name !== 'AbortError') throw playErr;
        }
        running = true;
        const myToken = ++loopToken;
        document.getElementById('btnStart').textContent = 'Stop Camera';
        document.getElementById('btnStart').className = 'stop';
        document.getElementById('statusText').textContent =
          'Live detection running (' + (facingMode === 'user' ? 'Front' : 'Back') + ' camera)...';
        detectLoop(myToken);
      } catch (err) {
        stopCamera();
        document.getElementById('statusText').textContent =
          'Camera error: ' + err.message + '. Try "Take / Upload Photo".';
      } finally {
        isStarting = false;
      }
    }

    async function flipCamera() {
      facingMode = facingMode === 'environment' ? 'user' : 'environment';
      updateFlipButton();
      if (running) {
        await startCamera();
      } else {
        document.getElementById('statusText').textContent =
          'Selected ' + (facingMode === 'user' ? 'Front' : 'Back') + ' camera. Tap "Start Live Camera".';
      }
    }

    async function detectLoop(myToken) {
      while (running && myToken === loopToken) {
        if (video.videoWidth > 0 && video.videoHeight > 0) {
          captureCanvas.width = 640;
          captureCanvas.height = Math.round((video.videoHeight / video.videoWidth) * 640);
          captureCanvas.getContext('2d').drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
          const blob = await new Promise(res => captureCanvas.toBlob(res, 'image/jpeg', 0.8));
          if (running && myToken === loopToken) {
            await sendFrame(blob, video.clientWidth, video.clientHeight);
          }
        }
        await new Promise(res => setTimeout(res, 150));
      }
    }

    async function handlePhoto(event) {
      const file = event.target.files[0];
      if (!file) return;
      event.target.value = '';
      stopCamera();
      document.getElementById('statusText').textContent = 'Analyzing photo...';
      const objectUrl = URL.createObjectURL(file);
      preview.onload = async () => {
        const t0 = performance.now();
        const maxW = 640;
        const scale = preview.naturalWidth > maxW ? (maxW / preview.naturalWidth) : 1;
        captureCanvas.width = Math.max(1, Math.round(preview.naturalWidth * scale));
        captureCanvas.height = Math.max(1, Math.round(preview.naturalHeight * scale));
        captureCanvas.getContext('2d').drawImage(preview, 0, 0, captureCanvas.width, captureCanvas.height);
        const blob = await new Promise(res => captureCanvas.toBlob(res, 'image/jpeg', 0.8));
        const ok = await sendFrame(blob, preview.clientWidth, preview.clientHeight);
        URL.revokeObjectURL(objectUrl);
        if (ok) {
          const ms = Math.round(performance.now() - t0);
          document.getElementById('statusText').textContent = `Photo analyzed in ${ms} ms.`;
        }
      };
      preview.src = objectUrl;
      preview.style.display = 'block';
    }

    async function sendFrame(blob, displayW, displayH) {
      const form = new FormData();
      form.append('image', blob, 'frame.jpg');
      form.append('mode', mode);
      if (activeController) {
        activeController.abort();
      }
      activeController = new AbortController();
      try {
        const resp = await fetch('/api/detect', {
          method: 'POST',
          body: form,
          signal: activeController.signal
        });
        const data = await resp.json();
        if (data.error) {
          document.getElementById('statusText').textContent = data.error;
          return false;
        }
        drawBoxes(data, displayW, displayH);
        return true;
      } catch (err) {
        if (err.name !== 'AbortError') {
          document.getElementById('statusText').textContent = 'Server error: ' + err.message;
        }
        return false;
      }
    }

    function drawBoxes(data, displayW, displayH) {
      overlay.width = displayW;
      overlay.height = displayH;
      ctx.clearRect(0, 0, overlay.width, overlay.height);
      const sx = displayW / data.width;
      const sy = displayH / data.height;
      const colors = { with_helmet: '#22c55e', without_helmet: '#ef4444', unknown: '#eab308' };
      const names = { with_helmet: 'With Helmet', without_helmet: 'Without Helmet', unknown: 'Unknown' };

      for (const det of data.detections) {
        const [x1, y1, x2, y2] = det.box;
        const rx = x1 * sx, ry = y1 * sy, rw = (x2 - x1) * sx, rh = (y2 - y1) * sy;
        const color = colors[det.status] || '#eab308';
        ctx.strokeStyle = color;
        ctx.lineWidth = 3;
        ctx.strokeRect(rx, ry, rw, rh);
        const label = det.confidence !== null ? `${names[det.status]} ${det.confidence.toFixed(2)}` : names[det.status];
        ctx.font = 'bold 14px system-ui';
        ctx.fillStyle = color;
        ctx.fillText(label, rx + 4, Math.max(18, ry - 6));
      }
      document.getElementById('cWith').textContent = data.counts.with_helmet;
      document.getElementById('cWithout').textContent = data.counts.without_helmet;
      document.getElementById('cUnknown').textContent = data.counts.unknown;
    }
  </script>
</body>
</html>
"""


@app.route("/")
def index() -> str:
    return render_template_string(HTML_PAGE)


@app.route("/api/detect", methods=["POST"])
def detect():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    mode = request.form.get("mode", "test")
    if mode not in ("test", "road"):
        mode = "test"

    raw = np.frombuffer(request.files["image"].read(), np.uint8)
    frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if frame is None:
        return jsonify({"error": "Invalid image"}), 400

    h, w = frame.shape[:2]
    if min(h, w) > 720:
        scale = 720.0 / min(h, w)
        frame = cv2.resize(
            frame,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )

    with inference_lock:
        assert scene_model is not None
        helmet_model, wo_id, wi_id = get_helmet_model(mode)
        scene_classes = (
            [person_id]
            if mode == "test"
            else [person_id, bicycle_id, motorcycle_id]
        )
        scene_res = scene_model.predict(
            source=frame,
            conf=webcam.SCENE_CONFIDENCE,
            classes=scene_classes,
            imgsz=webcam.INFERENCE_SIZE,
            verbose=False,
        )[0]
        people: list[webcam.Person] = []
        vehicles: list[tuple[float, float, float, float]] = []
        for det in scene_res.boxes:
            cid = int(det.cls[0].item())
            box = tuple(float(v) for v in det.xyxy[0].tolist())
            conf = float(det.conf[0].item())
            if cid == person_id:
                people.append((box, conf))
            elif cid in (bicycle_id, motorcycle_id):
                vehicles.append(box)

        if mode == "road":
            people = [p for p in people if webcam.is_rider(p[0], vehicles)]

        classified = webcam.classify_people(
            frame, people, helmet_model, wo_id, wi_id
        )

    counts = {"with_helmet": 0, "without_helmet": 0, "unknown": 0}
    detections = []
    for p_box, _p_conf, status, h_conf in classified:
        counts[status] += 1
        detections.append(
            {"box": list(p_box), "status": status, "confidence": h_conf}
        )

    fh, fw = frame.shape[:2]
    return jsonify(
        {"detections": detections, "counts": counts, "width": fw, "height": fh}
    )


def show_qr_window(url: str) -> None:
    qr = qrcode.QRCode(border=2, box_size=8)
    qr.add_data(url)
    qr.make(fit=True)

    print("\nScan this QR code with your phone (same Wi-Fi):")
    qr.print_ascii(invert=True)
    print(f"\nPhone URL: {url}")
    print("Note: If your phone browser shows a certificate warning (self-signed HTTPS),")
    print("tap Advanced -> Proceed to open the live camera.\n")

    img = qr.make_image(fill_color="black", back_color="white").convert("RGB")
    qr_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    pad = 90
    canvas = np.full(
        (qr_bgr.shape[0] + pad, max(qr_bgr.shape[1], 460), 3), 255, dtype=np.uint8
    )
    x_off = (canvas.shape[1] - qr_bgr.shape[1]) // 2
    canvas[20 : 20 + qr_bgr.shape[0], x_off : x_off + qr_bgr.shape[1]] = qr_bgr
    cv2.putText(
        canvas,
        url,
        (20, qr_bgr.shape[0] + 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 0, 0),
        2,
    )
    cv2.putText(
        canvas,
        "Scan with phone camera | Press Q to stop server",
        (20, qr_bgr.shape[0] + 78),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (80, 80, 80),
        1,
    )

    win = "Scan QR Code - Helmet Detector"
    cv2.namedWindow(win)
    while True:
        cv2.imshow(win, canvas)
        key = cv2.waitKey(100) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
    cv2.destroyAllWindows()


def main() -> None:
    global scene_model, person_id, bicycle_id, motorcycle_id
    scene_src = (
        str(webcam.SCENE_MODEL_PATH)
        if webcam.SCENE_MODEL_PATH.is_file()
        else "yolov8n.pt"
    )
    scene_model = YOLO(scene_src)
    person_id = webcam.class_id_for_name(scene_model, "person")
    bicycle_id = webcam.class_id_for_name(scene_model, "bicycle")
    motorcycle_id = webcam.class_id_for_name(scene_model, "motorcycle")
    get_helmet_model("test")
    get_helmet_model("road")
    webcam._get_head_classifier()

    use_http = "--http" in sys.argv
    local_ip = get_local_ip()
    if use_http:
        ssl_context = None
        url = f"http://{local_ip}:{PORT}"
    else:
        cert_file, key_file = ensure_ssl_cert(local_ip)
        ssl_context = (cert_file, key_file)
        url = f"https://{local_ip}:{PORT}"

    server_thread = threading.Thread(
        target=lambda: app.run(
            host="0.0.0.0",
            port=PORT,
            ssl_context=ssl_context,
            threaded=True,
            use_reloader=False,
        ),
        daemon=True,
    )
    server_thread.start()
    if "--headless" in sys.argv:
        print(f"Headless server running at {url}")
        server_thread.join()
    else:
        show_qr_window(url)


if __name__ == "__main__":
    main()

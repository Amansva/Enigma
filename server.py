import json
import os
from datetime import datetime
import cv2
import numpy as np
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from ultralytics import YOLO

app = FastAPI(title="Enigma Pipe Inspection Server")

# Load custom crack model if present; otherwise fall back to standard YOLOv8n-seg
MODEL_PATH = os.getenv("CRACK_MODEL_PATH", "crack-yolov8.pt")
model = YOLO(MODEL_PATH) if os.path.exists(MODEL_PATH) else YOLO("yolov8n-seg.pt")

os.makedirs("inspections", exist_ok=True)
app.mount("/inspections", StaticFiles(directory="inspections"), name="inspections")

STEP_METERS = 0.50  # Calibrated distance per forward step
LOG_FILE = "inspections/mission_log.jsonl"


def preprocess_flash_frame(image_bytes: bytes) -> np.ndarray:
    """Applies CLAHE luminance equalization to reduce ESP32-CAM flash hotspot glare."""
    arr = np.frombuffer(image_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Invalid JPEG frame received")
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    return cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)


@app.get("/health")
def health_check():
    return {"status": "online", "model": MODEL_PATH if os.path.exists(MODEL_PATH) else "yolov8n-seg.pt"}


@app.post("/upload")
async def upload_batch(
    cycle: int = Form(...),
    mq2: int = Form(0),
    mq3: int = Form(0),
    mq7: int = Form(0),
    dist_cm: float = Form(0.0),
    ir_mask: int = Form(0),
    steps: int = Form(0),
    blocked: int = Form(0),
    image1: UploadFile = File(...),
    image2: UploadFile = File(...),
    image3: UploadFile = File(...),
):
    angles = {"0deg_left": image1, "90deg_center": image2, "180deg_right": image3}
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    report = {
        "timestamp": timestamp,
        "cycle": cycle,
        "steps_from_start": steps,
        "estimated_distance_m": round(steps * STEP_METERS, 2),
        "path_blocked": bool(blocked),
        "sensors": {
            "mq2_combustible": mq2,
            "mq3_voc": mq3,
            "mq7_co": mq7,
            "front_cm": dist_cm,
            "ir_mask": ir_mask,
        },
        "detections": {},
        "images": {},
    }

    for label, file in angles.items():
        raw = await file.read()
        frame = preprocess_flash_frame(raw)
        results = model.predict(source=frame, conf=0.25, verbose=False)
        report["detections"][label] = len(results[0].boxes)

        out_name = f"cycle_{cycle}_{label}.jpg"
        cv2.imwrite(os.path.join("inspections", out_name), results[0].plot())
        report["images"][label] = f"/inspections/{out_name}"

    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(report) + "\n")

    tag = "BLOCKED_SCAN" if blocked else f"STEP_{steps}"
    print(
        f"[{timestamp}] [Cycle {cycle} | {tag}] "
        f"MQ2={mq2} MQ3={mq3} MQ7={mq7} Dist={dist_cm}cm | Cracks={report['detections']}"
    )
    return {"status": "OK", "report": report}


@app.get("/reports")
def get_reports():
    if not os.path.exists(LOG_FILE):
        return []
    with open(LOG_FILE, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()][-20:][::-1]


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return """<!DOCTYPE html>
<html>
<head>
  <title>Enigma AI Inspection Dashboard</title>
  <style>
    body { font-family: sans-serif; background: #111; color: #eee; margin: 20px; }
    .card { background: #1c1c1c; border: 1px solid #333; border-radius: 8px; padding: 16px; margin-bottom: 18px; }
    .blocked { border-left: 6px solid #e74c3c; }
    .clear { border-left: 6px solid #2ecc71; }
    img { width: 31%; max-width: 340px; border-radius: 6px; margin-right: 1%; }
    .meta { color: #bbb; margin: 8px 0 12px; font-size: 14px; }
  </style>
</head>
<body>
  <h2>Enigma Pipe Inspection — Live AI & Gas Telemetry</h2>
  <div id="feed">Waiting for ESP32-CAM uploads...</div>
  <script>
    async function refresh() {
      const res = await fetch('/reports');
      const items = await res.json();
      if (!items.length) return;
      document.getElementById('feed').innerHTML = items.map(r => `
        <div class="card ${r.path_blocked ? 'blocked' : 'clear'}">
          <strong>Cycle #${r.cycle}</strong> (${r.timestamp}) —
          ${r.path_blocked ? '<span style="color:#e74c3c;">ROVER BLOCKED</span>' : 'Distance: ' + r.estimated_distance_m + ' m (Step ' + r.steps_from_start + ')'}
          <div class="meta">
            MQ-2: <b>${r.sensors.mq2_combustible}</b> |
            MQ-3: <b>${r.sensors.mq3_voc}</b> |
            MQ-7: <b>${r.sensors.mq7_co}</b> |
            Front Ultrasonic: <b>${r.sensors.front_cm} cm</b> |
            Detections: <b>L:${r.detections['0deg_left']} / C:${r.detections['90deg_center']} / R:${r.detections['180deg_right']}</b>
          </div>
          <img src="${r.images['0deg_left']}">
          <img src="${r.images['90deg_center']}">
          <img src="${r.images['180deg_right']}">
        </div>
      `).join('');
    }
    refresh();
    setInterval(refresh, 2500);
  </script>
</body>
</html>"""
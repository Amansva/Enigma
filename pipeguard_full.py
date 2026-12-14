import base64
import os
import subprocess
from datetime import datetime

os.environ["KERAS_BACKEND"] = "torch"  # must be set before "import keras"

import cv2
import joblib
import keras
import numpy as np
import torch
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from sklearn.ensemble import RandomForestClassifier
from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_fpn
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DCE_MODEL_PATH = os.path.join(BASE_DIR, "dce_model.keras")
PERSON_MODEL_PATH = os.path.join(BASE_DIR, "fasterrcnn_person_best.pth")
YOLO_MODEL_PATH = os.path.join(BASE_DIR, "yolo11n.pt")
GAS_MODEL_PATH = "gas_safety_model_mq257.pkl"
OUTPUT_DIR = os.path.abspath("integrated_outputs")
PERSON_CONF = 0.5
YOLO_CONF = 0.35
LOW_LIGHT_THRESHOLD = 80  # mean brightness (0-255); only darker frames are enhanced
ESP_SENSOR_CHANNEL = "mq2"  # which MQ sensor is wired to STM32 PA0: "mq2", "mq5" or "mq7"

# Sensor thresholds (STM32 12-bit ADC: 0 - 4095)
MQ2_SAFE_MAX = 1200   # Smoke / LPG
MQ5_SAFE_MAX = 1100   # Natural Gas / Methane
MQ7_SAFE_MAX = 1000   # Carbon Monoxide (CO)

os.makedirs(OUTPUT_DIR, exist_ok=True)
app = FastAPI(title="PipeGuard AI — Enterprise Pipeline & Gas Safety Console")

def get_or_train_gas_model():
    if os.path.exists(GAS_MODEL_PATH):
        return joblib.load(GAS_MODEL_PATH)
    rng = np.random.default_rng(42)
    safe = np.column_stack([
        rng.integers(150, MQ2_SAFE_MAX, 1000),
        rng.integers(150, MQ5_SAFE_MAX, 1000),
        rng.integers(120, MQ7_SAFE_MAX, 1000),
    ])
    unsafe = []
    for _ in range(1000):
        m = rng.integers(0, 4)
        if m == 0:
            row = [rng.integers(MQ2_SAFE_MAX, 4095), rng.integers(150, 2500), rng.integers(120, 2500)]
        elif m == 1:
            row = [rng.integers(150, 2500), rng.integers(MQ5_SAFE_MAX, 4095), rng.integers(120, 2500)]
        elif m == 2:
            row = [rng.integers(150, 2500), rng.integers(150, 2500), rng.integers(MQ7_SAFE_MAX, 4095)]
        else:
            row = [rng.integers(950, 2000), rng.integers(900, 2000), rng.integers(850, 1800)]
        unsafe.append(row)
    X = np.vstack([safe, np.array(unsafe)])
    y = np.concatenate([np.zeros(1000, dtype=int), np.ones(1000, dtype=int)])
    clf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X, y)
    joblib.dump(clf, GAS_MODEL_PATH)
    return clf

dce_model = keras.models.load_model(DCE_MODEL_PATH, compile=False)

person_model = fasterrcnn_mobilenet_v3_large_fpn(weights=None, weights_backbone=None, num_classes=2)
person_model.load_state_dict(torch.load(PERSON_MODEL_PATH, map_location="cpu", weights_only=True))
person_model.eval()

yolo_model = YOLO(YOLO_MODEL_PATH)
gas_model = get_or_train_gas_model()

state = {
    "timestamp": "Standby",
    "mq2": 320,
    "mq5": 290,
    "mq7": 250,
    "human_safe": True,
    "gas_confidence": 99.0,
    "gas_diagnosis": "All gas levels (MQ-2, MQ-5, MQ-7) within safe limits. Suitable for human entry.",
    "person_count": 0,
    "object_count": 0,
    "objects": "none",
    "overall_verdict": "STANDBY — NO IMAGE PROCESSED YET",
    "saved_file": "No image processed yet",
    "output_dir": OUTPUT_DIR,
    "orig_b64": "",
    "bright_b64": "",
    "person_b64": "",
    "object_b64": ""
}

def to_b64(img: np.ndarray) -> str:
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return base64.b64encode(buf).decode("utf-8")

# ============ SECTION 1: LOW-LIGHT ENHANCEMENT (dce_model.keras) ============
def enhance_image(img: np.ndarray) -> np.ndarray:
    if img.mean() >= LOW_LIGHT_THRESHOLD:
        return img.copy()  # already well lit: enhancing would wash it out

    h, w = img.shape[:2]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype("float32") / 255.0
    small = cv2.resize(rgb, (256, 256))[None]
    curves = keras.ops.convert_to_numpy(dce_model(small, training=False))[0]  # 256x256x24

    out = rgb
    for i in range(8):  # apply the 8 curve maps at full resolution
        r = cv2.resize(curves[..., i * 3:i * 3 + 3], (w, h))
        out = out + r * (out * out - out)
    out = (np.clip(out, 0, 1) * 255).astype("uint8")
    return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

# ============ SECTION 2: PERSON DETECTION (fasterrcnn_person_best.pth) ============
def detect_persons(img: np.ndarray):
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    with torch.inference_mode():
        out = person_model([tensor])[0]

    annotated, count = img.copy(), 0
    for box, label, score in zip(out["boxes"], out["labels"], out["scores"]):
        if label.item() != 1 or score.item() < PERSON_CONF:
            continue
        x1, y1, x2, y2 = map(int, box.tolist())
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(annotated, f"person {score.item():.2f}", (x1, max(y1 - 6, 50)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        count += 1
    return annotated, count

# ============ SECTION 3: OBJECT DETECTION (yolo11n.pt) ============
def detect_objects(img: np.ndarray):
    res = yolo_model.predict(img, conf=YOLO_CONF, verbose=False)[0]
    names = [res.names[int(c)] for c in res.boxes.cls]
    return res.plot(), names

def analyze_gas_safety(mq2: int, mq5: int, mq7: int):
    feats = np.array([[mq2, mq5, mq7]])
    pred = int(gas_model.predict(feats)[0])
    conf = round(float(gas_model.predict_proba(feats)[0][pred]) * 100, 1)
    hazards = []
    if mq2 >= MQ2_SAFE_MAX:
        hazards.append(f"Smoke / LPG Spike (MQ-2 = {mq2})")
    if mq5 >= MQ5_SAFE_MAX:
        hazards.append(f"Natural Gas / Methane Leak (MQ-5 = {mq5})")
    if mq7 >= MQ7_SAFE_MAX:
        hazards.append(f"Carbon Monoxide Hazard (MQ-7 = {mq7})")

    is_safe = (pred == 0) and (len(hazards) == 0)
    if is_safe:
        diag = "All gas sensors (MQ-2, MQ-5, MQ-7) within safe thresholds. Environment safe for human entry."
    elif hazards:
        diag = "CRITICAL GAS HAZARD: " + " | ".join(hazards) + " — DO NOT ENTER!"
    else:
        diag = "MULTI-GAS ACCUMULATION WARNING: Combined MQ-2, MQ-5, and MQ-7 levels unsafe for humans."
    return is_safe, conf, diag

def run_full_inspection(img_bytes: bytes, mq2: int, mq5: int, mq7: int) -> dict:
    raw = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
    if raw is None:
        raise ValueError("Invalid or unreadable image file.")

    # Resize huge phone photos cleanly so dashboard & inference stay fast
    h, w = raw.shape[:2]
    if w > 960:
        scale = 960 / w
        raw = cv2.resize(raw, (960, int(h * scale)))
        h, w = raw.shape[:2]

    bright = enhance_image(raw)                       # Model 1
    person_img, frcnn_count = detect_persons(bright)  # Model 2
    object_img, names = detect_objects(bright)        # Model 3
    is_safe, conf, diag = analyze_gas_safety(mq2, mq5, mq7)

    # Either detector seeing a person counts
    persons = max(frcnn_count, names.count("person"))
    objects = [n for n in names if n != "person"]

    # Save 4-panel comparison strip to disk
    panels = []
    for img, title, col in [
        (raw, "1. ORIGINAL", (30, 41, 59)),
        (bright, "2. ENHANCED", (3, 105, 161)),
        (person_img, f"3. PERSONS: {frcnn_count}", (153, 27, 27) if frcnn_count else (22, 101, 52)),
        (object_img, f"4. OBJECTS: {len(names)}", (30, 41, 59)),
    ]:
        panel = img.copy()
        cv2.rectangle(panel, (0, 0), (w, 38), col, -1)
        cv2.putText(panel, title, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        panels.append(panel)

    filename = f"inspection_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.jpg"
    full_save_path = os.path.join(OUTPUT_DIR, filename)
    cv2.imwrite(full_save_path, np.hstack(panels))

    if persons and not is_safe:
        verdict = "CRITICAL — PERSON DETECTED IN UNSAFE ATMOSPHERE"
    elif not is_safe:
        verdict = "UNSAFE ENVIRONMENT — TOXIC / FLAMMABLE GAS DETECTED"
    elif persons:
        verdict = "PERSON DETECTED IN PIPE (GAS CURRENTLY SAFE)"
    else:
        verdict = "GAS LEVELS SAFE — NO PERSON DETECTED"

    state.update({
        "timestamp": datetime.now().strftime("%I:%M:%S %p"),
        "mq2": mq2,
        "mq5": mq5,
        "mq7": mq7,
        "human_safe": is_safe,
        "gas_confidence": conf,
        "gas_diagnosis": diag,
        "person_count": persons,
        "object_count": len(objects),
        "objects": ", ".join(sorted(set(objects))) or "none",
        "overall_verdict": verdict,
        "saved_file": full_save_path,
        "orig_b64": to_b64(raw),
        "bright_b64": to_b64(bright),
        "person_b64": to_b64(person_img),
        "object_b64": to_b64(object_img)
    })
    return dict(state)

@app.post("/upload")
async def esp32_upload(
    image1: UploadFile = File(None),
    image2: UploadFile = File(None),
    image3: UploadFile = File(None),
    sensor: int = Form(None),
    mq2: int = Form(300),
    mq5: int = Form(280),
    mq7: int = Form(240),
):
    gas = {"mq2": mq2, "mq5": mq5, "mq7": mq7}
    if sensor is not None:
        gas[ESP_SENSOR_CHANNEL] = sensor

    results = [run_full_inspection(await f.read(), **gas) for f in (image1, image2, image3) if f]
    if not results:
        return JSONResponse({"status": "error", "message": "No image received"}, status_code=400)

    # Show the worst frame on the dashboard
    worst = max(results, key=lambda r: r["person_count"])
    state.update(worst)
    return {
        "human_safe": worst["human_safe"],
        "person_count": worst["person_count"],
        "verdict": worst["overall_verdict"],
        "command": "F" if (worst["human_safe"] and worst["person_count"] == 0) else "S"
    }

@app.post("/test_manual")
async def manual_test(image: UploadFile = File(...), mq2: int = Form(350), mq5: int = Form(300), mq7: int = Form(280)):
    try:
        updated = run_full_inspection(await image.read(), mq2, mq5, mq7)
        return JSONResponse({"status": "ok", "state": updated})
    except Exception as e:
        return JSONResponse({"status": "error", "message": str(e)}, status_code=400)

@app.post("/open_folder")
async def open_folder():
    subprocess.Popen(["explorer", OUTPUT_DIR])
    return {"status": "opened"}

@app.get("/api/state")
async def get_state():
    return state

@app.get("/", response_class=HTMLResponse)
async def dashboard():
    return r"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8" />
    <title>PipeGuard AI — Autonomous Pipeline & Gas Safety Console</title>
    <style>
        :root {
            --bg: #090d16;
            --surface: #111827;
            --surface-2: #1e293b;
            --border: #283548;
            --text: #f1f5f9;
            --muted: #94a3b8;
            --accent: #38bdf8;
        }
        * { box-sizing: border-box; }
        body {
            font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
            background: radial-gradient(circle at top, #131c31 0%, var(--bg) 65%);
            color: var(--text);
            margin: 0;
            padding: 24px 32px;
        }
        .header {
            display: flex;
            justify-content: space-between;
            align-items: center;
            background: rgba(17, 24, 39, 0.85);
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 20px 26px;
            margin-bottom: 22px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.4);
        }
        .brand h1 { margin: 0; font-size: 1.55rem; letter-spacing: 0.4px; display: flex; align-items: center; gap: 10px; }
        .badge-sub { font-size: 0.72rem; background: #1e3a8a; color: #93c5fd; padding: 3px 10px; border-radius: 99px; text-transform: uppercase; letter-spacing: 1px; }
        .verdict { margin-top: 6px; font-size: 0.95rem; font-weight: 600; color: #cbd5e1; }
        .safety-cluster { display: flex; gap: 14px; }
        .status-pill {
            padding: 14px 24px;
            border-radius: 12px;
            font-weight: 800;
            font-size: 0.92rem;
            letter-spacing: 0.6px;
            opacity: 0.2;
            border: 2px solid transparent;
            transition: all 0.3s ease;
            text-align: center;
        }
        .pill-safe { background: linear-gradient(135deg, #15803d, #16a34a); color: #fff; }
        .pill-danger { background: linear-gradient(135deg, #b91c1c, #dc2626); color: #fff; }
        .pill-safe.active { opacity: 1; border-color: #86efac; box-shadow: 0 0 28px rgba(34, 197, 94, 0.55); }
        .pill-danger.active { opacity: 1; border-color: #fca5a5; box-shadow: 0 0 28px rgba(239, 68, 68, 0.65); animation: pulse 1.2s infinite; }
        @keyframes pulse { 50% { transform: scale(1.02); } }

        .kpi-grid { display: grid; grid-template-columns: repeat(6, 1fr); gap: 16px; margin-bottom: 20px; }
        .kpi {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 16px 20px;
            box-shadow: 0 4px 16px rgba(0,0,0,0.25);
        }
        .kpi-label { font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.8px; color: var(--muted); }
        .kpi-val { font-size: 1.85rem; font-weight: 700; color: var(--accent); margin-top: 6px; }
        .kpi-sub { font-size: 0.78rem; color: #64748b; margin-top: 2px; }

        .diag-bar {
            background: var(--surface);
            border: 1px solid var(--border);
            border-left: 5px solid var(--accent);
            border-radius: 12px;
            padding: 14px 20px;
            margin-bottom: 20px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 16px;
        }
        .folder-btn {
            background: #1e293b;
            color: #e2e8f0;
            border: 1px solid #475569;
            padding: 8px 14px;
            border-radius: 8px;
            font-size: 0.82rem;
            font-weight: 600;
            cursor: pointer;
            white-space: nowrap;
        }
        .folder-btn:hover { background: #334155; }

        .control-panel {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 18px 22px;
            margin-bottom: 22px;
        }
        .control-title { font-size: 0.82rem; text-transform: uppercase; letter-spacing: 0.9px; color: var(--muted); margin: 0 0 12px 0; }
        .form-row { display: flex; flex-wrap: wrap; gap: 14px; align-items: center; }
        .file-box {
            display: flex;
            align-items: center;
            gap: 10px;
            background: var(--bg);
            border: 1px dashed #475569;
            padding: 8px 14px;
            border-radius: 10px;
            cursor: pointer;
        }
        .input-group { display: flex; flex-direction: column; gap: 4px; }
        .input-group label { font-size: 0.72rem; color: var(--muted); text-transform: uppercase; }
        .input-group input {
            width: 95px;
            padding: 9px 12px;
            border-radius: 8px;
            border: 1px solid #334155;
            background: var(--bg);
            color: #fff;
            font-weight: 600;
        }
        .run-btn {
            background: linear-gradient(135deg, #2563eb, #1d4ed8);
            color: white;
            border: none;
            padding: 12px 24px;
            border-radius: 10px;
            font-weight: 700;
            font-size: 0.92rem;
            cursor: pointer;
            margin-left: auto;
            box-shadow: 0 4px 14px rgba(37, 99, 235, 0.4);
        }
        .run-btn:hover { background: linear-gradient(135deg, #3b82f6, #2563eb); }
        .run-btn:disabled { opacity: 0.6; cursor: wait; }

        .vision-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 18px; }
        .vision-card {
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 14px;
            overflow: hidden;
            display: flex;
            flex-direction: column;
        }
        .vision-head {
            padding: 12px 16px;
            background: var(--surface-2);
            font-size: 0.82rem;
            font-weight: 700;
            letter-spacing: 0.6px;
            border-bottom: 1px solid var(--border);
            display: flex;
            justify-content: space-between;
        }
        .vision-body {
            padding: 12px;
            min-height: 290px;
            display: flex;
            align-items: center;
            justify-content: center;
            background: #060911;
        }
        .vision-body img { width: 100%; border-radius: 8px; display: none; }
        .placeholder { color: #475569; font-size: 0.88rem; text-align: center; padding: 20px; }
        .save-path { margin-top: 14px; font-size: 0.8rem; color: var(--muted); }
    </style>
</head>
<body>
    <div class="header">
        <div class="brand">
            <h1>PipeGuard AI <span class="badge-sub">3-Model Fusion Engine</span></h1>
            <div id="vd" class="verdict">STANDBY — NO IMAGE PROCESSED YET</div>
        </div>
        <div class="safety-cluster">
            <div id="gb" class="status-pill pill-safe active">SAFE FOR HUMANS TO ENTER</div>
            <div id="rb" class="status-pill pill-danger">UNSAFE — DO NOT ENTER</div>
        </div>
    </div>

    <div class="kpi-grid">
        <div class="kpi"><div class="kpi-label">MQ-2 Sensor</div><div id="m2" class="kpi-val">320</div><div class="kpi-sub">Smoke / LPG (Limit: 1200)</div></div>
        <div class="kpi"><div class="kpi-label">MQ-5 Sensor</div><div id="m5" class="kpi-val">290</div><div class="kpi-sub">Methane / Gas (Limit: 1100)</div></div>
        <div class="kpi"><div class="kpi-label">MQ-7 Sensor</div><div id="m7" class="kpi-val">250</div><div class="kpi-sub">Carbon Monoxide (Limit: 1000)</div></div>
        <div class="kpi"><div class="kpi-label">People Detected</div><div id="pc" class="kpi-val">0</div><div class="kpi-sub">Faster R-CNN + YOLO11n</div></div>
        <div class="kpi"><div class="kpi-label">Other Objects</div><div id="oc" class="kpi-val">0</div><div id="on" class="kpi-sub">none</div></div>
        <div class="kpi"><div class="kpi-label">Gas AI Confidence</div><div id="cf" class="kpi-val">99%</div><div id="ts" class="kpi-sub">Standby</div></div>
    </div>

    <div class="diag-bar">
        <div><strong>Multi-Gas Diagnosis:</strong> <span id="dg">All gas sensors within safe limits.</span></div>
        <button type="button" class="folder-btn" onclick="fetch('/open_folder', {method:'POST'})">Open Saved Outputs Folder</button>
    </div>

    <div class="control-panel">
        <div class="control-title">Inspect Single Image + Gas Telemetry (Low-Light Enhance + Person Detection + Object Detection)</div>
        <form id="fm" class="form-row">
            <label class="file-box">
                <input type="file" id="imgInput" name="image" accept="image/*" required />
            </label>
            <div class="input-group"><label>MQ-2 (LPG)</label><input type="number" id="inMq2" name="mq2" value="350" required /></div>
            <div class="input-group"><label>MQ-5 (CH4)</label><input type="number" id="inMq5" name="mq5" value="300" required /></div>
            <div class="input-group"><label>MQ-7 (CO)</label><input type="number" id="inMq7" name="mq7" value="280" required /></div>
            <button type="submit" id="runBtn" class="run-btn">Analyze Image & Gas Safety</button>
        </form>
        <div class="save-path">Saved Output File: <code id="savedPath">C:\Users\abhin\pipeguard_ai\integrated_outputs\</code></div>
    </div>

    <div class="vision-grid">
        <div class="vision-card">
            <div class="vision-head"><span>1. ORIGINAL RAW INPUT</span><span style="color:#94a3b8;">ESP32 / Upload</span></div>
            <div class="vision-body">
                <img id="imgOrig" alt="Original" />
                <div id="ph1" class="placeholder">Select an image above and click Analyze</div>
            </div>
        </div>
        <div class="vision-card">
            <div class="vision-head"><span>2. LOW-LIGHT ENHANCED</span><span style="color:#38bdf8;">dce_model.keras</span></div>
            <div class="vision-body">
                <img id="imgBright" alt="Brightened" />
                <div id="ph2" class="placeholder">Enhanced image appears here</div>
            </div>
        </div>
        <div class="vision-card">
            <div class="vision-head"><span>3. PERSON DETECTION</span><span style="color:#f87171;">Faster R-CNN</span></div>
            <div class="vision-body">
                <img id="imgPerson" alt="Persons" />
                <div id="ph3" class="placeholder">Detected people appear here</div>
            </div>
        </div>
        <div class="vision-card">
            <div class="vision-head"><span>4. OBJECT DETECTION</span><span style="color:#4ade80;">yolo11n.pt</span></div>
            <div class="vision-body">
                <img id="imgObject" alt="Objects" />
                <div id="ph4" class="placeholder">Detected objects appear here</div>
            </div>
        </div>
    </div>

    <script>
        function renderState(d) {
            document.getElementById('m2').innerText = d.mq2;
            document.getElementById('m5').innerText = d.mq5;
            document.getElementById('m7').innerText = d.mq7;
            document.getElementById('pc').innerText = d.person_count;
            document.getElementById('oc').innerText = d.object_count;
            document.getElementById('on').innerText = d.objects;
            document.getElementById('cf').innerText = d.gas_confidence + '%';
            document.getElementById('dg').innerText = d.gas_diagnosis;
            document.getElementById('vd').innerText = d.overall_verdict;
            document.getElementById('ts').innerText = 'Updated: ' + d.timestamp;
            document.getElementById('savedPath').innerText = d.saved_file;

            document.getElementById('gb').classList.toggle('active', d.human_safe);
            document.getElementById('rb').classList.toggle('active', !d.human_safe);

            if (d.orig_b64) {
                document.getElementById('imgOrig').src = 'data:image/jpeg;base64,' + d.orig_b64;
                document.getElementById('imgOrig').style.display = 'block';
                document.getElementById('ph1').style.display = 'none';
            }
            if (d.bright_b64) {
                document.getElementById('imgBright').src = 'data:image/jpeg;base64,' + d.bright_b64;
                document.getElementById('imgBright').style.display = 'block';
                document.getElementById('ph2').style.display = 'none';
            }
            if (d.person_b64) {
                document.getElementById('imgPerson').src = 'data:image/jpeg;base64,' + d.person_b64;
                document.getElementById('imgPerson').style.display = 'block';
                document.getElementById('ph3').style.display = 'none';
            }
            if (d.object_b64) {
                document.getElementById('imgObject').src = 'data:image/jpeg;base64,' + d.object_b64;
                document.getElementById('imgObject').style.display = 'block';
                document.getElementById('ph4').style.display = 'none';
            }
        }

        document.getElementById('fm').addEventListener('submit', async (e) => {
            e.preventDefault();
            const fileInput = document.getElementById('imgInput');
            if (!fileInput.files || fileInput.files.length === 0) {
                alert('Please choose an image file first.');
                return;
            }
            const btn = document.getElementById('runBtn');
            btn.disabled = true;
            btn.innerText = 'Running 3 Models...';
            try {
                const fd = new FormData();
                fd.append('image', fileInput.files[0]);
                fd.append('mq2', document.getElementById('inMq2').value);
                fd.append('mq5', document.getElementById('inMq5').value);
                fd.append('mq7', document.getElementById('inMq7').value);

                const res = await fetch('/test_manual', { method: 'POST', body: fd });
                const data = await res.json();
                if (data.status === 'ok') {
                    renderState(data.state);
                } else {
                    alert('Error: ' + data.message);
                }
            } catch (err) {
                alert('Upload failed: ' + err);
            } finally {
                btn.disabled = false;
                btn.innerText = 'Analyze Image & Gas Safety';
            }
        });

        // Initial load + gentle background sync for live ESP32-CAM updates
        fetch('/api/state').then(r => r.json()).then(renderState);
        setInterval(() => {
            if (!document.getElementById('runBtn').disabled) {
                fetch('/api/state').then(r => r.json()).then(renderState).catch(() => {});
            }
        }, 3000);
    </script>
</body>
</html>"""

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=5000)

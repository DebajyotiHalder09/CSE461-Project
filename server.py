"""
server.py — Leaf Disease Monitor Proxy
---------------------------------------
Bridges the browser to the ESP32-CAM and runs inference.

Usage:
    pip install flask flask-cors requests torch torchvision pillow
    python server.py --ip 192.168.1.x --model best_model.pth

Then open http://localhost:5000 in your browser.
"""

import argparse
import threading
import time
from io import BytesIO
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torchvision.models as models
from PIL import Image
import requests
from flask import Flask, jsonify, send_from_directory, Response
from flask_cors import CORS
import base64

# ── Classes & metadata ────────────────────────────────────────────────────────

CLASS_NAMES = [
    "Healthy-leaf_augmented",
    "Heat-Stress_augmented",
    "Iron-Deficiency_augmented",
    "Magnesium-Deficiency_augmented",
    "Phosphorus-deficiency_augmented",
]

DISPLAY_NAMES = {c: c.replace("_augmented", "") for c in CLASS_NAMES}

PLANT_INFO = {
    "Healthy-leaf_augmented": {
        "symptom": "No visible deficiency symptoms.",
        "action" : "Continue regular care and monitoring.",
        "severity": "healthy",
        "color": "#22c55e",
    },
    "Heat-Stress_augmented": {
        "symptom": "Leaf scorch, wilting, or browning at edges.",
        "action" : "Increase watering frequency and provide shade.",
        "severity": "warning",
        "color": "#f59e0b",
    },
    "Iron-Deficiency_augmented": {
        "symptom": "Interveinal chlorosis — yellowing between leaf veins.",
        "action" : "Apply chelated iron fertiliser; check soil pH.",
        "severity": "critical",
        "color": "#ef4444",
    },
    "Magnesium-Deficiency_augmented": {
        "symptom": "Yellowing of older/lower leaves between veins.",
        "action" : "Apply Epsom salt (magnesium sulphate) solution.",
        "severity": "critical",
        "color": "#ef4444",
    },
    "Phosphorus-deficiency_augmented": {
        "symptom": "Purple or reddish discolouration on leaf undersides.",
        "action" : "Apply phosphorus-rich fertiliser; improve soil drainage.",
        "severity": "critical",
        "color": "#ef4444",
    },
}

# ── Model ─────────────────────────────────────────────────────────────────────

class ResNet50Custom(nn.Module):
    def __init__(self, num_classes=5):
        super().__init__()
        base = models.resnet50(weights=None)
        self.conv1 = base.conv1; self.bn1 = base.bn1; self.relu = base.relu
        self.maxpool = base.maxpool; self.layer1 = base.layer1
        self.layer2 = base.layer2; self.layer3 = base.layer3
        self.layer4 = base.layer4; self.avgpool = base.avgpool
        self.fc = nn.Sequential(nn.Identity(), nn.Linear(2048, num_classes))

    def forward(self, x):
        x = self.conv1(x); x = self.bn1(x); x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x); x = self.layer2(x)
        x = self.layer3(x); x = self.layer4(x)
        x = self.avgpool(x); x = torch.flatten(x, 1)
        return self.fc(x)

TRANSFORM = transforms.Compose([
    transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

def load_model(pth_path):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ResNet50Custom(num_classes=len(CLASS_NAMES))
    model.load_state_dict(torch.load(pth_path, map_location=device))
    model.to(device).eval()
    print(f"[MODEL] Loaded '{pth_path}' on {device}")
    return model, device

def run_inference(pil_image, model, device):
    tensor = TRANSFORM(pil_image).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]
    sorted_idx = probs.argsort(descending=True).tolist()
    return {
        "predicted_class": CLASS_NAMES[sorted_idx[0]],
        "confidence": round(probs[sorted_idx[0]].item() * 100, 2),
        "top_k": [
            {"name": DISPLAY_NAMES[CLASS_NAMES[i]], "prob": round(probs[i].item() * 100, 2)}
            for i in sorted_idx[:5]
        ],
    }

# ── Flask app ─────────────────────────────────────────────────────────────────

app = Flask(__name__, static_folder=".")
CORS(app)

ESP_IP = None
ESP_PORT = 80
SENSOR_IP = None
MODEL = None
DEVICE = None
TIMEOUT = 5.0
OUT_DIR = Path("./captures")

# Shared state for the latest scan result
latest_result = {
    "status": "idle",          # idle | scanning | triggered | result | error
    "distance_cm": None,
    "image_b64": None,
    "prediction": None,
    "confidence": None,
    "top_k": [],
    "info": {},
    "timestamp": None,
    "scan_count": 0,
    "error": None,
}
result_lock = threading.Lock()

@app.route("/")
def index():
    return send_from_directory(".", "index.html")

@app.route("/api/status")
def api_status():
    with result_lock:
        return jsonify(dict(latest_result))

@app.route("/api/distance")
def api_distance():
    """Proxy /distance from ESP32-CAM."""
    try:
        r = requests.get(f"http://{ESP_IP}:{ESP_PORT}/distance", timeout=TIMEOUT)
        return jsonify(r.json())
    except Exception as e:
        return jsonify({"error": str(e)}), 502

@app.route("/api/sensors")
def api_sensors():
    """Proxy /sensors from ESP32 (DHT11 + LDR)."""
    try:
        r = requests.get(f"http://{SENSOR_IP}:{ESP_PORT}/sensors", timeout=TIMEOUT)
        return jsonify(r.json())
    except Exception as e:
        return jsonify({"error": str(e)}), 502

@app.route("/api/capture")
def api_capture():
    """Proxy /capture image from ESP32-CAM, run inference, return result."""
    try:
        img_resp = requests.get(f"http://{ESP_IP}:{ESP_PORT}/capture", timeout=TIMEOUT)
        img_resp.raise_for_status()

        # Save image
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        fname = OUT_DIR / f"capture_{ts}.jpg"
        fname.write_bytes(img_resp.content)

        # Inference
        pil_image = Image.open(BytesIO(img_resp.content)).convert("RGB")
        result = run_inference(pil_image, MODEL, DEVICE)

        pred = result["predicted_class"]
        info = PLANT_INFO.get(pred, {})

        # Base64 encode image for browser
        img_b64 = base64.b64encode(img_resp.content).decode("utf-8")

        payload = {
            "image_b64": img_b64,
            "prediction": DISPLAY_NAMES[pred],
            "raw_class": pred,
            "confidence": result["confidence"],
            "top_k": result["top_k"],
            "symptom": info.get("symptom", ""),
            "action": info.get("action", ""),
            "severity": info.get("severity", ""),
            "color": info.get("color", "#fff"),
            "timestamp": datetime.now().isoformat(),
            "saved_path": str(fname),
        }

        with result_lock:
            latest_result.update({
                "status": "result",
                "image_b64": img_b64,
                "prediction": DISPLAY_NAMES[pred],
                "confidence": result["confidence"],
                "top_k": result["top_k"],
                "info": {
                    "symptom": info.get("symptom", ""),
                    "action": info.get("action", ""),
                    "severity": info.get("severity", ""),
                    "color": info.get("color", "#fff"),
                },
                "timestamp": payload["timestamp"],
                "scan_count": latest_result["scan_count"] + 1,
                "error": None,
            })

        return jsonify(payload)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Leaf Disease Monitor — Web Server")
    p.add_argument("--ip",         required=True, help="ESP32-CAM IP (camera)")
    p.add_argument("--sensor-ip",  required=True, help="ESP32 sensor IP (DHT11 + LDR)")
    p.add_argument("--model",      default="best_model.pth")
    p.add_argument("--port",       type=int, default=5000, help="Flask port (default 5000)")
    p.add_argument("--esp-port",   type=int, default=80)
    p.add_argument("--out",        default="./captures")
    p.add_argument("--timeout",    type=float, default=5.0)
    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()
    ESP_IP    = args.ip
    SENSOR_IP = args.sensor_ip
    ESP_PORT  = args.esp_port
    TIMEOUT  = args.timeout
    OUT_DIR  = Path(args.out)

    print(f"[INIT] Loading model: {args.model}")
    MODEL, DEVICE = load_model(args.model)
    print(f"[INIT] ESP32-CAM:    http://{ESP_IP}:{ESP_PORT}")
    print(f"[INIT] ESP32-Sensor: http://{SENSOR_IP}:{ESP_PORT}")
    print(f"[INIT] Dashboard:    http://localhost:{args.port}")

    app.run(host="0.0.0.0", port=args.port, debug=False, threaded=True)
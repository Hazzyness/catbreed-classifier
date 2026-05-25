"""
app.py
Flask API + Web GUI — Cat Breed Classification

Routes:
  GET  /         → Web GUI (drag & drop image classifier)
  POST /predict  → JSON prediction API
  GET  /breeds   → List all breeds
  GET  /health   → Health check
"""

import io
import os
import torch
import numpy as np
from PIL import Image
from flask import Flask, request, jsonify, render_template
from torchvision import models, transforms
import torch.nn as nn

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MODEL_PATH  = "./model_output/catbreed_resnet18.pth"
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ALLOWED     = {"jpg", "jpeg", "png", "webp", "bmp"}

# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
def load_model(path):
    ckpt        = torch.load(path, map_location=DEVICE)
    num_classes = ckpt["num_classes"]
    image_size  = ckpt["image_size"]
    classes     = ckpt["class_names"]
    model       = models.resnet18(weights=None)
    model.fc    = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(model.fc.in_features, num_classes)
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    return model, classes, image_size

print(f"[startup] Loading model on {DEVICE} ...")
model, CLASSES, IMAGE_SIZE = load_model(MODEL_PATH)
print(f"[startup] ✅ {len(CLASSES)} cat breeds ready")

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

app = Flask(__name__)

# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def allowed(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED

def run_inference(image_bytes):
    img    = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1).cpu().numpy()[0]
    pred = int(np.argmax(probs))
    top5 = sorted(enumerate(probs), key=lambda x: x[1], reverse=True)[:5]
    return {
        "label":      CLASSES[pred],
        "label_id":   pred,
        "confidence": round(float(max(probs)), 4),
        "top5": [{"breed": CLASSES[i], "confidence": round(float(p), 4)}
                 for i, p in top5],
    }

# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────
# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────
@app.route("/", methods=["GET"])
def index():
    # Renders your custom index.html file and passes the breed count dynamically
    return render_template("index.html", num_breeds=len(CLASSES), breeds=CLASSES)

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded."}), 400
    file = request.files["image"]
    if not allowed(file.filename):
        return jsonify({"error": "File type not allowed."}), 400
    try:
        result = run_inference(file.read())
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/breeds")
def breeds():
    return jsonify({"count": len(CLASSES), "breeds": CLASSES})

@app.route("/health")
def health():
    return jsonify({"status": "ok", "breeds": len(CLASSES), "device": str(DEVICE)})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)

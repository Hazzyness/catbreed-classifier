"""
inference.py
Batch Inference — Cat Breed Classification (4 samples)
Automatically picks 4 sample images from dataset folder.
"""

import os
import torch
import numpy as np
from PIL import Image
from torchvision import models, transforms
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, classification_report

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
MODEL_PATH  = "./model_output/catbreed_resnet18.pth"
DATASET_DIR = "./dataset"
DEVICE      = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ─────────────────────────────────────────────
# LOAD MODEL
# ─────────────────────────────────────────────
def load_model():
    ckpt        = torch.load(MODEL_PATH, map_location=DEVICE)
    num_classes = ckpt["num_classes"]
    image_size  = ckpt["image_size"]
    classes     = ckpt["class_names"]

    model = models.resnet18(weights=None)
    model.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(model.fc.in_features, num_classes)
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    return model, classes, image_size


# ─────────────────────────────────────────────
# PREDICT
# ─────────────────────────────────────────────
def predict(image_path, model, classes, image_size):
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    img    = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1).cpu().numpy()[0]

    pred = int(np.argmax(probs))
    top3 = sorted(enumerate(probs), key=lambda x: x[1], reverse=True)[:3]

    return {
        "breed":      classes[pred],
        "confidence": round(float(max(probs)), 4),
        "top3": [{"breed": classes[i], "score": round(float(p), 4)}
                 for i, p in top3],
    }


# ─────────────────────────────────────────────
# AUTO-PICK 4 SAMPLES FROM DATASET
# ─────────────────────────────────────────────
def pick_samples(n=4):
    samples = []
    breeds  = sorted(os.listdir(DATASET_DIR))
    for breed in breeds:
        breed_dir = os.path.join(DATASET_DIR, breed)
        if not os.path.isdir(breed_dir):
            continue
        imgs = [f for f in os.listdir(breed_dir)
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if imgs:
            samples.append({
                "path":       os.path.join(breed_dir, imgs[0]),
                "true_breed": breed,
            })
        if len(samples) == n:
            break
    return samples


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("=" * 65)
    print("  Cat Breed Inference — Batch of 4")
    print("=" * 65)
    print(f"  Device : {DEVICE}\n")

    model, classes, image_size = load_model()
    print(f"  Model loaded — {len(classes)} breeds\n")

    samples = pick_samples(4)
    if not samples:
        print("⚠️  No images found in dataset/")
        return

    true_labels, pred_labels = [], []

    print(f"{'#':<3} {'Predicted':<22} {'True':<22} {'Conf':>7}   Result")
    print("─" * 65)

    for i, s in enumerate(samples):
        r         = predict(s["path"], model, classes, image_size)
        true_str  = s["true_breed"]
        pred_str  = r["breed"]
        match     = "✅" if pred_str == true_str else "❌"
        true_id   = classes.index(true_str) if true_str in classes else -1
        pred_id   = classes.index(pred_str)

        print(f"{i+1:<3} {pred_str:<22} {true_str:<22} {r['confidence']*100:>6.1f}%  {match}")
        print(f"     Top3: " + " | ".join(
            [f"{t['breed']}({t['score']*100:.0f}%)" for t in r["top3"]]
        ))

        if true_id >= 0:
            true_labels.append(true_id)
            pred_labels.append(pred_id)

    # ── Metrics ─────────────────────────────
    if true_labels:
        acc = accuracy_score(true_labels, pred_labels)
        f1  = f1_score(true_labels, pred_labels,
                       average="weighted", zero_division=0)
        print("\n" + "─" * 65)
        print(f"\n📊 EVALUATION METRICS")
        print(f"   Accuracy : {acc:.4f}  ({acc*100:.1f}%)")
        print(f"   F1 Score : {f1:.4f}")
        print()
        
        # FIX: Dynamically match labels to only evaluation targets present in batch
        unique_true_classes = sorted(list(set(true_labels)))
        
        print(classification_report(
            true_labels, pred_labels,
            labels=unique_true_classes,
            target_names=[classes[idx] for idx in unique_true_classes],
            zero_division=0,
        ))


if __name__ == "__main__":
    main()
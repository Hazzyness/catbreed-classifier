"""
train.py
Fine-tune ResNet18 for Cat Breed Classification
Dataset: https://www.kaggle.com/datasets/ma7555/cat-breeds-dataset

Folder structure expected:
    dataset/
        Abyssinian/    *.jpg
        Bengal/        *.jpg
        Birman/        *.jpg
        ...
"""

import os
import copy
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, models, transforms
from sklearn.metrics import accuracy_score, f1_score, classification_report
from collections import defaultdict

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DATASET_DIR       = "./dataset"
OUTPUT_DIR        = "./model_output"
MODEL_PATH        = os.path.join(OUTPUT_DIR, "catbreed_resnet18.pth")
LABELS_PATH       = os.path.join(OUTPUT_DIR, "labels.json")

IMAGE_SIZE        = 64
BATCH_SIZE        = 32
EPOCHS            = 5
LEARNING_RATE     = 1e-4
VAL_SPLIT         = 0.2
SAMPLES_PER_CLASS = 15    # images per breed (keeps training fast)
DEVICE            = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# TRANSFORMS
# ─────────────────────────────────────────────
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])

val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    print("=" * 60)
    print("  ResNet18 — Cat Breed Classification")
    print("=" * 60)
    print(f"  Device      : {DEVICE}")
    print(f"  Dataset     : {DATASET_DIR}")
    print(f"  Image size  : {IMAGE_SIZE}x{IMAGE_SIZE}")
    print(f"  Epochs      : {EPOCHS}")
    print(f"  Batch size  : {BATCH_SIZE}")

    # ── Load dataset ─────────────────────────
    print("\n[1/5] Loading dataset ...")
    full_dataset = datasets.ImageFolder(DATASET_DIR, transform=train_transform)
    classes      = full_dataset.classes
    num_classes  = len(classes)
    print(f"      Breeds found : {num_classes}")
    print(f"      Total images : {len(full_dataset)}")
    for i, c in enumerate(classes):
        print(f"        {i:>3}. {c}")

    # ── Limit samples per breed ──────────────
    print(f"\n[2/5] Sampling {SAMPLES_PER_CLASS} images per breed ...")
    class_indices = defaultdict(list)
    for idx, (_, label) in enumerate(full_dataset.samples):
        class_indices[label].append(idx)
    selected = []
    for label, indices in class_indices.items():
        selected.extend(indices[:SAMPLES_PER_CLASS])
    subset = Subset(full_dataset, selected)
    print(f"      Selected images : {len(subset)}")

    # ── Train/val split ──────────────────────
    val_size   = int(len(subset) * VAL_SPLIT)
    train_size = len(subset) - val_size
    train_ds, val_ds = random_split(subset, [train_size, val_size],
                                    generator=torch.Generator().manual_seed(42))

    # Apply val transform to val set
    val_ds.dataset.transform = val_transform

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    print(f"      Train : {train_size}  |  Val : {val_size}")

    # ── Build model ──────────────────────────
    print(f"\n[3/5] Building ResNet18 ({num_classes} breeds) ...")
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
    for param in model.parameters():
        param.requires_grad = False
    model.fc = nn.Sequential(
        nn.Dropout(0.4),
        nn.Linear(model.fc.in_features, num_classes)
    )
    model = model.to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=0.5)

    # ── Train ────────────────────────────────
    print(f"\n[4/5] Training ...")
    best_acc, best_wts = 0.0, copy.deepcopy(model.state_dict())

    for epoch in range(EPOCHS):
        print(f"\n  Epoch {epoch+1}/{EPOCHS}  {'─'*38}")
        for phase, loader in [("TRAIN", train_loader), ("VAL", val_loader)]:
            model.train() if phase == "TRAIN" else model.eval()
            running_loss, all_preds, all_labels = 0.0, [], []

            for inputs, labels in loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                optimizer.zero_grad()
                with torch.set_grad_enabled(phase == "TRAIN"):
                    outputs = model(inputs)
                    loss    = criterion(outputs, labels)
                    preds   = torch.argmax(outputs, dim=1)
                    if phase == "TRAIN":
                        loss.backward()
                        optimizer.step()
                running_loss += loss.item() * inputs.size(0)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

            acc = accuracy_score(all_labels, all_preds)
            f1  = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
            loss_avg = running_loss / len(loader.dataset)
            print(f"  [{phase:5}] Loss: {loss_avg:.4f} | Acc: {acc:.4f} | F1: {f1:.4f}")

            if phase == "VAL" and acc > best_acc:
                best_acc = acc
                best_wts = copy.deepcopy(model.state_dict())

        scheduler.step()

    model.load_state_dict(best_wts)
    print(f"\n  ✅ Best Validation Accuracy : {best_acc:.4f} ({best_acc*100:.2f}%)")

    # ── Save ─────────────────────────────────
    print(f"\n[5/5] Saving model & labels ...")
    id2label = {str(i): cls for i, cls in enumerate(classes)}

    torch.save({
        "model_state_dict" : model.state_dict(),
        "class_names"      : classes,
        "id2label"         : id2label,
        "num_classes"      : num_classes,
        "image_size"       : IMAGE_SIZE,
    }, MODEL_PATH)

    with open(LABELS_PATH, "w") as f:
        json.dump({"classes": classes, "id2label": id2label}, f, indent=2)

    print(f"  Model  → {MODEL_PATH}")
    print(f"  Labels → {LABELS_PATH}")
    print("\n✅ Training complete!")


if __name__ == "__main__":
    main()

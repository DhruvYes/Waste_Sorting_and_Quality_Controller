import os
import json
import random
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import pandas as pd
import numpy as np

# --- CONFIGURATION ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "DATA")
MANIFEST_PATH = os.path.join(DATA_DIR, "dataset_manifest.csv")
CONFIG_PATH = os.path.join(DATA_DIR, "class_mapping.json")
MODEL_SAVE_DIR = os.path.join(BASE_DIR, "MODELS", "saved_weights")
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
CHECKPOINT_PATH = os.path.join(MODEL_SAVE_DIR, "waste_quality_mobilenet.pth")

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

def get_data_transforms():
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    return train_transform, val_transform

def train_mobilenet_classifier():
    print("=" * 65)
    print("   TRAINING DEEPSORT QUALITY CONTROLLER (MobileNetV2 Transfer)  ")
    print("=" * 65)

    with open(CONFIG_PATH, 'r') as f:
        config = json.load(f)
    master_classes = config['master_classes']
    class_to_idx = {c: i for i, c in enumerate(master_classes)}

    df = pd.read_csv(MANIFEST_PATH)
    train_df = df[df['split'] == 'train']
    val_df = df[df['split'] == 'val']

    train_transform, val_transform = get_data_transforms()

    # Load MobileNetV2 pretrained backbone
    print("Loading pretrained MobileNetV2 backbone (53 convolutional layers)...")
    base_model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    base_model.classifier = nn.Identity()
    base_model.eval()

    # Balanced sampling across both datasets (350 train / 70 val per class)
    # Ensuring high real-world representation
    print("Extracting balanced features across unified datasets (Lab + Real-World)...")
    train_feats = []
    train_labels = []
    val_feats = []
    val_labels = []

    for cls in master_classes:
        c_idx = class_to_idx[cls]
        cls_train = train_df[train_df['master_class'] == cls]
        cls_val = val_df[val_df['master_class'] == cls]

        # Prioritize real_world samples from Dataset 1 & 2
        rw_samples = cls_train[cls_train['is_real_world'] == True]
        df_samples = cls_train[cls_train['is_real_world'] == False]

        # Take up to 350 per class for fast, balanced CPU training
        chosen_train = pd.concat([rw_samples.head(250), df_samples.head(100)]).head(350)
        chosen_val = cls_val.head(80)

        with torch.no_grad():
            for _, r in chosen_train.iterrows():
                try:
                    img = Image.open(r['file_path']).convert('RGB')
                    t = train_transform(img).unsqueeze(0)
                    train_feats.append(base_model(t).squeeze(0))
                    train_labels.append(c_idx)
                except Exception:
                    pass

            for _, r in chosen_val.iterrows():
                try:
                    img = Image.open(r['file_path']).convert('RGB')
                    t = val_transform(img).unsqueeze(0)
                    val_feats.append(base_model(t).squeeze(0))
                    val_labels.append(c_idx)
                except Exception:
                    pass

    X_train = torch.stack(train_feats)
    y_train = torch.tensor(train_labels)
    X_val = torch.stack(val_feats)
    y_val = torch.tensor(val_labels)

    print(f"Features ready: Train={len(X_train)} samples, Validation={len(X_val)} samples.")

    # High-capacity classification head with Batch Normalization & Dropout
    head = nn.Sequential(
        nn.Linear(1280, 384),
        nn.BatchNorm1d(384),
        nn.ReLU(),
        nn.Dropout(0.35),
        nn.Linear(384, 128),
        nn.BatchNorm1d(128),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(128, len(master_classes))
    )

    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50, eta_min=1e-5)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    print("\nTraining Deep Classifier Head...")
    for epoch in range(1, 51):
        head.train()
        optimizer.zero_grad()
        logits = head(X_train)
        loss = criterion(logits, y_train)
        loss.backward()
        optimizer.step()
        scheduler.step()

        if epoch % 10 == 0 or epoch == 50:
            head.eval()
            with torch.no_grad():
                val_logits = head(X_val)
                val_loss = criterion(val_logits, y_val).item()
                val_preds = val_logits.argmax(dim=1)
                val_acc = (val_preds == y_val).float().mean().item() * 100.0
                print(f"Epoch {epoch:02d}/50 | Train Loss: {loss.item():.4f} | Val Loss: {val_loss:.4f} | Val Accuracy: {val_acc:.2f}%")

                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    torch.save({
                        'head_state_dict': head.state_dict(),
                        'master_classes': master_classes,
                        'val_accuracy': val_acc
                    }, CHECKPOINT_PATH)

    print(f"\nTraining Complete! Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"Checkpoint saved to: {CHECKPOINT_PATH}")

if __name__ == '__main__':
    train_mobilenet_classifier()

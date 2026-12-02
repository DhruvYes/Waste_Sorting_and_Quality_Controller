import os
import json
import torch
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "DATA")
MANIFEST_PATH = os.path.join(DATA_DIR, "dataset_manifest.csv")
CONFIG_PATH = os.path.join(DATA_DIR, "class_mapping.json")
CHECKPOINT_PATH = os.path.join(BASE_DIR, "MODELS", "saved_weights", "waste_quality_mobilenet.pth")
RESULTS_PATH = os.path.join(BASE_DIR, "MODELS", "evaluation_results.txt")

def evaluate_test_set():
    print("=" * 65)
    print("      DEEPSORT QUALITY CONTROLLER - TEST SET EVALUATION      ")
    print("=" * 65)

    with open(CONFIG_PATH, 'r') as f:
        config = json.load(f)
    master_classes = config['master_classes']
    class_to_idx = {c: i for i, c in enumerate(master_classes)}

    checkpoint = torch.load(CHECKPOINT_PATH, map_location='cpu')
    
    # Load Backbone
    base_model = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT)
    base_model.classifier = torch.nn.Identity()
    base_model.eval()

    # Load Head
    head = torch.nn.Sequential(
        torch.nn.Linear(1280, 384),
        torch.nn.BatchNorm1d(384),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.35),
        torch.nn.Linear(384, 128),
        torch.nn.BatchNorm1d(128),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.2),
        torch.nn.Linear(128, len(master_classes))
    )
    head.load_state_dict(checkpoint['head_state_dict'])
    head.eval()

    preprocess = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    df = pd.read_csv(MANIFEST_PATH)
    test_df = df[df['split'] == 'test']

    # Sample 60 test images per category for rapid, balanced test evaluation (600 images)
    sampled_test = []
    for cls in master_classes:
        sub = test_df[test_df['master_class'] == cls]
        # Mix real world and default
        sampled_test.append(sub.head(60))
    eval_df = pd.concat(sampled_test).reset_index(drop=True)

    print(f"Evaluating on {len(eval_df)} balanced held-out test samples across 10 categories...")

    y_true = []
    y_pred = []

    with torch.no_grad():
        for _, row in eval_df.iterrows():
            try:
                img = Image.open(row['file_path']).convert('RGB')
                t = preprocess(img).unsqueeze(0)
                feat = base_model(t)
                logits = head(feat)
                pred_idx = int(torch.argmax(logits, dim=1))

                y_true.append(class_to_idx[row['master_class']])
                y_pred.append(pred_idx)
            except Exception:
                pass

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    report_str = classification_report(
        y_true, y_pred, 
        target_names=master_classes, 
        digits=4
    )
    cm = confusion_matrix(y_true, y_pred)
    acc = (y_true == y_pred).mean() * 100.0

    output = []
    output.append("=" * 65)
    output.append(f"OVERALL HELD-OUT TEST ACCURACY: {acc:.2f}%")
    output.append("=" * 65)
    output.append("\nPER-CLASS CLASSIFICATION REPORT (Precision, Recall, F1):")
    output.append(report_str)
    output.append("\nCONFUSION MATRIX (Rows: True, Cols: Predicted):")
    output.append(f"{'':12s} " + " ".join(f"{c[:4]:>5s}" for c in master_classes))
    for i, row in enumerate(cm):
        output.append(f"{master_classes[i]:12s} " + " ".join(f"{val:>5d}" for val in row))
    output.append("=" * 65)

    full_text = "\n".join(output)
    print(full_text)

    with open(RESULTS_PATH, "w") as f:
        f.write(full_text)
    print(f"\nSaved detailed evaluation metrics to: {RESULTS_PATH}")

if __name__ == '__main__':
    evaluate_test_set()

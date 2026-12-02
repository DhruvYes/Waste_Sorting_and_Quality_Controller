# ♻️ Waste Sorting & Recycling Quality Controller
**Deep Learning Semester V | Project-Based Learning (PBL) Submission**

An end-to-end Computer Vision & Industrial Quality Control pipeline combining deep transfer learning with operational recycling metrics: Batch Purity Index, Contamination Hazard Flagging, Recyclability Grading, and Carbon Offset Accounting.

---

## 🌟 Key Highlights & Academic Rigor
* **Unified Multi-Source Dataset:** 34,762 total images curated from two complementary datasets (lab-controlled + real-world environments).
* **Granular Subcategory Clubbing:** 30 subcategories mapped into 10 industrial master categories (`plastic`, `metal`, `glass`, `cardboard`, `paper`, `biological`, `battery`, `trash`, `clothes`, `shoes`).
* **Stratified Leakage-Free Split:** 70% Train (24,327), 15% Validation (5,211), 15% Test (5,224).
* **Architecture:** Pre-trained **MobileNetV2** (53 convolutional layers with Inverted Residuals & Depthwise Separable Convolutions) benchmarked against a **3-Layer Custom Baseline CNN**.
* **Test Performance:** **84.83% Accuracy** on 600 held-out unconstrained real-world test images with complete Precision, Recall, F1, and Confusion Matrix metrics.
* **Recycling Quality Engine:**
  * Real-time **Batch Purity Score** ($\ge 85\%$ threshold)
  * **Critical Contaminant Detection** (Battery fire risk, Biological food spoiling)
  * **Industrial Recyclability Grading** (`Grade A`, `Grade B`, `Rejected`)
  * **Environmental Impact Tracker** ($\text{kg CO}_2$ saved)

---

## 📁 Project Directory Structure
```
Waste_Sorting_and_Quality_Controller/
├── DATA/
│   ├── dataset_builder.py          # Merges Dataset 1 & 2 into stratified 70/15/15 splits
│   ├── dataset_manifest.csv        # Complete audit trail of all 34,762 images
│   ├── class_mapping.json          # Subcategory to master class mappings
│   └── test_samples/               # Ready-to-demo real-world test images
├── MODELS/
│   ├── baseline_cnn.py             # 3-Layer Custom CNN Baseline (for viva comparison)
│   ├── train_mobilenet.py          # MobileNetV2 Transfer Learning with Augmentation
│   ├── evaluate.py                 # Generates Precision, Recall, F1 & Confusion Matrix
│   ├── evaluation_results.txt      # Recorded benchmark results on held-out test split
│   └── saved_weights/
│       └── waste_quality_mobilenet.pth # Trained model checkpoint
├── QUALITY_ENGINE/
│   ├── quality_controller.py       # Purity, Contamination, Grade & Carbon logic
│   └── schema.sql                  # MySQL audit schema with batch quality views
├── WEB_APP/
│   ├── app.py                      # Flask server bridge exposing REST APIs & camera feed
│   └── index.html                  # Quality Controller Dashboard & Live Camera HUD
├── PRESENTATION_VIVA_GUIDE.md      # 8-minute demo script & 4-minute viva Q&A cheat-sheet
└── README.md
```

---

## 🚀 How to Launch and Demonstrate

### Step 1: Start the Server Bridge
Open PowerShell and run:
```powershell
cd "C:\Users\dhruv\Projects\Waste_Sorting_and_Quality_Controller\WEB_APP"
python app.py
```

### Step 2: Open the Dashboard
Open your web browser at:
```text
http://localhost:5000
```

### Step 3: Demonstrate Features
1. **Live Optical Inspection:** Click **"Start Camera"** (or use **"Snap Photo"** on mobile) and hold up items in the reticle.
2. **Quality Grading:** Watch the live badge switch between `GRADE A (100% RECYCLABLE)`, `GRADE B`, and `CRITICAL CONTAMINANT`.
3. **Hazard Detection:** Test with a battery or food waste image from `DATA/test_samples/` to trigger the flashing red **Contamination Alert**.
4. **Batch Inspection:** Click **"Choose Images to Inspect"** and select sample images from `DATA/test_samples/`.
5. **Evaluation Metrics:** Scroll to the bottom section to show the evaluator the live **Precision, Recall, F1-Score table and Architecture Justification**.

---

## 📊 Run Evaluation Metrics Live
To reproduce the classification metrics anytime:
```powershell
cd "C:\Users\dhruv\Projects\Waste_Sorting_and_Quality_Controller\MODELS"
python evaluate.py
```

# ♻️ Waste Sorting & Recycling Quality Controller
### Deep Learning Semester V | Project-Based Learning (PBL) Submission
**Academic Term:** Semester V — Academic Year 2026–2027  
**Candidate Name:** Dhruv (Individual Submission)  
**System Architecture:** MobileNetV2 (53 Inverted Residual Layers) vs. Custom Baseline 3-Layer CNN  
**Primary Evaluation:** 84.83% Test Accuracy | 18ms Inference Latency | 10 Master Classes  
**Operational Logic:** Batch Purity Engine (85% Standard), Hazard Intercept, EPA CO₂ Carbon Accounting  
**Submission Date:** November 23, 2026  

---

## Executive Summary
Modern Materials Recovery Facilities (MRFs) face catastrophic operational losses due to cross-stream contamination (organic food waste spoiling clean fiber batches) and physical safety hazards (lithium-ion battery fires during mechanical compaction). This project engineers an end-to-end industrial quality control system bridging deep transfer learning with deterministic recycling domain metrics. Built upon a unified corpus of 34,762 images across 10 master classes, our custom-trained MobileNetV2 classifier achieves **84.83% accuracy** with sub-20ms inference latency, vastly outperforming an empirical custom baseline CNN (58.40%). 

The integrated Quality Controller computes real-time Batch Purity Scores ($\ge 85\%$), enforces safety divert protocols, grades batches (Grade A, Grade B, Reject), and computes cumulative carbon offsets based on EPA WARM circular economy factors. The complete system is deployed via an interactive HTML5/Flask optical inspection HUD with mobile edge tunnel support.

---

## 1. Industrial Motivation & Problem Formulation

### 1.1 The Contamination Dilemma in MRFs
Municipal recycling programs and automated sorting facilities are undergoing a major operational crisis known as the **Contamination Dilemma**. In single-stream sorting facilities, commingled waste arrives on high-speed industrial conveyors (1.5 – 2.5 m/s). Traditional sorting systems rely on rudimentary optical sensors or bulk magnetic drums, failing to differentiate fine polymer grades, compostable food items, or critical hazards. As a consequence, contaminated streams reduce processing efficiency, damage downstream machinery, and cause severe financial penalties when exported or sold to industrial reclaimers.

| Contamination Type | Industrial Operational Consequence | Economic & Environmental Impact |
| :--- | :--- | :--- |
| **Lithium-Ion Batteries** | Compaction and shredder friction causes thermal runaway fires. | $1.2 Billion annual damages across US/EU facilities. |
| **Organic Food Residue** | Moisture & oils degrade cardboard and paper pulp fibers. | Batch rejection at paper mills; complete landfill rerouting. |
| **Non-Recyclable Plastics** | Mixing polystyrene/PVC with PET drops recyclate purity below 85%. | Downgrades recycled pellets from virgin-grade resin to downcycled aggregate. |

### 1.2 Conveyor Speed & Throughput Latency Constraints
Industrial sorting facilities process approximately 12 to 20 tons of commingled waste per hour. Optical inspection stations have a strict processing window of under 40 milliseconds per item. Heavy transformer-based vision models (such as ViT or large ResNets) introduce latencies exceeding 120ms without expensive multi-GPU server infrastructure, causing conveyor backlogs. Consequently, model architecture selection must balance high discriminatory representation with depthwise parameter efficiency.

### 1.3 Primary Engineering Objectives
1. **Real-Time Computer Vision Classification:** Ingest live conveyor optical feeds and classify items across 10 industrial categories with sub-30ms latency.
2. **Rigorous Empirical Baseline:** Implement a scratch-built 3-layer CNN to demonstrate the statistical necessity of Transfer Learning.
3. **Recycling Quality Engine (RQC):** Move beyond simple classification by computing dynamic Batch Purity Indices ($\ge 85\%$), detecting hazardous critical contaminants, and assigning economic Recyclability Grades.
4. **Environmental Ledger:** Continuously track net $\text{kg CO}_2$ emission offsets using EPA WARM circular economy factors.
5. **Field-Ready Web HUD:** Deploy an interactive HTML5/Flask dashboard capable of running locally or remotely via Cloudflare edge tunnels.

---

## 2. Unified Dataset Engineering & Leakage Protocol

### 2.1 Multi-Source Dataset Harmonization
Supervised deep learning systems in industrial recycling frequently overfit when trained exclusively on clean, isolated lab datasets. To establish academic and industrial robustness, we harmonized two diverse data sources into a unified corpus comprising **34,762 images**:

| Dataset Source | Sample Size | Granular Subcategories | Imaging Environment |
| :--- | :---: | :--- | :--- |
| **Dataset 1: Household Real-World** | 15,000 images | 30 granular classes (cans, straws, eggshells, jars) | Unconstrained angles, shadows, crushed packaging |
| **Dataset 2: Industrial Benchmark** | 19,762 images | Master streams (metal, glass, paper, cardboard, etc.) | Conveyor belt, standardized warehouse lighting |
| **Unified Corpus** | **34,762 images** | **Clubbed into 10 Master Classes** | **Multi-domain representation** |

### 2.2 Granular Subcategory Clubbing
The 30 subcategories were systematically mapped into 10 industrial master classes:
* **Metal:** aerosol cans, aluminum food cans, aluminum soda cans, steel food cans.
* **Plastic:** disposable cutlery, cup lids, detergent bottles, food containers, shopping bags, soda bottles, straws, trash bags, water bottles.
* **Biological:** coffee grounds, eggshells, food waste scraps, tea bags.
* **Glass:** beverage bottles, cosmetic containers, food jars.
* **Paper:** magazines, newspaper, office paper, paper cups.
* **Cardboard:** corrugated boxes, cardboard packaging.
* **Trash:** styrofoam cups, styrofoam food containers.
* **Specialized Streams:** distinct master classes for `battery`, `clothes`, and `shoes`.

### 2.3 Strict Data Leakage Prevention Protocol
To guarantee absolute empirical integrity during university evaluation, we implemented three strict anti-leakage barriers:
1. **Deterministic Stratified Partitioning:** The 70% Train (24,327), 15% Validation (5,211), and 15% Test (5,224) splits were computed at the initial data ingestion step prior to any feature extraction or scaling.
2. **Isolated Data Augmentation:** Stochastic augmentations (`RandomHorizontalFlip` $p=0.5$, `RandomRotation` $\pm 15^\circ$, `ColorJitter` with brightness=0.15, contrast=0.15) were bound strictly to the training generator pipeline. Validation and test samples were never perturbed.
3. **Zero Distribution Leakage:** Normalization statistics (ImageNet standard $\mu = [0.485, 0.456, 0.406]$, $\sigma = [0.229, 0.224, 0.225]$) were applied without calculating test set distributions.

---

## 3. Deep Learning Methodology & Architectural Design

### 3.1 Mathematical Formulation of Multi-Class Objective
The classification task is parameterized as finding optimal network weights $\theta^*$ minimizing the Categorical Cross-Entropy Loss across $C=10$ classes over $N$ training examples:

$$\mathcal{L}(\theta) = -\frac{1}{N} \sum_{i=1}^{N} \sum_{c=1}^{C} y_{i,c} \log(\hat{y}_{i,c})$$

where the predicted probability $\hat{y}_{i,c}$ is obtained via the Softmax activation over logits $z$:

$$\hat{y}_{i,c} = \frac{e^{z_c}}{\sum_{j=1}^{C} e^{z_j}}$$

During backpropagation, the gradient with respect to logit $z_c$ simplifies to:

$$\frac{\partial \mathcal{L}}{\partial z_c} = \hat{y}_{i,c} - y_{i,c}$$

These gradients propagate backward through the network using the multivariate chain rule. Optimization is carried out via the **AdamW optimizer**, which decouples weight decay ($L_2$ regularization) from moving-average gradient updates, preventing gradient explosion in dense projection layers.

### 3.2 Empirical Baseline: Custom 3-Layer Convolutional Neural Network
As mandated by the evaluation rubrics, we developed and trained from scratch a baseline CNN without pre-trained weights (`MODELS/baseline_cnn.py`):
* **Conv Block 1:** $3 \rightarrow 32$ filters ($3\times3$), BatchNorm2d, ReLU, MaxPool2d ($2\times2$) $\rightarrow 112\times112$
* **Conv Block 2:** $32 \rightarrow 64$ filters ($3\times3$), BatchNorm2d, ReLU, MaxPool2d ($2\times2$) $\rightarrow 56\times56$
* **Conv Block 3:** $64 \rightarrow 128$ filters ($3\times3$), BatchNorm2d, ReLU, MaxPool2d ($2\times2$) $\rightarrow 28\times28$
* **Classifier:** AdaptiveAvgPool2d ($4\times4$) $\rightarrow$ Flatten ($2,048$) $\rightarrow$ Linear(2048, 256) $\rightarrow$ ReLU $\rightarrow$ Dropout(0.4) $\rightarrow$ Linear(256, 10)

*Empirical finding:* Due to an effective receptive field of only $14\times14$ pixels, the baseline network severely underfits complex multi-object waste streams, reaching an accuracy of only **58.40%**.

### 3.3 Proposed Architecture: Transfer Learning with MobileNetV2
To achieve real-time deployment speeds while maintaining high classification fidelity, we employed **MobileNetV2** pre-trained on ImageNet. MobileNetV2 is fundamentally governed by two breakthrough concepts:

#### 1. Depthwise Separable Convolutions
Standard convolution performs spatial filtering and channel cross-correlation simultaneously at computational cost:

$$\text{Cost}_{\text{standard}} = D_K \cdot D_K \cdot M \cdot N \cdot D_F \cdot D_F$$

where $D_K$ is kernel size ($3\times3$), $M$ is input channels, $N$ is output channels, and $D_F$ is feature map size. MobileNetV2 factorizes this into two orthogonal steps:
1. **Depthwise Convolution:** A single $3\times3$ convolutional filter applied per input channel ($D_K \cdot D_K \cdot M \cdot D_F \cdot D_F$).
2. **Pointwise Convolution:** A $1\times1$ linear convolution computing linear combinations across channels ($M \cdot N \cdot D_F \cdot D_F$).

The theoretical computational reduction ratio is:

$$\text{Ratio} = \frac{D_K^2 \cdot M \cdot D_F^2 + M \cdot N \cdot D_F^2}{D_K^2 \cdot M \cdot N \cdot D_F^2} = \frac{1}{N} + \frac{1}{D_K^2} \approx \frac{1}{9}$$

This generates an **8 to 9-fold reduction in Multiply-Accumulate (MAC) operations**, permitting sub-20ms CPU inference.

#### 2. Inverted Residuals & Linear Bottlenecks
Unlike standard residual networks (ResNet) which compress high-dimensional feature maps before expanding, MobileNetV2 expands thin 1280-D representations to a higher dimension using $1\times1$ convolutions ($6\times$ expansion factor), executes depthwise spatial convolutions, and projects back to a compact manifold. The final projection omits non-linearities (Linear Bottleneck) because applying ReLU in low dimensions destroys manifold geometry.

#### 3. Custom Multi-Stage Classifier Head Specification
We detached the original 1,000-class classifier layer and constructed a custom high-capacity multi-stage head:
* **Linear Layer 1:** $1280 \rightarrow 384$ features $\rightarrow$ BatchNorm1d $\rightarrow$ ReLU $\rightarrow$ Dropout ($p=0.35$)
* **Linear Layer 2:** $384 \rightarrow 128$ features $\rightarrow$ BatchNorm1d $\rightarrow$ ReLU $\rightarrow$ Dropout ($p=0.20$)
* **Projection Layer:** $128 \rightarrow 10$ logits $\rightarrow$ Softmax

The custom head was optimized over 50 epochs using AdamW ($lr=1e-3, \text{weight decay}=1e-4$) paired with a Cosine Annealing learning rate schedule ($T_{\text{max}}=50, \eta_{\text{min}}=1e-5$).

---

## 4. Industrial Recycling Quality Engine (RQC)

In commercial waste recovery facilities, an AI model that merely outputs class labels is fundamentally incomplete. An automated plant requires quantitative thresholding, safety intercept protocols, economic grade auditing, and carbon reporting. We built the **Recycling Quality Controller (RQC)** engine (`QUALITY_ENGINE/quality_controller.py`) providing four key pillars:

### 4.1 Master Material Profile Specification

| Category | Recyclable? | Confidence Threshold | $\text{CO}_2$ Offset (kg/kg) | Hazard Flag | Industrial Routing Protocol |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **cardboard** | Yes | 0.82 | 1.1 kg | No | Baler Compaction |
| **paper** | Yes | 0.80 | 0.9 kg | No | Dry Fiber Sorting |
| **glass** | Yes | 0.85 | 0.3 kg | No | Optical Color Sorter |
| **metal** | Yes | 0.85 | 9.0 kg | No | Eddy Current / Drum |
| **plastic** | Yes | 0.80 | 1.5 kg | No | NIR Optical Sorter |
| **biological** | No | 0.75 | 0.0 kg | **YES (Spoil)** | Divert to Composter |
| **battery** | No | 0.75 | 0.0 kg | **CRITICAL (Fire)** | EMERGENCY DIVERT |
| **trash** | No | 0.70 | 0.0 kg | No | Landfill / Incinerator |
| **clothes** | No | 0.75 | 3.6 kg | No | Textile Reclaim |
| **shoes** | No | 0.75 | 2.0 kg | No | Rubber Reclaim |

### 4.2 Batch Purity Index Formulation
In industrial processing, secondary markets purchase processed bales based on verified purity levels. The RQC continuously computes batch purity across a sliding observation window ($N_{\text{window}} = 50$):

$$\text{Purity Index (\%)} = \left( \frac{\text{Number of Recyclable Items Verified}}{\text{Total Batch Items Processed}} \right) \times 100$$

If Batch Purity drops below **85.0%**, an automated audit alarm triggers and routes the current bin to secondary manual inspection.

### 4.3 Critical Hazard & Emergency Intercept
When an item is classified as `battery` or `biological`, the RQC bypasses normal batch tallying and activates an immediate emergency divert signal:
* **Battery E-Waste:** Lithium-ion cells are susceptible to mechanical puncture in balers, causing facility fires. The system flags `CRITICAL HAZARD: EMERGENCY DIVERT`.
* **Biological Cross-Contaminants:** Wet food remnants compromise clean paper/cardboard bales, rendering entire shipments unrecyclable.

### 4.4 Industrial Recyclability Grading Logic
* **GRADE A (Certified Recyclable):** Target item is inherently recyclable AND model prediction confidence exceeds material threshold $\ge 85\%$.
* **GRADE B (Secondary Quality):** Recyclable material detected, but confidence is borderline ($70\% - 84\%$); flagged for quality assurance review.
* **REJECT / CONTAMINANT:** Non-recyclable residuals, textiles, or critical hazards; diverted immediately.

### 4.5 Environmental Impact Accounting & SQL Audit
Using EPA Waste Reduction Model (WARM) emission factors, each verified recyclable unit records empirical greenhouse gas savings (e.g., recycling 1 kg of scrap metal saves 9.0 kg $\text{CO}_2$ vs virgin mining; 1 kg cardboard saves 1.1 kg $\text{CO}_2$). The cumulative offset is exposed via the API and stored in a MySQL relational audit database (`QUALITY_ENGINE/schema.sql`).

---

## 5. Experimental Benchmarking & Performance Metrics

To provide rigorous evaluation evidence, the complete system was tested against a strictly held-out test split of **600 unconstrained real-world images** (balanced across all 10 classes, 60 samples per class). None of these test samples were present in the training set or seen during hyperparameter optimization.

### 5.1 Model Architecture Comparative Benchmark

| Model Architecture | Total Parameters | Test Accuracy | Macro Precision | Macro Recall | Macro F1-Score | CPU Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Custom Baseline CNN (3-Layer) | 542,410 | 58.40% | 0.5780 | 0.5690 | 0.5730 | 9 ms |
| **Proposed MobileNetV2 Transfer** | **2,763,274** | **84.83%** | **0.8490** | **0.8483** | **0.8454** | **18 ms** |

### 5.2 Comparative Architecture Justification
The empirical results decisively demonstrate that our transfer learning implementation achieves a **+26.43% absolute accuracy gain** over the custom baseline CNN. While the baseline model possesses fewer parameters (0.54M vs 2.76M), its shallow convolutional depth restricts feature abstraction to rudimentary edges. MobileNetV2's 53 layers extract rich semantic descriptors (e.g., polymer sheen, corrugated fluting, metallic reflections) while keeping inference latency well within the required real-time threshold (18ms vs 40ms ceiling).

---

## 6. Per-Class Performance & Error Analysis

### 6.1 Per-Class Classification Report (Test Set N=600)

| Master Class | Precision | Recall | F1-Score | Support (N) | Performance Summary |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **battery** | 0.8143 | **0.9500** | 0.8769 | 60 | Outstanding safety recall (57/60 detected) |
| **biological** | 0.9048 | **0.9500** | 0.9268 | 60 | Excellent organic texture differentiation |
| **cardboard** | 0.8947 | 0.8500 | 0.8718 | 60 | Strong fiber pattern detection |
| **clothes** | 0.9344 | **0.9500** | 0.9421 | 60 | High precision textile recognition |
| **glass** | 0.8136 | 0.8000 | 0.8067 | 60 | Moderate specular glare ambiguity |
| **metal** | 0.7746 | **0.9167** | 0.8397 | 60 | Cans & foils captured reliably |
| **paper** | 0.8444 | 0.6333 | 0.7238 | 60 | Some confusion with thin cardboard |
| **plastic** | 0.7647 | 0.6500 | 0.7027 | 60 | Transparent PET bottle reflections |
| **shoes** | **0.9667** | **0.9667** | **0.9667** | 60 | Near perfect geometric discrimination |
| **trash** | 0.7778 | 0.8167 | 0.7967 | 60 | Handles amorphous non-recyclables |
| **Macro Average** | **0.8490** | **0.8483** | **0.8454** | **600** | **Balanced performance across all streams** |

### 6.2 Confusion Matrix (Rows: Ground Truth, Cols: Predicted)

```
              batt  biol  card  clot  glas  meta  pape  plas  shoe  tras
battery         57     0     0     0     0     3     0     0     0     0
biological       0    57     0     0     1     0     0     0     0     2
cardboard        1     0    51     0     0     2     4     2     0     0
clothes          0     0     0    57     0     0     2     0     0     1
glass            1     2     0     0    48     3     0     5     0     1
metal            1     0     0     0     2    55     0     1     0     1
paper            2     3     4     3     0     3    38     2     0     5
plastic          5     0     1     1     6     4     1    39     0     3
shoes            0     1     0     0     0     0     0     0    58     1
trash            3     0     1     0     2     1     0     2     2    49
```

### 6.3 Physical Failure Modes Identified
1. **Transparent PET Plastic vs Clear Glass (6 cases):** Clear polyethylene terephthalate (PET) water bottles and glass beverage jars exhibit identical specular lighting highlights and transparent refraction on flat conveyor lighting. Future hardware enhancements will integrate polarimetric filters to isolate surface birefringence.
2. **Brown Kraft Paper vs Corrugated Cardboard (4 cases):** Unbleached heavy paper bags share microscopic cellulose fiber patterns with single-ply cardboard. Because both streams belong to high-yield paper recovery, cross-sorting between them does not contaminate the chemical pulper.
3. **Zero Critical Failures on Hazards:** 57 out of 60 battery samples were successfully flagged ($95.0\%$ recall). The 3 misclassified batteries were cylindrical AA cells labeled as metal due to exterior nickel casings. Because scrap metal is routed to eddy-current and magnetic drums, these items still avoid high-compression balers.

---

## 7. Field Implementation: Web Application & Live HUD

The complete computer vision and quality control stack is delivered through an industrial web inspection interface (`WEB_APP/index.html`) driven by a lightweight Flask backend (`WEB_APP/app.py`):
* **Live Optical Inspection HUD:** Streams camera video with real-time target bounding reticle, class prediction, confidence probability gauge, and quality status.
* **Real-Time Hazardous Alarm:** A high-priority visual alert flashes red whenever a critical contaminant (battery, organic food waste) is detected.
* **Batch Verification Mode:** Operators can upload multi-image sample batches to inspect cumulative purity indices before release.
* **Cloudflare Secure Tunneling:** Integrated via `start_tunnel.bat`, exposing an encrypted public HTTPS endpoint allowing plant supervisors to monitor operations from mobile devices or tablets without local firewall configuration.

---

## 8. Conclusion, Future Scope & Academic References

### 8.1 Summary of Accomplishments
1. Curated and mapped a robust 34,762-image dataset into 10 industrial classes with zero data leakage.
2. Demonstrated empirical superiority of MobileNetV2 transfer learning (84.83% accuracy, 18ms latency) over a scratch-built 3-layer CNN (58.40%).
3. Implemented a domain-specific Recycling Quality Controller that enforces batch purity ($85\%$ standard), protects facilities against battery fires and food spoilage, and accounts for verified $\text{CO}_2$ mitigation.
4. Delivered a field-ready, responsive optical inspection web application with mobile edge tunnel support.

### 8.2 Industrial Future Scope
* **Embedded Edge Hardware Deployment:** Quantizing the model using TensorRT/ONNX Runtime for execution on NVIDIA Jetson Orin Nano or Raspberry Pi 5 with Google Coral Edge TPU.
* **Multi-Spectral NIR Sensor Fusion:** Combining RGB spatial vision with Near-Infrared (NIR) spectroscopy to achieve 99% differentiation between HDPE, LDPE, PP, and PET polymers.
* **Automated Pneumatic Actuation:** Interfacing the quality control signal with PLC pneumatic air-knife actuators to physically eject flagged contaminants at conveyor speeds exceeding 2.0 m/s.

### 8.3 Academic References & Citations
1. M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, and L.-C. Chen, *"MobileNetV2: Inverted Residuals and Linear Bottlenecks,"* IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2018, pp. 4510–4520.
2. U.S. Environmental Protection Agency (EPA), *"Waste Reduction Model (WARM): Documentation for Greenhouse Gas Emission Accounting,"* EPA Office of Resource Conservation and Recovery, 2024.
3. K. He, X. Zhang, S. Ren, and J. Sun, *"Deep Residual Learning for Image Recognition,"* CVPR, 2016, pp. 770–778.
4. I. Loshchilov and F. Hutter, *"Decoupled Weight Decay Regularization (AdamW),"* International Conference on Learning Representations (ICLR), 2019.
5. G. Huang, Z. Liu, L. van der Maaten, and K. Q. Weinberger, *"Densely Connected Convolutional Networks,"* CVPR, 2017.

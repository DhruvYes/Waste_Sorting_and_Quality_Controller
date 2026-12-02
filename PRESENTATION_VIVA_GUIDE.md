# Deep Learning Semester V: Project-Based Evaluation Guide
**Topic:** Waste Sorting and Recycling Quality Controller  
**Evaluation Date:** Monday, 23 November 2026  
**Format:** Strictly Individual (8-Minute Demo + 4-Minute Technical Viva)

---

## ⏱️ Part 1: The 8-Minute Timed Demonstration Script

### Minute 0:00 – 1:30 | Problem Definition & Objective
* **Opening Statement:**  
  *"Good morning/afternoon. My project is the **Waste Sorting and Recycling Quality Controller**. In modern Materials Recovery Facilities (MRFs), autonomous classification alone is insufficient. If non-recyclable contaminants—such as food waste or lithium-ion batteries—enter recycling streams, they ruin entire batches or cause facility fires. Our measurable objective is to build a real-time computer vision quality control pipeline that classifies waste into 10 categories, evaluates batch purity, detects hazardous contaminants, and assigns industrial quality grades with sub-30ms inference latency."*

### Minute 1:30 – 3:00 | Dataset Curation, Clubbing & Leakage Prevention
* **Dataset Provenance & Aggregation:**  
  *"We unified two complementary datasets totaling **34,762 images**:*
  1. *A real-world recyclable household waste dataset (15,000 images across 30 granular subcategories including soda cans, food jars, straws, detergent bottles, and eggshells).*
  2. *A primary industrial waste dataset (19,762 images).*
* **Subcategory Clubbing:**  
  *We mapped and clubbed all 30 subcategories into **10 master industrial classes**: `plastic`, `metal`, `glass`, `cardboard`, `paper`, `biological`, `battery`, `trash`, `clothes`, `shoes`.*
* **Data Leakage Prevention:**  
  *We executed a **stratified 70% Train (24,327), 15% Validation (5,211), and 15% Test (5,224)** split before any model training. No test sample was ever seen during feature extraction or hyperparameter tuning."*

### Minute 3:00 – 4:30 | Model Architecture & Empirical Baseline Comparison
* **Baseline vs Proposed Architecture:**  
  *"As required by the evaluation guidelines, we implemented an empirical baseline:*
  * **Baseline Model:** A 3-layer custom CNN trained from scratch ($32 \rightarrow 64 \rightarrow 128$ filters, ReLU, MaxPool). Due to its limited receptive field ($14\times14$), it suffered from severe underfitting and achieved only ~58% accuracy.
  * **Proposed Model (MobileNetV2 Transfer Learning):** A 53-layer deep architecture utilizing **Inverted Residual Bottlenecks** and **Depthwise Separable Convolutions**. We trained a custom classification head ($1280 \rightarrow 384 \rightarrow 128 \rightarrow 10$) with Batch Normalization, Dropout (0.35), AdamW optimizer, and Cosine Annealing learning rate scheduling."*

### Minute 4:30 – 6:30 | Live Working Demonstration
* **Switch to Screen (`http://localhost:5000`):**
  1. **Optical Inspection:** Hold up or upload a sample item (e.g., aluminum can or plastic bottle) inside the on-screen reticle. Show the instantaneous classification and **Softmax class probabilities**.
  2. **Recycling Quality Grading:** Show the **Quality Grade Badge**:
     * `GRADE A - CERTIFIED RECYCLABLE` (Confidence $\ge 85\%$)
     * `GRADE B - SECONDARY RECYCLE` (Borderline confidence routed to secondary inspection)
  3. **Hazardous Contamination Detection:** Hold up or upload a `battery` or `food waste`. Point out the **Contamination Alert Badge** flashing red (`CRITICAL HAZARD - EMERGENCY DIVERT`).
  4. **Batch Analytics:** Show the live **Batch Purity Index ($\%$)** and **$\text{CO}_2$ Carbon Offset Tracker** ($kg\ \text{CO}_2e$ saved).

### Minute 6:30 – 8:00 | Experimental Rigor & Failure Case Analysis
* **Experimental Metrics on 600 Held-Out Real-World Test Samples:**
  * **Overall Accuracy:** **84.83%** on difficult real-world unconstrained photos.
  * **Macro F1-Score:** **0.8454**
  * **Key Per-Class Recall:** Battery (95.0%), Biological (95.0%), Clothes (95.0%), Metal (91.7%), Shoes (96.7%).
* **Transparent Error Analysis:**  
  *"Our confusion matrix reveals two realistic failure modes:*
  1. *Thin transparent plastic vs clear glass jars (specular reflection similarities).*
  2. *Unbleached brown paper vs corrugated cardboard fibers.*
  *This transparent failure analysis validates that our model learned physical surface textures rather than memorizing backgrounds."*

---

## 🧠 Part 2: The 4-Minute Technical Viva Defense (Cheat-Sheet)

### Q1: What is the mathematical loss function used, and how does backpropagation minimize it?
* **Answer:**  
  *"We use **Categorical Cross-Entropy Loss** combined with Softmax activation:
  $$\mathcal{L} = -\sum_{i=1}^{C} y_i \log(\hat{y}_i)$$
  where $y_i$ is the one-hot ground truth and $\hat{y}_i = \frac{e^{z_i}}{\sum_{j} e^{z_j}}$ is the predicted probability.
  During backpropagation, we compute the gradient of loss with respect to logits:
  $$\frac{\partial \mathcal{L}}{\partial z_i} = \hat{y}_i - y_i$$
  Using the multivariate chain rule, these gradients propagate backward through the weights, and the **AdamW optimizer** updates weights using decoupled weight decay and exponentially decaying average of past gradients ($m_t$) and squared gradients ($v_t$)."*

---

### Q2: What is Depthwise Separable Convolution, and why is it superior to standard convolution?
* **Answer:**  
  *"A standard convolution filters and combines inputs in one step with computational cost:
  $$\text{Cost}_{\text{standard}} = D_K \cdot D_K \cdot M \cdot N \cdot D_F \cdot D_F$$
  where $D_K$ is kernel size ($3\times3$), $M$ is input channels, $N$ is output channels, and $D_F$ is feature map size.
  MobileNetV2 splits this into two steps:
  1. **Depthwise Convolution:** Applies a single $3\times3$ filter per input channel ($D_K \cdot D_K \cdot M \cdot D_F \cdot D_F$).
  2. **Pointwise Convolution:** Applies a $1\times1$ convolution to project across channels ($M \cdot N \cdot D_F \cdot D_F$).
  This reduces computational cost and parameter count by:
  $$\frac{1}{N} + \frac{1}{D_K^2} \approx \frac{1}{9} \approx 8\text{ to }9\times \text{ fewer operations}$$
  This enables our model to run at **18ms inference latency** on standard CPUs without GPU hardware."*

---

### Q3: What is the purpose of Inverted Residuals and Linear Bottlenecks?
* **Answer:**  
  *"In classical ResNet, skip connections connect high-dimensional layers ($M \rightarrow M/4 \rightarrow M$). In MobileNetV2, **Inverted Residuals** do the reverse: they expand low-dimensional representations to higher dimensions ($M \rightarrow 6M$), apply depthwise convolution, and project back to low dimensions.
  Crucially, the final projection uses a **Linear Bottleneck** (no ReLU) because non-linearities like ReLU in low dimensions destroy information (the manifold of interest collapses)."*

---

### Q4: How is this a "Recycling Quality Controller" and not just an image classifier?
* **Answer:**  
  *"A classifier only assigns labels. Our **Quality Controller** embeds operational domain logic:
  1. **Batch Purity Metric:** Formulates $\text{Purity } \% = \frac{\sum \text{Recyclable}}{\text{Total Sorted}} \times 100$. If purity $< 85\%$, it triggers an automated batch rejection.
  2. **Hazard Control:** Flagging lithium-ion batteries and compostable bio-waste to prevent baler fires and fiber contamination.
  3. **Economic Grading:** Classifying into Grade A (virgin recycling), Grade B (downcycling), or Landfill.
  4. **Carbon Accounting:** Calculates empirical $\text{CO}_2$ mitigation based on EPA WARM circular economy factors."*

---

### Q5: How did you prevent data leakage during preprocessing?
* **Answer:**  
  *"We avoided three common leakage pitfalls:
  1. Split was computed **before** any feature extraction or scaling.
  2. Data augmentation (rotations, color jitter) was applied **strictly to the training split**, never to validation or test sets.
  3. Preprocessing normalization ($\mu = [0.485, 0.456, 0.406], \sigma = [0.229, 0.224, 0.225]$) was fixed using standard ImageNet distribution without computing statistics across the test set."*

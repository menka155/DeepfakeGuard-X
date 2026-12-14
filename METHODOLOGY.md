# EXPERIMENTAL METHODOLOGY & MATHEMATICAL FORMULATION: DeepfakeGuard-X

---

## 1. Research Hypothesis

We hypothesize that:
1. Spatial CNN backbones trained purely on RGB images disproportionately rely on high-frequency generator-specific textures that are easily destroyed by JPEG/video compression or absent in unseen generators.
2. Combining hierarchical RGB spatial features with multi-band 2D Discrete Cosine Transform (DCT) frequency representations—trained under robustness augmentations and clean-degraded consistency regularization—reduces the cross-generator generalization gap and improves resilience to post-processing.

This hypothesis is tested neutrally: if frequency fusion or consistency regularization fails to improve out-of-distribution generalization on a given dataset, the framework reports the exact negative or null result.

---

## 2. Mathematical Formulation of SFR-Net

### 2.1 Spatial Feature Branch
Given an aligned, normalized RGB facial image $\mathbf{X} \in \mathbb{R}^{3 \times H \times W}$, the spatial backbone $\Phi_s$ extracts a spatial feature map followed by global average pooling:
$$\mathbf{f}_s = \text{GAP}(\Phi_s(\mathbf{X})) \in \mathbb{R}^{D_s}$$

### 2.2 2D DCT Frequency Branch & Band Decomposition
First, luminance conversion produces a single-channel intensity image $\mathbf{I} \in \mathbb{R}^{H \times W}$. Using the orthonormal 1D DCT-II transformation matrix $\mathbf{C} \in \mathbb{R}^{H \times H}$ with entries:
$$C_{k, n} = \alpha_k \cos\left(\frac{\pi (2n + 1) k}{2H}\right), \quad \alpha_0 = \sqrt{\frac{1}{H}}, \quad \alpha_{k>0} = \sqrt{\frac{2}{H}}$$
the 2D DCT spectrum is computed via separable matrix multiplication:
$$\mathbf{F} = \mathbf{C} \, \mathbf{I} \, \mathbf{C}^\top \in \mathbb{R}^{H \times W}$$

Normalized radial frequency coordinates $r(u, v) = \sqrt{(u/H)^2 + (v/W)^2} / \sqrt{2} \in [0, 1]$ partition the spectrum into three configurable bands using cutoffs $0 < r_{\text{low}} < r_{\text{high}} < 1$:
- **Low-frequency band:** $\mathcal{M}_{\text{low}}(u,v) = \mathbb{I}[r(u,v) \le r_{\text{low}}]$
- **Mid-frequency band:** $\mathcal{M}_{\text{mid}}(u,v) = \mathbb{I}[r_{\text{low}} < r(u,v) \le r_{\text{high}}]$
- **High-frequency band:** $\mathcal{M}_{\text{high}}(u,v) = \mathbb{I}[r(u,v) > r_{\text{high}}]$

For any selected subset of active bands $\mathcal{S} \subseteq \{\text{low}, \text{mid}, \text{high}\}$, the masked log-spectrum is:
$$\tilde{\mathbf{F}} = \text{Norm}\Big(\log\big(1 + |\mathbf{F} \odot \sum_{b \in \mathcal{S}} \mathcal{M}_b|\big)\Big)$$
which is processed by the lightweight CNN $\Phi_f$ to produce $\mathbf{f}_f = \Phi_f(\tilde{\mathbf{F}}) \in \mathbb{R}^{D_f}$.

### 2.3 Feature Fusion Mechanisms
After projecting both branches to a common dimension $D$: $\hat{\mathbf{f}}_s = \mathbf{W}_s \mathbf{f}_s$, $\hat{\mathbf{f}}_f = \mathbf{W}_f \mathbf{f}_f$:
1. **Concatenation (`concat`):** $\mathbf{h} = \text{ReLU}(\mathbf{W}_c [\hat{\mathbf{f}}_s \parallel \hat{\mathbf{f}}_f])$.
2. **Learnable Weighted Fusion (`weighted`):** With learnable logits $\mathbf{w} = [w_s, w_f]$ and $\boldsymbol{\alpha} = \text{softmax}(\mathbf{w})$:
   $$\mathbf{h} = \alpha_s \hat{\mathbf{f}}_s + \alpha_f \hat{\mathbf{f}}_f$$
3. **Cross-Branch Attention (`attention`):** Computes sample-adaptive gating weights $\mathbf{g} = \sigma(\mathbf{W}_g [\hat{\mathbf{f}}_s \parallel \hat{\mathbf{f}}_f]) \in (0, 1)^D$:
   $$\mathbf{h} = \mathbf{g} \odot \hat{\mathbf{f}}_s + (1 - \mathbf{g}) \odot \hat{\mathbf{f}}_f$$

### 2.4 Classification, Temperature Scaling & Predictive Uncertainty
The classification head outputs 2-class logits $\mathbf{z} = [z_0, z_1] = \mathbf{W}_{\text{cls}} \mathbf{h} + \mathbf{b}_{\text{cls}}$. With temperature parameter $T > 0$:
$$p_c = \frac{\exp(z_c / T)}{\exp(z_0 / T) + \exp(z_1 / T)}, \quad c \in \{0 \text{ (Real)}, 1 \text{ (Fake)}\}$$
Normalized predictive entropy (in $[0, 1]$ for binary classification) is:
$$H_{\text{norm}}(\mathbf{p}) = -\frac{1}{\ln 2} \sum_{c=0}^1 p_c \ln(\max(p_c, \epsilon))$$
If $H_{\text{norm}}(\mathbf{p}) > \tau_{\text{ent}}$ or $\max_c p_c < \tau_{\text{conf}}$, the detector abstains and outputs `"UNCERTAIN"`.

### 2.5 Consistency Regularization Loss
During robustness-aware training with consistency regularization enabled, each training sample yields a clean view $\mathbf{X}_{\text{clean}}$ and a degraded view $\mathbf{X}_{\text{deg}} = \mathcal{T}_{\text{rob}}(\mathbf{X}_{\text{clean}})$. The total training objective is:
$$\mathcal{L}_{\text{total}} = \frac{1}{2}\Big(\mathcal{L}_{\text{cls}}(\mathbf{z}_{\text{clean}}, y) + \mathcal{L}_{\text{cls}}(\mathbf{z}_{\text{deg}}, y)\Big) + \lambda_{\text{cons}} \, \mathcal{L}_{\text{cons}}(\mathbf{p}_{\text{clean}}, \mathbf{p}_{\text{deg}})$$
where $\mathcal{L}_{\text{cons}}$ is either the symmetric Kullback-Leibler divergence $\frac{1}{2}\big(D_{\text{KL}}(\mathbf{p}_{\text{clean}} \parallel \mathbf{p}_{\text{deg}}) + D_{\text{KL}}(\mathbf{p}_{\text{deg}} \parallel \mathbf{p}_{\text{clean}})\big)$ or mean squared error $\|\mathbf{p}_{\text{clean}} - \mathbf{p}_{\text{deg}}\|_2^2$.

---

## 3. Evaluation Metrics & Definitions

### Positive Class Convention
- **Class `1` (Positive):** Manipulated / Deepfake (`Fake`)
- **Class `0` (Negative):** Authentic / Unmanipulated (`Real`)

### Confusion Matrix & Error Rates
From true positives ($TP$), false positives ($FP$), true negatives ($TN$), and false negatives ($FN$):
- **Sensitivity / Recall (TPR):** $\frac{TP}{TP + FN}$ (fraction of fakes correctly detected).
- **Specificity (TNR):** $\frac{TN}{TN + FP}$ (fraction of real media correctly accepted).
- **False Acceptance Rate (FAR / Attack Presentation Classification Error Rate):**
  $$\text{FAR} = \text{FNR} = \frac{FN}{TP + FN}$$
  *(Proportion of manipulated/fake samples falsely accepted as authentic/real).*
- **False Rejection Rate (FRR / Bona Fide Presentation Classification Error Rate):**
  $$\text{FRR} = \text{FPR} = \frac{FP}{TN + FP}$$
  *(Proportion of authentic/real samples falsely rejected/flagged as fake).*
- **Equal Error Rate (EER):** The error rate at threshold $\theta^*$ where $\text{FAR}(\theta^*) = \text{FRR}(\theta^*)$.
- **TPR @ Fixed FPR:** True positive rate achieved when the decision threshold is set such that $\text{FPR} \le \{1\%, 5\%, 10\%\}$.

### Calibration Metrics
- **Brier Score:** $\text{BS} = \frac{1}{N} \sum_{i=1}^N (p_{i, 1} - y_i)^2$.
- **Expected Calibration Error (ECE):** Partitioning predictions into $M=10$ confidence bins $B_1, \dots, B_M$:
  $$\text{ECE} = \sum_{m=1}^M \frac{|B_m|}{N} \big|\text{acc}(B_m) - \text{conf}(B_m)\big|$$

---

## 4. Experimental Protocols (Protocols A–E)

- **Protocol A (In-Domain):** Train, validation, and test sets contain samples from the same set of generators, partitioned strictly with disjoint `video_id` and `subject_id`.
- **Protocol B (Leave-One-Generator-Out / LOGO):** Given $K$ manipulation generators $\{G_1, \dots, G_K\}$, run $K$ experiments where fold $k$ trains on $\{G_j\}_{j \neq k}$ and tests on unseen generator $G_k$.
- **Protocol C (Selected-to-Unseen Generators):** Train on a designated subset of generators $\mathcal{G}_{\text{train}}$ and evaluate on a disjoint subset $\mathcal{G}_{\text{unseen}}$.
- **Protocol D (Cross-Dataset):** Train on dataset source $D_{\text{train}}$ and evaluate on an external dataset source $D_{\text{test}}$.
- **Protocol E (Cross-Generator under Post-Processing):** Evaluate models trained under Protocol C across controlled JPEG compression, Gaussian blur, Gaussian noise, resolution scaling, color shift, and combined degradation severities.

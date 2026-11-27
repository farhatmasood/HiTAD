<div align="center">

# HiTAD

### A Clinically Validated Hierarchical Two-Stage Attention Detection Architecture for Resolving Multi-Label Overlapping Spinal Disorders

<p align="center">
  <img src="docs/GraphicalAbstract.png" alt="GraphicalAbstract" />
</p>

Multi-label annotation workflow for six spinal pathologies (top) and the HiTAD two-stage hierarchical detection architecture combining a GELAN + R-ELAN backbone, P3/P4 Area Attention, Stage-1 DDE proposals, Stage-2 MLDR multi-label refinement, and class-aware Soft-NMS (bottom).



[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://python.org)
[![PyTorch 2.0+](https://img.shields.io/badge/pytorch-2.0+-ee4c2c.svg)](https://pytorch.org)
[![Dataset](https://img.shields.io/badge/Dataset-Mendeley-orange.svg)](https://data.mendeley.com/datasets/9j9hmy8kbn/1)


[**Paper**](#citation) · [**Supplementary Material**](docs/Supplementary.pdf) · [**Dataset**](https://data.mendeley.com/datasets/9j9hmy8kbn/1) · [**Results**](#results)

</div>

---

## Highlights

- **84.90% mAP₅₀₋₉₅** on the internal test split (`1,038` T1- and T2-weighted mid-sagittal MR images from `515` patients, `8,991` annotations, patient-disjoint 70/20/10 split)
- **84.93% accuracy**, **0.7834 Macro F1**, and **79.08% mAP₅₀₋₉₅** on external cross-validation ([RSNA 2024 derivative](https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification/data), `300` T2-weighted scans, `2,562` labels)
- **4.78 percentage points** higher $\text{mAP}_{50-95}$ than the second-best detector (YOLOv26m, `80.12%`) and **22.25 percentage points** higher than RT-DETR-X (`62.65%`)
- **0.48 s end-to-end latency** per scan (`486 ms` including I/O, preprocessing, both stages, and Soft-NMS) vs. `87.67–92.43 s` for clinicians
- Independently benchmarked against two radiologists and one spinal surgeon across `350` scans (`2,994` annotations), matching Clinician 2 on overall accuracy (`0.881` vs. `0.890`, `p = 0.265`)
- Publicly available annotated [multi-disorder dataset](https://data.mendeley.com/datasets/9j9hmy8kbn/1) covering six isolated and overlapping spinal pathologies

---

## Spinal Disorders

HiTAD detects **six** spinal pathologies from T1/T2-weighted mid-sagittal lumbar MRI:

| Class ID | Abbreviation | Disorder | Annotations |
|:--------:|:------------:|:---------|:-----------:|
| 0 | **DDD** | Degenerative Disc Disease | 633 |
| 1 | **LDB** | Lumbar Disc Bulge | 2,033 |
| 2 | **IVDₙ** | Normal Intervertebral Disc (`Normal_IVD`) | 4,131 |
| 3 | **SS** | Spinal Stenosis | 1,921 |
| 4 | **TDB** | Thoracic Disc Bulge | 151 |
| 5 | **SP** | Spondylolisthesis (`Spondylolisthesis`) | 122 |

<div align="center">
<table>
<tr>
<td align="center"><img src="assets/disorders/ddd.png" width="180"/><br/><sub><b>(a) DDD:</b> IVD height loss</sub></td>
<td align="center"><img src="assets/disorders/ldb.png" width="180"/><br/><sub><b>(b) LDB:</b> Disc bulge</sub></td>
<td align="center"><img src="assets/disorders/ss.png" width="180"/><br/><sub><b>(c) SS:</b> Canal narrowing</sub></td>
<td align="center"><img src="assets/disorders/meyerding.png" width="180"/><br/><sub><b>(d) Meyerding Grading:</b> SP</sub></td>
</tr>
</table>
</div>

### Overlapping Disorders

Lumbar spine disorders frequently co-occur at the same functional spinal unit (FSU). Across the dataset, **1,119 retained pairs** (`49.3%` of FSU pairs) qualify as overlapping disorders. Empirical compatibility thresholds ($\tau_{\text{anat}} = 0.30$) and per-pair spatial thresholds ($\tau_{\text{spatial}}$) were fixed strictly on the training split ($n=726$) prior to validation and testing. Two detections form an overlapping disorder when **both** conditions hold:

**(i) Anatomical Compatibility:**

$$\mathcal{A}(c_i, c_j) = \frac{|\{(\mathbf{b}, \mathbf{b}') : c(\mathbf{b}) = c_i \wedge c(\mathbf{b}') = c_j\}|}{\min(|S_{c_i}|, |S_{c_j}|)} \geq \tau_{\text{anat}}$$

**(ii) Spatial Overlap:**

$$\text{IoU}(\mathbf{b}_i, \mathbf{b}_j) \geq \tau_{\text{spatial}}$$

| Pathology Pair | $\tau_{\text{spatial}}$ | Overlap ($\text{IoU}>0$, Train / Full) | Retained (Train / Full) | Mean IoU (Train / Full) | $\mathcal{A}(c_i,c_j)$ (Train / Full) |
|:---------------|:---------:|:-----------------:|:--------:|:---------:|:---------:|
| SS + LDB | 0.18 | 1,195 / 1,744 | 589 / 869 | 0.182 / 0.184 | 0.91 / 0.91 |
| DDD + SS | 0.15 | 151 / 224 | 95 / 136 | 0.177 / 0.175 | 0.35 / 0.35 |
| SP + LDB | 0.35 | 86 / 119 | 55 / 78 | 0.363 / 0.376 | 0.98 / 0.98 |
| DDD + SP | 0.30 | 35 / 52 | 24 / 36 | 0.353 / 0.349 | 0.41 / 0.43 |
| DDD + LDB | 0.60 | 77 / 118 | 0 / 0 | 0.602 / 0.620 | 0.18 / 0.19 |
| DDD + TDB | 0.70 | 10 / 14 | 0 / 0 | 0.755 / 0.755 | 0.10 / 0.09 |

<div align="center">
<table>
<tr>
<td align="center"><img src="assets/disorders/healthy_spine.png" width="200"/><br/><sub><b>(a)</b> Healthy Lumbar Spine</sub></td>
<td align="center"><img src="assets/disorders/non_overlapping.png" width="200"/><br/><sub><b>(b)</b> Non-Overlapping DDD</sub></td>
<td align="center"><img src="assets/disorders/multiple_overlaps.png" width="200"/><br/><sub><b>(c)</b> Multiple Overlaps</sub></td>
<td align="center"><img src="assets/disorders/single_overlap.png" width="200"/><br/><sub><b>(d)</b> SP + LDB Overlap</sub></td>
</tr>
</table>
</div>

---

## Architecture

<div align="center">
<img src="assets/architecture.png" width="95%"/>
<br/>
<sub><b>HiTAD Architecture.</b> A hybrid GELAN + R-ELAN backbone feeds multi-scale features through an FPN neck with Area Attention (A²). The two-stage detection head applies a Stage-1 Disjoint Disorder Extractor (DDE) on non-overlapping cases to emit candidate FSU proposals, followed by a Stage-2 Multi-Label Disorder Refiner (MLDR) with 7×7 RoIAlign to detect all six classes and class-aware Gaussian Soft-NMS post-processing.</sub>
</div>

### Backbone: GELAN + R-ELAN

Each T1- or T2-weighted mid-sagittal slice is resized and replicated to $384 \times 384 \times 3$ and processed independently without paired T1–T2 cross-modal fusion. The shared backbone integrates **GELAN** (from YOLOv9) for gradient propagation and **R-ELAN** (from YOLOv12) for residual aggregation, producing three feature maps at strides 8, 16, and 32:

$$\{P_3, P_4, P_5\} \in \mathbb{R}^{48 \times 48},\ \mathbb{R}^{24 \times 24},\ \mathbb{R}^{12 \times 12}$$

### Neck: FPN + Area Attention (A²)

The Feature Pyramid Network neck incorporates R-ELAN blocks and **Area Attention (A²)** modules at $P_3/P_4$ levels, balancing fine dural boundaries (SS $< 3\,\text{mm}$) with large vertebral displacements (SP $> 30\,\text{mm}$). The output refined feature maps are $\{P_3', P_4', P_5'\}$.

### Stage 1: Disjoint Disorder Extractor (DDE)

Stage 1 processes non-overlapping cases via a decoupled **softmax classifier** and CIoU regression head over $\{P_3', P_4', P_5'\}$:

$$\mathcal{Y}^{(1)} \in \mathbb{R}^{N_1 \times (C_1 + 5)}$$

where $N_1$ is the anchor count, $C_1$ is the class count, and $\hat{o}_i$ is the objectness score used to filter candidate FSU proposals $\hat{\mathcal{B}}^{(1)}$ ($\hat{o}_i \ge \tau_{\text{obj}}$). The DDE loss combines inverse-frequency Focal Loss and CIoU regression ($\lambda = 1.0$):

$$\mathcal{L}_{\text{DDE}} = \mathcal{L}_{\text{FL}} + \frac{\lambda}{N_1}\sum_{i=1}^{N_1}\Big(1 - \text{IoU}(b_i, \hat{b}_i) + \frac{\rho^2(b_i, \hat{b}_i)}{c^2} + \alpha v\Big)$$

**Focal Loss** addresses class imbalance ($\text{IVD}_n$: 45.9\% vs.\ SP: 1.36\%, TDB: 1.68\%, $w_k = 1/n_k$):

$$\mathcal{L}_{\text{FL}} = -\frac{1}{N} \sum_{i=1}^{N} \sum_{k=1}^{6} w_k \cdot y_{ik} \cdot (1 - \hat{p}_{ik})^{\gamma} \cdot \log(\hat{p}_{ik})$$

### Stage 2: Multi-Label Disorder Refiner (MLDR)

Stage 2 pools $7 \times 7$ **RoIAlign** features $\mathcal{X}_i'$ from $\{P_3', P_4', P_5'\}$ for every candidate proposal $b_i \in \hat{\mathcal{B}}^{(1)}$ and detects **all six classes** ($C_2 = 6$: DDD, $\text{IVD}_n$, SS, SP, LDB, TDB) via independent **Bernoulli sigmoid** classifiers and refined box regression $\mathcal{Y}^{(2)} \in \mathbb{R}^{N_2 \times (C_2 + 4)}$. Isolated pathologies activate one sigmoid output, whereas co-occurring pathologies activate multiple concurrent labels under the training-calibrated rule ($\mathcal{A} \ge 0.30 \land \text{IoU} \ge \tau_{\text{spatial}}$). MLDR is trained with Weighted Binary Cross-Entropy ($\mathcal{L}_{\text{WBCE}}$, $w_k = 1/n_k$) plus CIoU regression, and predictions pass through class-aware Gaussian Soft-NMS ($\sigma = 0.5$):

$$\mathcal{L}_{\text{WBCE}} = -\frac{1}{N_2} \sum_{i=1}^{N_2} \sum_{k=1}^{C_2} w_k \Big[ y_{ik} \log(\hat{p}_{ik}) + (1 - y_{ik}) \log(1 - \hat{p}_{ik}) \Big]$$

### Detection Pipeline

```
Input Image I ∈ ℝ^(384×384×3)
    ↓
Backbone Features  X ← GELAN + R-ELAN(I)
    ↓
{P₃', P₄', P₅'}  ← FPN-Neck with A²(X)
    ↓
Ŷ⁽¹⁾ ← DDE-Head(P₃', P₄', P₅')         # Stage 1: non-overlapping cases
    ↓
B̂⁽¹⁾ ← FilterDetections(Ŷ⁽¹⁾)           # Candidate FSU proposals
    ↓
For each bᵢ ∈ B̂⁽¹⁾:
    X'ᵢ ← RoIAlign({P₃', P₄', P₅'}, bᵢ)  # 7×7 feature pooling
    Ŷᵢ⁽²⁾ ← MLDR-Head(X'ᵢ)               # Stage 2: all 6 classes (sigmoid)
    ↓
Ŷ ← SoftNMS(Ŷ⁽²⁾)                       # Class-aware Soft-NMS post-processing
```

---

## Results

### Internal Dataset: Class-wise mAP₅₀₋₉₅ (n=105)

| Model | DDD | IVDₙ | SS | SP | LDB | TDB | **mAP₅₀₋₉₅** |
|:------|:---:|:----:|:--:|:--:|:---:|:---:|:-------------:|
| YOLOv8m | 66.07 | 88.61 | 67.99 | 67.26 | 85.06 | 72.62 | 74.60 |
| YOLOv9m | 67.55 | 90.46 | 67.30 | 82.99 | 86.24 | 80.22 | 79.13 |
| YOLOv10m | 66.87 | 89.69 | 68.82 | 68.07 | 86.10 | 73.51 | 75.51 |
| YOLOv11m | 68.07 | 88.41 | 67.29 | 91.71 | 86.78 | 72.55 | 79.13 |
| YOLOv12m | 74.26 | 92.52 | 67.76 | 75.80 | 88.75 | 79.63 | 79.79 |
| YOLOv26m | 72.11 | 93.57 | 68.01 | 76.66 | 89.76 | 80.54 | 80.12 |
| YOLOv8m-Seg | 50.78 | 85.96 | 46.29 | 37.29 | 80.71 | 52.64 | 58.95 |
| YOLOv11m-Seg | 46.21 | 88.51 | 46.60 | 13.73 | 79.35 | 44.42 | 53.14 |
| UNet++ | 63.39 | 87.49 | 53.09 | 34.82 | 78.34 | 67.20 | 64.05 |
| SwinUNet | 34.31 | 89.02 | 54.05 | 13.92 | 80.82 | 45.11 | 52.85 |
| TransUNet | 32.42 | 88.42 | 50.47 | 15.84 | 84.38 | 57.82 | 54.89 |
| RT-DETR-L | 59.91 | 89.10 | 61.20 | 40.26 | 80.42 | 72.20 | 67.18 |
| RT-DETR-X | 49.30 | 87.59 | 70.66 | 26.98 | 81.61 | 59.75 | 62.65 |
| Detectron2 | 51.64 | 92.48 | 62.86 | 31.68 | 90.30 | 75.47 | 67.41 |
| **HiTAD** | **74.05** | **95.27** | **74.61** | **91.49** | **91.33** | **82.62** | **84.90** |

### External Dataset: RSNA Cohort (n=300 Scans, 2,562 Labels)

| Model | Accuracy | Macro F1 | Weighted F1 | Cohen's κ | MCC |
|:------|:--------:|:--------:|:-----------:|:---------:|:---:|
| YOLOv8m | 0.7789 | 0.7684 | 0.7915 | 0.7017 | 0.7172 |
| YOLOv9m | 0.8208 | 0.6882 | 0.8283 | 0.7260 | 0.7426 |
| YOLOv10m | 0.7783 | 0.7548 | 0.7916 | 0.7005 | 0.7159 |
| YOLO11m | 0.7840 | 0.7670 | 0.7981 | 0.7081 | 0.7236 |
| YOLO12m | 0.7727 | 0.7684 | 0.7853 | 0.6938 | 0.7098 |
| YOLOv26m | 0.7784 | 0.7445 | 0.7899 | 0.7002 | 0.7157 |
| YOLOv8m-Seg | 0.7671 | 0.7615 | 0.7821 | 0.6878 | 0.7042 |
| YOLO11m-Seg | 0.7614 | 0.7503 | 0.7754 | 0.6802 | 0.6958 |
| UNet++ | 0.7281 | 0.6231 | 0.7431 | 0.6369 | 0.6516 |
| SwinUNet | 0.6759 | 0.5779 | 0.6910 | 0.5875 | 0.6011 |
| TransUNet | 0.6854 | 0.5862 | 0.7007 | 0.5979 | 0.6119 |
| RT-DETR-L | 0.7678 | 0.7554 | 0.7826 | 0.6886 | 0.7052 |
| RT-DETR-X | 0.7367 | 0.5785 | 0.7217 | 0.6433 | 0.6683 |
| Detectron2 | 0.7682 | 0.7559 | 0.7831 | 0.6891 | 0.7057 |
| **HiTAD** | **0.8493** | **0.7834** | **0.8613** | **0.7725** | **0.7896** |

### Training & Computational Complexity

All models trained for 200 epochs at $384\times384$ resolution (SwinUNet and TransUNet at $224\times224$; Detectron2 at batch size 4; others at batch size 32) on an NVIDIA RTX 4070 (8 GB VRAM). End-to-end latency covers I/O, preprocessing, inference, and Soft-NMS.

| Model | Params (M) | GFLOPs | Time/Epoch (s) | Total Time (h) | Peak VRAM (GB) | Latency (ms) |
|:------|:----------:|:------:|:--------------:|:--------------:|:--------------:|:------------:|
| YOLOv8m | 48.44 | 28.33 | 12.14 | 0.67 | 4.94 | 482 |
| YOLOv9m | 39.99 | 27.73 | 13.86 | 0.77 | 5.84 | 432 |
| YOLOv10m | 32.77 | 22.84 | 13.28 | 0.74 | 6.24 | 410 |
| YOLO11m | 35.63 | 24.36 | 12.84 | 0.71 | 5.91 | 393 |
| YOLO12m | 37.58 | 24.17 | 16.96 | 0.94 | 6.95 | 398 |
| YOLOv26m | 37.44 | 26.69 | 15.82 | 0.88 | -- | -- |
| YOLOv8m-Seg | 50.69 | 39.59 | 15.61 | 0.87 | -- | -- |
| YOLO11m-Seg | 39.02 | 44.28 | 18.52 | 1.03 | -- | -- |
| UNet++ (ResNet-50) | 48.99 | 29.04 | 14.31 | 0.80 | -- | -- |
| SwinUNet (Swin-Tiny) | 31.63 | 5.07 | 17.02 | 0.95 | -- | -- |
| TransUNet (ViT) | 28.13 | 5.54 | 15.38 | 0.86 | -- | -- |
| RT-DETR-L | 55.19 | 34.49 | 74.14 | 4.12 | -- | -- |
| RT-DETR-X | 117.27 | 78.81 | 89.23 | 4.96 | -- | -- |
| Detectron2 (R50-FPN) | 71.74 | 42.23 | 22.47 | 1.25 | 2.20 | -- |
| **HiTAD** | **32.19** | **33.20** | **19.38** | **1.08** | **7.01** | **486** |

> HiTAD uses **32.19M parameters** (33.5% fewer than YOLOv8m), 7.01 GB peak VRAM (6.92 GB mean), and 486 ms end-to-end latency, finishing 200 epochs in 1.08 h compared with 4.12 h (RT-DETR-L) and 4.96 h (RT-DETR-X).

### Clinical Validation

Comparison against three independent clinicians ($N=2,994$ instances across 350 scans: 50 internal test + 300 external RSNA):

| Condition | HiTAD Sen / Spe / κ | Clinician 1 (>15 yr) Sen / Spe / κ | Clinician 2 (<10 yr) Sen / Spe / κ | Clinician 3 (>12 yr) Sen / Spe / κ |
|:----------|:-------------------:|:----------------------------------:|:----------------------------------:|:----------------------------------:|
| DDD | 0.778 / 0.945 / 0.679 | 0.893 / 0.970 / 0.828 | 0.765 / 0.960 / 0.713 | 0.789 / 0.973 / 0.770 |
| IVDₙ | 0.907 / 0.980 / 0.899 | 0.930 / 0.991 / 0.932 | 0.914 / 0.957 / 0.872 | 0.911 / 0.947 / 0.855 |
| SS | 0.953 / 0.990 / 0.949 | 0.975 / 1.000 / 0.983 | 0.956 / 1.000 / 0.970 | 0.974 / 1.000 / 0.982 |
| SP | 0.847 / 1.000 / 0.915 | 1.000 / 1.000 / 1.000 | 0.953 / 1.000 / 0.975 | 0.977 / 1.000 / 0.988 |
| LDB | 0.838 / 0.950 / 0.784 | 0.897 / 0.960 / 0.846 | 0.864 / 0.955 / 0.812 | 0.882 / 0.969 / 0.854 |
| TDB | 0.796 / 0.989 / 0.743 | 0.913 / 0.993 / 0.866 | 0.777 / 0.988 / 0.724 | 0.854 / 0.986 / 0.749 |
| **Overall** | 0.881 / 0.976 / 0.843 | **0.930 / 0.986 / 0.908** | 0.890 / 0.978 / 0.855 | 0.904 / 0.981 / 0.873 |
| **Time/scan** | **0.48s** | 87.67s | 92.43s | 88.44s |

> In paired case-level tests ($\alpha = 0.0083$), HiTAD overall accuracy (`0.881`) did not differ significantly from Clinician 2 (`0.890`, `p = 0.265`), while Clinician 1 (`0.930`, `p < 0.001`) and Clinician 3 (`0.904`, `p = 0.004`) scored higher. HiTAD runs in `0.48 s` per scan versus `87.67–92.43 s` for clinicians.

### Qualitative Results

<div align="center">
<table>
<tr>
<th>Ground Truth</th>
<th>HiTAD</th>
<th>Baseline (YOLOv26)</th>
</tr>
<tr>
<td><img src="assets/results/best1_gt.png" width="220"/></td>
<td><img src="assets/results/best1_hitad.png" width="220"/></td>
<td><img src="assets/results/best1_baseline.png" width="220"/></td>
</tr>
<tr>
<td><img src="assets/results/best2_gt.png" width="220"/></td>
<td><img src="assets/results/best2_hitad.png" width="220"/></td>
<td><img src="assets/results/best2_baseline.png" width="220"/></td>
</tr>
<tr>
<td><img src="assets/results/best3_gt.png" width="220"/></td>
<td><img src="assets/results/best3_hitad.png" width="220"/></td>
<td><img src="assets/results/best3_baseline.png" width="220"/></td>
</tr>
</table>
<sub><b>Qualitative Comparison.</b> HiTAD correctly identifies overlapping pathologies (SP+LDB, SS+LDB) that the second-best baseline (YOLOv26) misses or over-predicts.</sub>
</div>

### Explainability: LayerCAM Visualizations

<div align="center">
<table>
<tr>
<td align="center"><img src="assets/heatmaps/hitad_ldb.png" width="145"/><br/><sub>HiTAD: LDB</sub></td>
<td align="center"><img src="assets/heatmaps/hitad_ss.png" width="145"/><br/><sub>HiTAD: SS</sub></td>
<td align="center"><img src="assets/heatmaps/hitad_sp.png" width="145"/><br/><sub>HiTAD: SP</sub></td>
<td align="center"><img src="assets/heatmaps/hitad_ddd.png" width="145"/><br/><sub>HiTAD: DDD</sub></td>
<td align="center"><img src="assets/heatmaps/hitad_all.png" width="145"/><br/><sub>HiTAD: ALL</sub></td>
</tr>
<tr>
<td align="center"><img src="assets/heatmaps/rtdetr_ldb.png" width="145"/><br/><sub>RT-DETR: LDB</sub></td>
<td colspan="3" align="center"><img src="assets/heatmaps/rtdetr_all.png" width="145"/><br/><sub>RT-DETR: ALL</sub></td>
<td align="center"><img src="assets/heatmaps/unetpp_all.png" width="145"/><br/><sub>UNet++: ALL</sub></td>
</tr>
</table>
<sub><b>LayerCAM Visualizations.</b> HiTAD activations focus on posterior annulus regions (LDB), vertebral margins (SP), and focal canal narrowing (SS) via Stage-2 7×7 RoIAlign, whereas RT-DETR and UNet++ exhibit diffuse activations.</sub>
</div>

### Ablation Study (Internal Test Split, n=105)

| Variant | GELAN | R-ELAN | A² | MLDR | Soft-NMS | mAP₅₀₋₉₅ | Macro F1 | VRAM (GB) | TT (h) |
|:--------|:-----:|:------:|:--:|:----:|:--------:|:---------:|:--------:|:---------:|:------:|
| **HiTAD (Proposed)** | ✓ | ✓ | ✓ | ✓ | ✓ | **84.90** | **0.833** | 6.92 | 1.08 |
| w/o A² | ✓ | ✓ | ✗ | ✓ | ✓ | 82.13 | 0.801 | 6.70 | 1.05 |
| w/o R-ELAN | ✓ | ✗ | ✓ | ✓ | ✓ | 81.47 | 0.795 | 6.59 | 0.98 |
| w/o MLDR | ✓ | ✓ | ✓ | ✗ | ✓ | 81.09 | 0.783 | 6.60 | 1.00 |
| w/o Soft-NMS | ✓ | ✓ | ✓ | ✓ | ✗ | 82.65 | 0.809 | 6.92 | 1.10 |
| w/o A² & MLDR | ✓ | ✓ | ✗ | ✗ | ✓ | 79.82 | 0.760 | **6.55** | 0.97 |
| YOLOv12 (Baseline) | ✗ | ✓ | ✓ | ✗ | ✗ | 79.79 | 0.795 | 6.86 | **0.94** |

> Omitting MLDR produces the largest single-module drop (-3.81 mAP points to 81.09%), removing A² lowers mAP by 2.77 points, disabling Soft-NMS reduces mAP to 82.65%, and removing both A² and MLDR drops mAP to 79.82%.

---

## Post-Detection: Meyerding Grading of Spondylolisthesis

As a post-detection step, HiTAD performs automated **Meyerding severity grading** directly from detected SP bounding boxes. The pipeline:

1. **Crop** the detected SP region $R_i$ and resample to $128 \times 128$ pixels
2. **Extract** HOG descriptors (9 orientation bins, $8 \times 8$ cells, $2 \times 2$ blocks)
3. **Classify** using a Random Forest trained on HOG features

**Results:** 86.11% accuracy on the test split ($n_{\text{test}}=36$), correctly grading 31/36 cases across 122 SP instances.

| Grade | Count | Percentage |
|:-----:|:-----:|:----------:|
| Grade I | 93 | 76.2% |
| Grade II | 28 | 22.9% |
| Grade III | 1 | 0.8% |

<div align="center">
<img src="assets/disorders/meyerding.png" width="250"/>
<br/>
<sub><b>Meyerding Grading.</b> Four quarters of the L5 inferior end-plate with Roman numerals. Displacement is measured in millimeters (mm).</sub>
</div>

---

## Repository Structure

```
hitad/                         Core library
├── models/
│   ├── hitad.py               V1: Single-stage with AreaAttention + DFL head
│   ├── hitad_v2.py            V2: Two-stage (DDE + MLDR) with RoI refinement
│   └── hitad_v33.py           V3.3: DenseC2f + adaptive LayerNorm + AreaAttention
├── data/
│   └── dataset.py             SpinalMRIDataset with Meyerding grading support
├── losses/
│   ├── detection_loss.py      TaskAlignedAssigner, BboxLoss (CIoU + DFL)
│   └── two_stage_loss.py      FocalLoss, QualityFocalLoss, Stage-1/Stage-2 losses
└── utils/
    ├── decode.py              Multi-scale prediction decoding + NMS
    ├── metrics.py             mAP (101-point interpolation), Precision, Recall
    ├── pfirrmann.py           Metadata utilities
    └── visualization.py       Detection drawing and plotting

tools/                         CLI scripts
├── train.py                   Unified training (V1 / V2 / V33)
├── evaluate.py                Evaluation with mAP, per-class metrics
├── inference.py               Single-image / batch inference
├── run_benchmark.py           YOLO v8–v12/v26 + RT-DETR benchmark
└── convert_yolo_to_coco.py    YOLO → COCO format conversion

baselines/                     Comparison methods
├── segmentation_models.py     UNet++, SwinUNet, TransUNet via SMP
├── train_baseline.py          Segmentation baseline training
├── train_rtdetr.py            RT-DETR fine-tuning (Ultralytics)
└── detectron2/
    ├── train.py               Cascade R-CNN (R50-FPN) training
    └── evaluate.py            Full detection + classification evaluation

external_validation/           Cross-domain evaluation
├── evaluate.py                External dataset metrics
├── gradcam.py                 GradCAM / GradCAM++ / LayerCAM
└── robustness.py              MRI degradation simulator (6 corruption types)

analysis/                      Paper-supporting analysis
├── model_specs.py             Computational table (Params, GFLOPs, GPU VRAM)
├── threshold_analysis.py      Variable IoU thresholds per pathology pair
├── extract_metrics.py         Best metric extraction from training runs
└── plots/
    ├── confusion_matrix.py    7×7 confusion matrix visualization
    └── metrics_comparison.py  Grouped bar charts

configs/                       YAML dataset configurations
├── data_disorders.yaml        6-class disorder detection
└── data_pfirrmann.yaml        13-class (anatomy + disorders)

assets/                        Figures used in this README
docs/
├── GraphicalAbstract.png      Graphical abstract
└── Supplementary.pdf          Electronic supplementary material (Algorithms S1-S2, Table S1)
tests/                         Unit tests
```

---

## Installation

### Prerequisites

- Python ≥ 3.10
- CUDA-compatible GPU (tested on NVIDIA RTX 4070, 8 GB VRAM)
- [Conda](https://docs.conda.io/en/latest/miniconda.html) (recommended)

### Setup

```bash
# Clone repository
git clone https://github.com/farhatmasood/HiTAD.git
cd HiTAD

# Create environment
conda env create -f environment.yml
conda activate HiTAD

# Install HiTAD as editable package
pip install -e .

# (Optional) Install all extras including Ultralytics, SMP, etc.
pip install -e ".[all]"
```

### Optional Dependencies

```bash
# Detectron2 (CUDA 11.8, PyTorch 2.0)
pip install detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu118/torch2.0/index.html
```

---

## Dataset Preparation

### Internal Dataset

Download the [publicly available multi-disorder dataset](https://data.mendeley.com/datasets/9j9hmy8kbn/1) (`1,038` MR images from `515` unique patients, `8,991` annotations). Of the `1,038` images, `1,030` are paired T1- and T2-weighted mid-sagittal slices (`515` T1 + `515` T2, one each per patient), and `8` are adjacent parasagittal T1 slices from $\pm 1$ slice positions in four patients. Partitioning (`70% / 20% / 10%`) is enforced at the patient level:

```
data/
├── images/
│   ├── train/    (726 images)
│   ├── val/      (207 images)
│   └── test/     (105 images)
└── labels/
    ├── train/    (726 label files)
    ├── val/      (207 label files)
    └── test/     (105 label files)
```

Each label file follows YOLO format (one annotation per line):
```
class_id  cx  cy  w  h
```
where coordinates are normalized to `[0, 1]`.

### External Dataset (RSNA 2024 Derivative)

For cross-validation, 300 mid-sagittal T2-weighted images were extracted from the [RSNA 2024 Lumbar Spine Degenerative Classification](https://www.kaggle.com/competitions/rsna-2024-lumbar-spine-degenerative-classification/data) dataset. Distribution in external dataset:

| Disorder | Instances | Percentage |
|:---------|:---------:|:----------:|
| IVDₙ | 843 | 32.90% |
| SS | 645 | 25.15% |
| LDB | 556 | 21.69% |
| DDD | 357 | 13.93% |
| TDB | 89 | 3.49% |
| SP | 72 | 2.84% |

### COCO Format Conversion (for Detectron2)

```bash
python tools/convert_yolo_to_coco.py \
    --dataset-dir data/ --output-dir data_coco/
```

---

## Usage

### Training HiTAD

```bash
# V3.3 (recommended, highest performance)
python tools/train.py --model v33 \
    --data configs/data_disorders.yaml \
    --epochs 200 --batch 32 --img-size 384 \
    --lr 1e-4 --optimizer adamw

# V2 (two-stage architecture)
python tools/train.py --model v2 \
    --data configs/data_disorders.yaml

# V1 (single-stage baseline)
python tools/train.py --model v1 \
    --data configs/data_disorders.yaml
```

### Evaluation

```bash
python tools/evaluate.py --model v33 \
    --weights checkpoints/best.pt \
    --data configs/data_disorders.yaml \
    --split test --visualize
```

### Inference

```bash
# Single image
python tools/inference.py --model v33 \
    --weights checkpoints/best.pt \
    --input path/to/mri.png --output results/

# Batch inference on directory
python tools/inference.py --model v33 \
    --weights checkpoints/best.pt \
    --input path/to/images/ --output results/
```

### Benchmark All Baselines

```bash
# Train all YOLO v8–v12/v26 + RT-DETR with identical hyperparameters
python tools/run_benchmark.py \
    --data configs/data_disorders.yaml \
    --epochs 200 --batch 32 --imgsz 384

# Segmentation baselines (UNet++, SwinUNet, TransUNet)
python baselines/train_baseline.py \
    --model unetpp --data configs/data_disorders.yaml

# Detectron2 Cascade R-CNN
python baselines/detectron2/train.py \
    --train-json data_coco/train.json \
    --val-json data_coco/val.json \
    --image-dir data/images/
```

### External Validation

```bash
python external_validation/evaluate.py \
    --model-type HiTAD_v33 \
    --weights checkpoints/best.pt \
    --images /path/to/rsna_images/ \
    --labels /path/to/rsna_labels/
```

### Explainability (GradCAM / LayerCAM)

```python
from hitad.models import HiTADV33
from external_validation.gradcam import GradCAM, visualize_gradcam
import torch

model = HiTADV33(num_classes=6)
model.load_state_dict(torch.load("checkpoints/best.pt"))
model.eval()

gradcam = GradCAM(model)
heatmap, meta = gradcam.generate(input_tensor, class_idx=1)  # LDB
overlay = visualize_gradcam(image_bgr, heatmap)
gradcam.remove_hooks()
```

### MRI Degradation Testing

```python
from external_validation.robustness import RobustnessEvaluator

evaluator = RobustnessEvaluator(model.predict)
results = evaluator.evaluate_robustness_suite(image_bgr)
# Tests: Gaussian noise, Rician noise, Motion blur, B1 bias field,
#        Gibbs ringing, Contrast variation (6 degradation types)
```

### Meyerding Grading (Post-Detection)

Detected SP bounding boxes (`class_id=5`) are cropped, resampled to $128 \times 128$, encoded with HOG descriptors ($9$ orientation bins, $8\times8$ cells, $2\times2$ blocks), and graded (Grade I--III) with a Random Forest classifier (Algorithm S2 in [Supplementary.pdf](docs/Supplementary.pdf)).

---

## Demo Application

The interactive application for HiTAD and the comparison models is maintained as a separate repository, **SDD: Spine Disorder Detective**: https://github.com/farhatmasood/SDD-Spine-Disorder-Detective

It provides single-image inference, GradCAM attention maps, degradation testing under simulated MRI artifacts, batch processing and training-curve plots, and ships with the trained checkpoints and sample mid-sagittal slices.

---

## Experimental Configuration

| Parameter | Value |
|:----------|:------|
| Input Resolution | 384 × 384 |
| Batch Size | 32 |
| Epochs | 200 |
| Optimizer | AdamW |
| Learning Rate | 1 × 10⁻⁴ (cosine annealing) |
| Backbone LR | 5 × 10⁻⁵ (optional fine-tuning) |
| Weight Decay | 1 × 10⁻² |
| Mixed Precision | FP16 |
| Gradient Clipping | 10.0 |
| GPU | NVIDIA RTX 4070 (8 GB) |
| Framework | PyTorch 2.0+ / Python 3.10 |

**Augmentation Strategy:**
- Minor rotation, horizontal flips, intensity variations
- Gaussian blur (emulating noisy MRI acquisition)
- Rician noise (reflecting native MRI noise distribution)
- Uniform motion blur (simulating respiration / patient movement)
- Class-centric augmentation with frequency-inverse weighting:

$$w_c = \frac{1}{f_c + \epsilon}, \quad \hat{w}_c = \frac{w_c}{\sum_{k=1}^{C} w_k}, \quad A_c = \hat{w}_c \cdot A_{\text{total}}$$

---

## Citation

If you use this code or dataset in your research, please cite:

```bibtex
@article{masood2026HiTAD,
  title     = {HiTAD: A Clinically Validated Hierarchical Two-Stage Attention Detection Architecture for Resolving Multi-Label Overlapping Spinal Disorders},
  author    = {Masood, Rao Farhat and Taj, Imtiaz Ahmad},
  journal   = {Under Review},
  year      = {2026}
}

@misc{masood2025dataset,
  title     = {Multi-disorder annotations for lumbar spine mid-sagittal images},
  author    = {Masood, Rao Farhat and Taj, Imtiaz Ahmad and Talha, M. and Khan, M. B.},
  year      = {2025},
  publisher = {Mendeley Data},
  version   = {v1},
  doi       = {10.17632/9j9hmy8kbn.1},
  url       = {https://data.mendeley.com/datasets/9j9hmy8kbn/1}
}

@article{masood2022vertebral,
  title     = {Deep learning based vertebral body segmentation with extraction 
               of spinal measurements and disorder disease classification},
  author    = {Masood, Rao Farhat and Taj, Imtiaz Ahmad and Khan, M. B. 
               and Qureshi, M. A. and Hassan, T.},
  journal   = {Biomedical Signal Processing and Control},
  volume    = {71},
  pages     = {103230},
  year      = {2022},
  doi       = {10.1016/j.bspc.2021.103230}
}
```

---

## License

This project is licensed under the [MIT License](LICENSE).

---

## Acknowledgements

We are sincerely thankful to the panel of volunteer clinical experts from radiology and spinal surgery for rendering their help throughout the course of this research.

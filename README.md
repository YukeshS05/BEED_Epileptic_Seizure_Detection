<div align="center">

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=32&pause=1000&color=00D4FF&center=true&vCenter=true&width=900&lines=EEG-Based+Epileptic+Seizure+Detection;Hybrid+Deep+Learning+%7C+CNN+%2B+BiLSTM+%2B+Attention;90.58%25+Accuracy+%7C+98.45%25+AUC-ROC" alt="Typing SVG" />

<br/>

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-Deep%20Learning-D00000?style=for-the-badge&logo=keras&logoColor=white)
![Google Colab](https://img.shields.io/badge/Google%20Colab-Notebook-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-22C55E?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Research%20Complete-8B5CF6?style=for-the-badge)

<br/>

> **🏆 Best Model:** CNN + BiLSTM + Attention &nbsp;|&nbsp; **Accuracy: 90.58%** &nbsp;|&nbsp; **AUC-ROC: 98.45%** &nbsp;|&nbsp; **F1-Score: 90.59%**

<br/>

*An end-to-end deep learning framework for automated detection of epileptic seizures from EEG brain signals — comparing 6 state-of-the-art hybrid architectures on the BEED clinical dataset.*

---

</div>

## 📋 Table of Contents

- [🧠 Overview](#-overview)
- [📊 Results at a Glance](#-results-at-a-glance)
- [🗂️ Project Structure](#️-project-structure)
- [📦 Dataset](#-dataset)
- [⚙️ Methodology](#️-methodology)
- [🤖 Models Implemented](#-models-implemented)
- [📈 Performance Comparison](#-performance-comparison)
- [🚀 Getting Started](#-getting-started)
- [📁 Output Files](#-output-files)
- [👥 Authors](#-authors)
- [📄 Research Paper](#-research-paper)

---

## 🧠 Overview

Epilepsy affects **50 million people worldwide**. Manual EEG analysis by neurologists is time-consuming and error-prone. This project presents a **hybrid deep learning framework** that automatically detects epileptic seizures from multi-channel EEG signals — achieving **clinical-grade performance** suitable for real-time monitoring systems.

The study implements and rigorously compares **6 hybrid AI architectures** on the **Bangalore EEG Epilepsy Dataset (BEED)** — a balanced, clinically recorded, 4-class EEG dataset with 8,000 samples across Healthy, Generalized Seizure, Focal Seizure, and Seizure Event classes.

### ✨ Key Highlights

| Feature | Detail |
|---|---|
| 🎯 Task | 4-class EEG epileptic seizure classification |
| 📊 Dataset | BEED — 8,000 samples, 16 channels, 256 Hz |
| 🏆 Best Model | CNN + BiLSTM + Attention |
| 📈 Best Accuracy | **90.58%** |
| 📉 Best AUC-ROC | **98.45%** |
| 🔬 Models Compared | 6 hybrid deep learning architectures |
| 🛠️ Framework | TensorFlow / Keras / Scikit-learn |
| 📝 Output | Research paper + figures (300 DPI) |

---

## 📊 Results at a Glance

<div align="center">

| Rank | Model | Accuracy | F1-Score | AUC-ROC |
|:---:|---|:---:|:---:|:---:|
| 🥇 | **CNN + BiLSTM + Attention** | **90.58%** | **90.59%** | **98.45%** |
| 🥈 | AMDA + Gradient Boosting | 86.25% | 86.21% | 96.84% |
| 🥉 | EMD + Random Forest | 73.38% | 72.68% | 91.55% |
| 4th | CNN + Swin Transformer + CWT | 60.42% | 53.32% | 85.00% |
| 5th | CNN + ResNet + DWT | 49.33% | 42.87% | 83.43% |
| 6th | CNN + BiLSTM + GRU | 37.50% | 27.81% | 81.66% |

</div>

### Best Model — Per Class Performance

| Class | Precision | Recall | F1-Score | Support |
|---|:---:|:---:|:---:|:---:|
| ✅ Healthy | 1.00 | 1.00 | 1.00 | 300 |
| 🔴 Generalized Seizure | 0.91 | 0.91 | 0.91 | 300 |
| 🔵 Focal Seizure | 0.88 | 0.86 | 0.87 | 300 |
| 🟡 Seizure Event | 0.84 | 0.85 | 0.84 | 300 |
| **Weighted Avg** | **0.91** | **0.91** | **0.91** | **1200** |

---

## 🗂️ Project Structure

```
BEED_Epileptic_Seizure_Detection/
│
├── 📁 Base_Paper/
│   └── Research paper format and references (Review-1)
│
├── 📁 Code/
│   └── BEED.ipynb                  ← Main Google Colab notebook
│
├── 📁 Dataset/
│   └── BEED_Data.csv               ← Bangalore EEG Epilepsy Dataset (8000 × 17)
│
├── 📁 Report/
│   └── EEG_Research_Paper_v2.docx  ← Full research paper (30 references)
│
├── 📁 Research_Papers/
│   └── 30 surveyed reference papers (2023–2025)
│
└── 📄 README.md
```

---

## 📦 Dataset

**BEED — Bangalore EEG Epilepsy Dataset**
> Source: [UCI Machine Learning Repository (ID: 1134)](https://archive.ics.uci.edu/dataset/1134)

| Property | Value |
|---|---|
| Total Samples | 8,000 |
| EEG Channels | 16 (X1–X16, 10-20 system) |
| Sampling Rate | 256 Hz |
| Segment Duration | 20 seconds each |
| Classes | 4 (perfectly balanced) |
| Missing Values | None |
| Format | CSV |

**Class Labels:**
- `0` → **Healthy** — No seizure activity
- `1` → **Generalized Seizure** — Widespread abnormal brain activity
- `2` → **Focal Seizure** — Localized abnormal discharge
- `3` → **Seizure Event** — Seizure with behavioral artifacts (eye blink, nail biting)

---

## ⚙️ Methodology

```
Raw EEG Data (BEED)
        │
        ▼
┌─────────────────────────────────┐
│     PREPROCESSING PIPELINE      │
│  • Bandpass Filter (0.5–50 Hz)  │
│  • StandardScaler Normalization  │
│  • Noise & Artifact Removal     │
└────────────┬────────────────────┘
             │
             ▼
┌─────────────────────────────────────────────────────────┐
│              FEATURE EXTRACTION                          │
│  DWT (Discrete Wavelet Transform) → 30 features/sample  │
│  SWT (Stationary Wavelet Transform) → 40 features       │
│  CWT (Continuous Wavelet Transform) → 6 features        │
│  AMDA (Multi-Domain: Time + FFT + Wavelet) → 29 feats   │
└───────────────────┬─────────────────────────────────────┘
                    │
                    ▼
         Train (70%) / Val (15%) / Test (15%)
         [Stratified Split — 8000 samples]
                    │
                    ▼
┌──────────────────────────────────────────┐
│         6 HYBRID MODELS TRAINED          │
│  Model 1: CNN + BiLSTM + Attention 🏆   │
│  Model 2: CNN + BiLSTM + GRU             │
│  Model 3: CNN + ResNet + DWT             │
│  Model 4: CNN + Swin Transformer + CWT   │
│  Model 5: EMD + Random Forest            │
│  Model 6: AMDA + Gradient Boosting       │
└──────────────────┬───────────────────────┘
                   │
                   ▼
    Evaluation: Accuracy | F1 | AUC-ROC | Confusion Matrix
```

---

## 🤖 Models Implemented

### 🏆 Model 1: CNN + BiLSTM + Attention *(Best)*
```
Input (16 channels)
  → Conv1D(64) + BatchNorm + Conv1D(128) + BatchNorm + Dropout(0.3)
  → Bidirectional LSTM(64, return_sequences=True)
  → Attention Mechanism (softmax weighted context)
  → Dense(64) + Dropout(0.3)
  → Softmax(4 classes)
```
The **Attention layer** is the key differentiator — it learns to focus on the most diagnostically relevant EEG timesteps, mirroring how neurologists visually inspect waveforms.

### Model 2: CNN + BiLSTM + GRU
CNN spatial features → BiLSTM sequence modeling → GRU gating for memory-efficient temporal compression.

### Model 3: CNN + ResNet + DWT
DWT statistical features → Initial Conv1D → 3× Residual Blocks (skip connections) → GlobalAvgPool → Classification.

### Model 4: CNN + Swin Transformer + CWT
CWT features → CNN local extraction → 2× Swin Transformer blocks (window multi-head self-attention) → Classification.

### Model 5: EMD + Random Forest
Empirical Mode Decomposition → 5 IMFs → 25 statistical features → Random Forest (200 trees).

### Model 6: AMDA + Gradient Boosting
29 features from Time-domain + FFT bands + DWT → Gradient Boosting (200 estimators, depth 5).

---

## 📈 Performance Comparison

```
Accuracy (%)
CNN+BiLSTM+Attn  ████████████████████████████████████  90.58%  🏆
AMDA+GradBoost   █████████████████████████████████      86.25%
EMD+RandForest   ████████████████████████████           73.38%
CNN+Swin+CWT     ████████████████████████               60.42%
CNN+ResNet+DWT   ███████████████████                    49.33%
CNN+BiLSTM+GRU   ██████████████                         37.50%
```

---

## 🚀 Getting Started

### Option 1: Google Colab *(Recommended)*

1. Open [Google Colab](https://colab.research.google.com)
2. Upload `Code/BEED.ipynb`
3. Upload `Dataset/BEED_Data.csv` when prompted
4. Run all cells (`Runtime → Run all`)

### Option 2: Local Setup

**Clone the repository:**
```bash
git clone https://github.com/YukeshS05/BEED_Epileptic_Seizure_Detection.git
cd BEED_Epileptic_Seizure_Detection
```

**Install dependencies:**
```bash
pip install tensorflow keras scikit-learn pandas numpy matplotlib seaborn PyWavelets scipy EMD-signal
```

**Run:**
```bash
jupyter notebook Code/BEED.ipynb
```

### Dependencies

```python
tensorflow >= 2.12
keras >= 2.12
scikit-learn >= 1.3
pandas >= 2.0
numpy >= 1.24
matplotlib >= 3.7
seaborn >= 0.12
PyWavelets >= 1.4
scipy >= 1.11
EMD-signal >= 1.6
```

---

## 📁 Output Files

After running the notebook, the following files are generated:

| File | Description |
|---|---|
| `features_DWT.csv` | DWT statistical feature matrix |
| `features_SWT.csv` | SWT statistical feature matrix |
| `features_CWT.csv` | CWT statistical feature matrix |
| `features_preprocessed.csv` | Normalized signal data |
| `class_distribution.png` | Dataset class balance chart |
| `raw_eeg_signals.png` | EEG waveform comparison per class |
| `psd_analysis.png` | Power spectral density per class |
| `channel_correlation.png` | 16-channel correlation heatmap |
| `cwt_scalograms.png` | CWT time-frequency scalograms |
| `fig1_confusion_matrix.png` | Confusion matrix (raw + normalized) |
| `fig2_roc_curves.png` | ROC curves (per-class + macro avg) |
| `fig3_training_history.png` | Training accuracy and loss curves |
| `fig4_per_class_metrics.png` | Precision / Recall / F1 per class |
| `fig5_all_model_comparison.png` | All 6 models comparison bar chart |
| `model_comparison_results.csv` | Final results table |

---

## 👥 Authors

<div align="center">

| Name | Role | Registration | Email |
|---|---|---|---|
| **Prof. Valarmathi B** | Guide & Supervisor | — | valarmathi.b@vit.ac.in |
| **Monishkumar G** | Developer | 23MIS0230 | monishkumar.g2023@vitstudent.ac.in |
| **Mukeshkumar B** | Developer | 23MIS0637 | mukeshkumar.b2023@vitstudent.ac.in |
| **Yukesh S** | Developer | 23MIS0352 | yukesh.s2023@vitstudent.ac.in |

**Department of Software and Systems Engineering**  
School of Computer Science Engineering and Information Systems  
Vellore Institute of Technology, Vellore, Tamil Nadu, India

</div>

---

## 📄 Research Paper

This project is documented as a complete research paper targeting journal/patent submission.

- **Title:** EEG-Based Epileptic Seizure Detection Using Hybrid Deep Learning Techniques
- **Course:** Artificial Intelligence (ISWE302L)
- **Semester:** Winter 2026, VIT Vellore
- **Literature Survey:** 30 papers (2023–2025)
- **Patent Potential:** CNN + BiLSTM + Attention — automated neurological disorder monitoring system

---

## 🔮 Future Work

- [ ] Extend to full 16,000-sample BEED dataset
- [ ] Integrate SHAP / Grad-CAM for model explainability
- [ ] Real-time edge deployment (quantization + pruning)
- [ ] Transfer learning from large EEG pretraining corpora
- [ ] Patient-specific fine-tuning for inter-subject variability
- [ ] Multimodal fusion with ECG and fMRI signals
- [ ] Patent filing for CNN + BiLSTM + Attention framework

---

## 📜 License

This project is licensed under the **MIT License**.

---

<div align="center">

**If this project helped you, please consider giving it a ⭐ star!**

[![GitHub stars](https://img.shields.io/github/stars/YukeshS05/BEED_Epileptic_Seizure_Detection?style=social)](https://github.com/YukeshS05/BEED_Epileptic_Seizure_Detection)

*Built with ❤️ at Vellore Institute of Technology*

</div>

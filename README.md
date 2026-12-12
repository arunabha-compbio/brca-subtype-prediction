# 🧬 Machine Learning-Based Prediction of Breast Cancer Molecular Subtypes (TCGA-BRCA)

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/Boosting-XGBoost-red.svg)](https://xgboost.readthedocs.io/)
[![Dataset: TCGA-BRCA](https://img.shields.io/badge/Data-TCGA--BRCA%20(UCSC%20Xena)-green.svg)](https://tcga.xenahubs.net/)

An end-to-end bioinformatics and machine learning pipeline built on the real **TCGA-BRCA** RNA-seq cohort (`HiSeqV2`, 20,530 genes across 821 Primary Tumor patients). The pipeline predicts intrinsic breast cancer molecular subtypes (**LumA, LumB, Her2, Basal**), enforces zero data leakage across cross-validation folds, compares canonical PAM50 biomarkers against unbiased 20,530-gene discovery, validates biological gene rediscovery, and translates predictions into clinical treatment recommendations.

---

## 📌 Key Highlights
* **Real Patient Cohort:** Curated from UCSC Xena `TCGA.BRCA.sampleMap` (`HiSeqV2.gz` + `BRCA_clinicalMatrix`), filtered to **821 Primary Tumor patients** with verified `PAM50Call_RNAseq` labels and **0 missing values**.
* **Zero Data Leakage:** Stratified 80/20 split (`656` train / `165` quarantined test) with `VarianceThreshold`, `SelectKBest(f_classif, k=50)`, and `StandardScaler` nested strictly inside `sklearn.pipeline.Pipeline`.
* **Dual-Track Benchmark:**
  * **Track A (Canonical PAM50 Panel):** Uses the 50 published PAM50 genes (`50/50` matched via `ORC6L`).
  * **Track B (Unbiased Discovery):** Starts cold from all **20,530 genes** and discovers top 50 features purely from training folds.
* **Biological Validation:** Track B independently rediscovered **5 PAM50 genes** (`CCNE1`, `ESR1`, `FOXA1`, `FOXC1`, `MLPH`) plus key breast cancer drivers (`GATA3`, `XBP1`, `TFF3`, `GREB1`, `AGR2`, `AR`, `ERBB4`, `HORMAD1`).
* **Clinical Decision Support:** Computes a proliferation index (`MKI67`, `BIRC5`, `CCNB1`, `CDC20`, `AURKA`, `UBE2C`) against the training median (`9.3881`) to map patients to guideline-aligned therapy regimens.

---

## 📊 Real TCGA-BRCA Benchmark Results (Test Cohort, $N = 165$)

| Track | Model | Test Accuracy | Test Macro-F1 | Test Weighted-F1 | Macro OvR ROC-AUC |
|---|---|---:|---:|---:|---:|
| **Track A (Canonical PAM50)** | **Support Vector Machine (SVC)** 🏆 | **95.15%** | **0.9473** | **0.9523** | **0.9974** |
| **Track A (Canonical PAM50)** | **Logistic Regression** | 93.94% | 0.9383 | 0.9405 | 0.9973 |
| **Track A (Canonical PAM50)** | **XGBoost** | 92.73% | 0.9072 | 0.9291 | 0.9936 |
| **Track A (Canonical PAM50)** | **Random Forest** | 90.91% | 0.9010 | 0.9105 | 0.9890 |
| **Track B (Unbiased 20,530 -> 50)** | **XGBoost** 🏆 | **84.85%** | **0.8339** | **0.8504** | **0.9716** |
| **Track B (Unbiased 20,530 -> 50)** | **Random Forest** | 83.64% | 0.8232 | 0.8428 | 0.9644 |
| **Track B (Unbiased 20,530 -> 50)** | **Support Vector Machine (SVC)** | 83.03% | 0.8276 | 0.8343 | 0.9657 |
| **Track B (Unbiased 20,530 -> 50)** | **Logistic Regression** | 83.03% | 0.8211 | 0.8331 | 0.9737 |

---

## 📂 Repository Structure

```
├── BRCA_ML_Subtype_Prediction.ipynb     # Executed master Jupyter / Colab notebook
├── BRCA_Capstone_Project_Report.md      # 4th-year research report & viva defense guide
├── README.md                            # Repository overview
├── requirements.txt                     # Python dependencies
├── data/                                # Cached UCSC Xena TCGA-BRCA matrices (auto-downloaded if absent)
│   ├── BRCA_clinicalMatrix.tsv
│   └── HiSeqV2.gz
└── models/
    └── brca_subtype_champion_model.pkl  # Saved Track B XGBoost pipeline bundle
```

---

## 🚀 Quickstart

### Option 1: Google Colab
Upload `BRCA_ML_Subtype_Prediction.ipynb` to [Google Colab](https://colab.research.google.com/) and run all cells. If `data/` is absent, the notebook automatically downloads `BRCA_clinicalMatrix` and `HiSeqV2.gz` from UCSC Xena.

### Option 2: Local Environment
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook BRCA_ML_Subtype_Prediction.ipynb
```

Arunabha Pal \
Bsc. Microbiology, \
St. Xavier's College (Autonomous), Kolkata

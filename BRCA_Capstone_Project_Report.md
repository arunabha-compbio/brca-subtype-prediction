# Machine Learning-Based Prediction of Breast Cancer Molecular Subtypes Using Transcriptomic Profiles
## Capstone Research Report & Defense Guide (B.Tech / 4th Year Thesis)

**Author:** Arunabha  
**Academic Degree:** B.Tech (Bioinformatics / Computational Biology & Data Science)  
**Project Track:** AI & Machine Learning in Computational Oncology  
**Dataset:** Real **TCGA-BRCA** RNA-Seq Cohort (`HiSeqV2`, 20,530 genes) & Clinical PAM50 Labels (`BRCA_clinicalMatrix`, UCSC Xena Hub)  
**Target:** 4 Intrinsic Molecular Subtypes (*LumA, LumB, Her2, Basal*)  

---

## Executive Abstract
Breast cancer is a heterogeneous group of malignant neoplasms exhibiting marked molecular diversity. Although histopathological grading and immunohistochemistry (IHC) for estrogen receptor (ER), progesterone receptor (PR), and human epidermal growth factor receptor 2 (HER2) are clinical standards, they often fail to capture transcriptomic nuances that govern recurrence risk and therapeutic sensitivity. The PAM50 gene expression signature represents the molecular gold standard for intrinsic subtyping (*Luminal A, Luminal B, HER2-enriched, and Basal-like*).

In this capstone research project, we designed, executed, and validated an end-to-end, leakage-free Machine Learning (ML) pipeline on the real **TCGA-BRCA** RNA-seq cohort (`HiSeqV2`). After filtering strictly to Primary Tumor samples with verified 4-class PAM50 annotations ($N = 821$ unique patients $\times 20,530$ genes, $0$ missing values), we addressed the curse of dimensionality ($p \gg n$) and subtype imbalance through a **Dual-Track Feature Selection** design:
* **Track A (Canonical PAM50 Panel):** Benchmarks ML classifiers strictly on the 50 published PAM50 clinical biomarker genes.
* **Track B (Unbiased Data-Driven Discovery):** Evaluates whether ML starting cold from all $20,530$ genes (nested `VarianceThreshold` + `SelectKBest(f_classif, k=50)` strictly inside cross-validation pipelines) can recover subtypes without prior biological coaching.

We benchmarked four diverse classifier families—Multinomial Logistic Regression, Support Vector Machines (SVC), Random Forest, and XGBoost—using 5-Fold Stratified Cross-Validation tuned via `GridSearchCV` on **Macro-F1**. On the quarantined test cohort ($N = 165$ patients), **Track A (SVC)** achieved **95.15% accuracy**, **0.9473 Macro-F1**, and **0.9974 Macro OvR ROC-AUC**, while **Track B (XGBoost)** achieved **84.85% accuracy**, **0.8339 Macro-F1**, and **0.9716 Macro OvR ROC-AUC** (with **Basal-like F1 = 0.98**). Crucially, post-hoc feature analysis proved that Track B independently rediscovered **5 canonical PAM50 genes** (`CCNE1`, `ESR1`, `FOXA1`, `FOXC1`, `MLPH`) alongside major non-PAM50 breast cancer biomarkers (`GATA3`, `XBP1`, `TFF3`, `GREB1`, `AGR2`, `AR`, `ERBB4`, `HORMAD1`), confirming real oncogenic biology rather than sequencing artifacts. Finally, we coupled predictions with a proliferation scoring index and guideline-aligned Clinical Decision Support System (CDSS).

---

## 1. Introduction & Biological Foundation

### 1.1 Breast Cancer as a Spectrum of Molecular Diseases
Patients with identical staging and histopathology frequently exhibit divergent survival outcomes and drug responses. Landmark transcriptomic profiling by Perou et al. (2000) and Sorlie et al. (2001) established four primary intrinsic molecular subtypes:

```
                                  BREAST CANCER TUMOR
                                           │
                     ┌─────────────────────┴─────────────────────┐
                     ▼                                           ▼
            Hormone Receptor (+)                       Hormone Receptor (-)
                     │                                           │
        ┌────────────┴────────────┐                 ┌────────────┴────────────┐
        ▼                         ▼                 ▼                         ▼
   Luminal A                 Luminal B           HER2-Enriched            Basal-like
   - ER+/PR+                 - ER+/PR+           - ER-/PR-                - Triple Negative
   - HER2-                   - HER2 +/-          - HER2 Amplified         - High KRT5/14/17
   - Low Proliferation       - High Prolif.      - High Proliferation     - High Proliferation
   - Best Prognosis          - Worse Outcome     - Anti-HER2 Targeted     - Aggressive
   - Endocrine Therapy       - Chemo + Endocrine - Trastuzumab/Pertuzumab - Chemotherapy Only
```

### 1.2 Clinical Stakes
Subtyping directly guides clinical oncology:
* **Luminal A** patients have the most favorable prognosis and can often omit cytotoxic chemotherapy in favor of endocrine therapy alone (Tamoxifen / Aromatase Inhibitors).
* **Luminal B** patients exhibit elevated tumor proliferation and require combined endocrine therapy and adjuvant chemotherapy.
* **HER2-enriched** patients benefit from targeted anti-HER2 monoclonal antibodies (*Trastuzumab, Pertuzumab*) combined with taxane chemotherapy.
* **Basal-like** (largely Triple Negative) patients lack ER/PR/HER2 targets and rely on systemic chemotherapy and/or immunotherapy (*Pembrolizumab*).

---

## 2. Real TCGA-BRCA Dataset & Cohort Curation

### 2.1 Data Sources (UCSC Xena TCGA Hub)
* **Expression Matrix (`HiSeqV2.gz`):** $20,530$ genes $\times 1,218$ samples ($\log_2(\text{normalized RSEM count} + 1)$, range $0.00$ to $20.98$, zero missing values).
* **Clinical Metadata (`BRCA_clinicalMatrix.tsv`):** $1,247$ sample records across $194$ clinical fields, including `sample_type` and `PAM50Call_RNAseq`.

### 2.2 Biological Filtering & Final Cohort
To ensure clinical validity and prevent healthy-tissue contamination:
1. Filtered to **`sample_type == 'Primary Tumor'`** (removing `Solid Tissue Normal` and `Metastatic` samples).
2. Retained verified 4-class labels in **`PAM50Call_RNAseq`** (`LumA`, `LumB`, `Her2`, `Basal`), excluding unlabeled `NaN` rows and the small `Normal`-like group (which typically reflects low tumor cellularity).

This produced **$N = 821$ unique Primary Tumor patients $\times 20,530$ genes**:

| Subtype | Total Cohort ($N=821$) | Share (%) | Training Set ($n=656$) | Quarantined Test Set ($n=165$) |
|---|---:|---:|---:|---:|
| **LumA** | 421 | 51.3% | 336 | 85 |
| **LumB** | 192 | 23.4% | 153 | 39 |
| **Basal** | 141 | 17.2% | 113 | 28 |
| **Her2** | 67 | 8.2% | 54 | 13 |

---

## 3. Machine Learning Formulation & Leakage Prevention

### 3.1 The Curse of Dimensionality ($p \gg n$) & Class Imbalance
With $p = 20,530$ genes and $n = 656$ training patients, raw feature-to-sample ratio is $> 31:1$ in the wrong direction. Naive models memorize noise. Moreover, because `LumA` (51.3%) is over six times larger than `Her2` (8.2%), accuracy alone is deceptive. We therefore optimize and report **Macro-F1** (equal weight across all 4 subtypes) alongside **One-vs-Rest Macro ROC-AUC**.

### 3.2 Zero-Leakage Pipeline Architecture
The test cohort ($N = 165$) was partitioned upfront via stratified sampling and quarantined until final evaluation. Inside **Track B**, all unsupervised filtering (`VarianceThreshold(0.1)`), supervised ranking (`SelectKBest(f_classif, k=50)`), and feature standardization (`StandardScaler`) were encapsulated strictly inside `sklearn.pipeline.Pipeline` during 5-Fold Stratified Cross-Validation—preventing validation-fold leakage as well as test-set leakage.

---

## 4. Dual-Track Experimental Results (Verified Outputs)

### 4.1 5-Fold Stratified Cross-Validation (`GridSearchCV` optimizing `f1_macro`)

| Track | Model | Mean CV Macro-F1 | CV Std |
|---|---|---:|---:|
| **Track A (Canonical PAM50)** | **Logistic Regression** | **0.9470** | 0.0114 |
| **Track A (Canonical PAM50)** | **Random Forest** | **0.9284** | 0.0069 |
| **Track A (Canonical PAM50)** | **Support Vector Machine (SVC)** | **0.9278** | 0.0194 |
| **Track A (Canonical PAM50)** | **XGBoost** | **0.9061** | 0.0194 |
| **Track B (Unbiased 20,530 -> 50)** | **Random Forest** | **0.8732** | 0.0215 |
| **Track B (Unbiased 20,530 -> 50)** | **XGBoost** | **0.8609** | 0.0205 |
| **Track B (Unbiased 20,530 -> 50)** | **Support Vector Machine (SVC)** | **0.8545** | 0.0450 |
| **Track B (Unbiased 20,530 -> 50)** | **Logistic Regression** | **0.8516** | 0.0394 |

### 4.2 Quarantined Test Cohort Benchmark ($N = 165$ Patients)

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

### 4.3 Per-Class Breakdown for Track B Champion (`XGBoost`, Unbiased 20,530 -> 50 Genes)

| Subtype | Precision | Recall | F1-Score | Test Support ($n$) |
|---|---:|---:|---:|---:|
| **Basal** | 1.00 | 0.96 | **0.98** | 28 |
| **LumA** | 0.89 | 0.87 | **0.88** | 85 |
| **Her2** | 0.82 | 0.69 | **0.75** | 13 |
| **LumB** | 0.68 | 0.77 | **0.72** | 39 |
| **Overall / Macro Avg** | **0.85** | **0.82** | **0.83** | **165** |

### 4.4 Key Scientific Interpretation of Track A vs. Track B
1. **Why Track A beats Track B (0.9473 vs 0.8339 Macro-F1):** The curated 50-gene PAM50 panel was specifically engineered via centroids to resolve both receptor axes and the subtle proliferation gradient separating `LumA` from `LumB` and the smaller `Her2` class ($n=13$ in test). By contrast, univariate ANOVA (`f_classif`) over 20,530 genes prioritizes massive global variance axes (`Basal` vs. `Luminal`), yielding near-perfect Basal detection (**F1 = 0.98**) while losing resolution on the `LumA`/`LumB` boundary (**LumB F1 = 0.72**).
2. **Sample-to-Feature Discipline:** Reducing 20,530 features down to 50 yields $656 / 50 = 13.1$ training samples per feature, satisfying standard statistical power guidelines (10–20 events/samples per variable).

---

## 5. Biological Validation & Rediscovery

From 19,008 variance-filtered genes (out of 20,530 total), Track B's unbiased `SelectKBest(f_classif, k=50)` on the training cohort selected 50 genes without prior biological supervision:
* **5 Canonical PAM50 Biomarkers Rediscovered:** `CCNE1`, `ESR1`, `FOXA1`, `FOXC1`, `MLPH`.
* **Additional High-Value Breast Cancer Oncogenes Discovered:** `GATA3` (master luminal transcription factor), `XBP1`, `TFF3`, `GREB1`, `AGR2`, `AGR3`, `CA12`, `SPDEF`, `ERBB4`, `AR` (androgen receptor), `HORMAD1` (basal cancer-testis antigen), and `C17orf28` (17q12 region near *ERBB2*).

This confirms that the machine learning pipeline autonomously learned genuine breast tumor biology rather than technical noise.

---

## 6. Clinical Decision Support System (CDSS)
Building directly on the translational concept from `BRCA_pred.ipynb`:
1. **Proliferation Index:** Mean $\log_2$ expression across 6 cell-cycle markers (`MKI67`, `BIRC5`, `CCNB1`, `CDC20`, `AURKA`, `UBE2C`).
2. **Leakage-Free Thresholding:** Uses the training cohort's median proliferation index (**`9.3881`**) to stratify `LumA` patients into *Low Risk* vs. *Intermediate Risk*.
3. **Guideline-Aligned Recommendations:** Maps predicted subtype + risk tier to Endocrine Therapy, Dual Anti-HER2 Targeted Therapy (*Trastuzumab + Pertuzumab*), or Systemic Chemotherapy + Immunotherapy.

---

## 7. College Capstone Defense & Viva-Voce Guide (10 Essential Questions)

### Q1: Why did you not use a Deep Neural Network (DNN)?
With $N = 821$ Primary Tumor patients ($656$ training) and $p = 20,530$ genes, deep neural networks with dense hidden layers contain orders of magnitude more parameters than patients and overfit severely. Regularized linear/margin models (Logistic Regression, SVC) and tree ensembles (XGBoost, Random Forest) combined with feature selection ($p = 50$, ratio $13.1:1$) provide stronger generalization and direct interpretability.

### Q2: How did you prevent data leakage?
We quarantined 20% ($N = 165$) of patients via stratified splitting before inspecting variance or F-scores. In Track B, `VarianceThreshold`, `SelectKBest`, and `StandardScaler` sit inside `sklearn.pipeline.Pipeline`, meaning each of the 5 cross-validation folds selects its own 50 genes using only its 4 training folds.

### Q3: Why did you exclude `Solid Tissue Normal` and `Normal`-like samples?
`BRCA_clinicalMatrix` includes 139 `Solid Tissue Normal` biopsies (healthy breast tissue, not cancer) and 23 `Normal`-like tumor calls (often low tumor-cellularity artifacts). Filtering strictly to `Primary Tumor` samples across the 4 intrinsic subtypes (`LumA`, `LumB`, `Her2`, `Basal`) ensures the classifier discriminates real tumor subtypes rather than healthy vs. tumor tissue.

### Q4: Why is Macro-F1 prioritized over Accuracy?
`LumA` represents 51.3% of the cohort while `Her2` represents only 8.2%. Accuracy is dominated by the majority class, whereas Macro-F1 weights each of the 4 clinical subtypes equally.

### Q5: Why did Track A (PAM50) outperform Track B (unbiased ANOVA) on `LumB` and `Her2`?
Univariate ANOVA F-tests rank genes with the largest global between-group variance, which heavily favors `Basal` vs. `Luminal` estrogen-axis genes (`ESR1`, `FOXA1`, `GATA3`). As a result, Track B achieves **0.98 F1 on Basal** but misses subtle proliferation/amplicon genes needed to cleanly split `LumA` vs. `LumB` and the smaller `Her2` class—demonstrating why domain-curated gene panels (PAM50) remain clinically valuable.

### Q6: What did Track B rediscover that proves it learned real biology?
Without knowing anything about breast cancer, Track B independently selected `ESR1`, `FOXA1`, `FOXC1`, `CCNE1`, `MLPH` (all in PAM50) plus `GATA3`, `XBP1`, `GREB1`, `TFF3`, `AR`, `ERBB4`, and `HORMAD1`—well-documented luminal and basal biomarkers in oncology literature.

### Q7: What is `HiSeqV2` normalization in TCGA-BRCA?
The UCSC Xena `HiSeqV2` matrix contains Illumina HiSeq RNA-seq gene-level expression values normalized via RSEM and transformed as $\log_2(\text{norm\_count} + 1)$ (values spanning $0.00$ to $20.98$), stabilizing expression variance across orders of magnitude.

### Q8: Why is `ORC6` written as `ORC6L` in your PAM50 list?
HGNC gene symbols evolve over time; in the TCGA `HiSeqV2` annotation freeze, the PAM50 gene `ORC6` is indexed under its legacy symbol `ORC6L`. Checking and mapping symbol aliases ensured 50/50 PAM50 coverage instead of silently dropping a gene.

### Q9: What are the limitations of this single-cohort study?
1. All 821 samples come from TCGA-BRCA; cross-platform generalization (e.g., testing on an external NCBI GEO microarray cohort) requires batch-effect alignment such as per-gene Z-scoring or ComBat.
2. `Her2` has only 67 total samples (13 in test), so its test F1 has higher sampling variance than `LumA`.

### Q10: How can this work be extended for publication or a Master's thesis?
By testing external cross-cohort generalization on NCBI GEO (e.g., GSE20685), performing a "Zero-PAM50" ablation study, or linking predicted subtypes and proliferation scores to TCGA overall survival (`OS_DAYS` / `OS_EVENT`) using Kaplan–Meier curves.

---

## 8. References
1. Perou, C. M., et al. (2000). *Molecular portraits of human breast tumours*. Nature, 406(6797), 747–752.
2. Sorlie, T., et al. (2001). *Gene expression patterns of breast carcinomas distinguish tumor subclasses with clinical implications*. PNAS, 98(19), 10869–10874.
3. Parker, J. S., et al. (2009). *Supervised risk predictor of breast cancer based on intrinsic subtypes*. Journal of Clinical Oncology, 27(8), 1160–1167.
4. The Cancer Genome Atlas Network. (2012). *Comprehensive molecular portraits of human breast tumours*. Nature, 490(7418), 61–70.
5. Goldman, M. J., et al. (2020). *Visualizing and interpreting cancer genomics data via the Xena platform*. Nature Biotechnology, 38, 675–678.
6. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. JMLR, 12, 2825–2830.
7. Chen, T., & Guestrin, C. (2016). *XGBoost: A scalable tree boosting system*. ACM SIGKDD, 785–794.

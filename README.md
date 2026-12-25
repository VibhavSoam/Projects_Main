# AGTR1 QSAR: Ensemble Classifier Comparison

An interactive **Streamlit** web application comparing three ensemble machine learning classifiers—**HistGradientBoosting**, **AdaBoost**, and **ExtraTrees**—for predicting bioactivity (`Active` vs. `Inactive`) of **Angiotensin II Type 1 Receptor (AGTR1)** compounds from ChEMBL.

**Live App:** *(Add your Streamlit Community Cloud URL here after deployment)*

---

## Project Overview

In computational drug discovery, Quantitative Structure–Activity Relationship (QSAR) models map molecular descriptors to biological activity. This app automates the full preprocessing, feature-selection, training, and evaluation pipeline across 821 ChEMBL AGTR1 compounds (1,233 numerical descriptors) and exposes interactive controls for test split size and descriptor count.

---

## Dataset

* **`AGTR_Activity.xlsx`**: 821 compounds containing `Molecule ChEMBL ID`, `IC50 (nM)`, `pIC50`, and `Smiles`.
* **`AGTR_Cleaned_desc.xlsx`**: 821 compounds × 1,233 numerical molecular descriptors (`NAME` mapped to `Molecule ChEMBL ID`).
* **Target Definition**: Binary classification based on `pIC50` threshold:
  * **Active (`1`)**: `pIC50 >= 6`
  * **Inactive (`0`)**: `pIC50 < 6`[cite: 1, 2, 3]

---

## Pipeline & Methodology

1. **Data Merging & Cleaning**: Deduplicates records on `NAME` / `Molecule ChEMBL ID`, merges activity and descriptor tables, drops invalid/infinite values, and applies mean imputation (`SimpleImputer`).
2. **Feature Filtering**:
   * **Zero-Variance Filter**: Removes constant descriptors using `VarianceThreshold`.
   * **Activity Correlation Filter**: Retains descriptors with `|r| >= 0.10` correlation with `pIC50`.
   * **Collinearity Pruning**: Removes highly redundant descriptors with pairwise correlation `r > 0.65`.
3. **Train-Test Split**: Stratified `80/20` split (adjustable via sidebar slider from `15%` to `30%`).
4. **Feature Selection (Top-N Descriptors)**:
   * **HistGradientBoosting**: Ranked using **Permutation Importance** (since it has no built-in `feature_importances_` attribute).
   * **AdaBoost & ExtraTrees**: Ranked using built-in tree-based `feature_importances_`.
5. **Model Evaluation**: Accuracy, ROC-AUC, Precision, Recall, F1-Score, Matthews Correlation Coefficient (MCC), ROC Curves, Precision-Recall Curves, and Confusion Matrices[cite: 1, 2, 3].

---

## Model Performance Summary (80/20 Stratified Split, Top 5 Descriptors)

| Model | Accuracy (%) | ROC-AUC | Precision | Recall | F1-Score | MCC | Top 5 Descriptors |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **HistGradientBoosting** | 91.50 | 0.9524 | 0.9580 | 0.9344 | 0.9461 | 0.7475 | `ATS6m, MATS2i, GATS8e, MATS2e, MATS3m` |
| **AdaBoost** | 92.16 | 0.9737 | 0.9583 | 0.9426 | 0.9504 | 0.7636 | `ATS6m, MATS2e, GATS8e, BIC5, MATS4e` |
| **ExtraTrees** | **94.12** | **0.9738** | **0.9593** | **0.9672** | **0.9633** | **0.8159** | `ATS6m, MATS2i, MATS2e, MATS3m, gmax` |[cite: 5]

---

## How to Run Locally

```bash
# 1. Clone the repository
git clone [https://github.com/VibhavSoam/](https://github.com/VibhavSoam/)<your-repo-name>.git
cd <your-repo-name>

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit app
streamlit run app.py

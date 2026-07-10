================================================================================
 ML-BASED MEDICAL DIAGNOSTICS SYSTEM FOR INFECTIOUS DISEASES (CASE STUDY: COVID-19)
================================================================================

PUBLICATION
-----------
Title:    ML-based Medical Diagnostics System for Infectious Diseases
          (Case Study: COVID-19)
Venue:    2026 IEEE International Systems Conference (SysCon)
DOI:      10.1109/syscon66367.2026.11503514
IEEE:     https://ieeexplore.ieee.org/abstract/document/11503514

Authors:  Sanjay Manda, Siddhartha Vinnakota, Manohar Adapa,
          Bindu Chandra Shekar Reddy, Akanksha Ojha, Bonaventure C. Molokwu
Affil.:   California State University, Sacramento

ABSTRACT
--------
Early and reliable identification of COVID-19 cases is important for timely
public-health response, especially where laboratory resources are limited.
This study develops a supervised machine learning model to predict COVID-19
infection status using the Mexico National Epidemiological Surveillance
Dataset, which contains demographics, comorbidities, clinical indicators,
and symptom-related dates.

The dataset includes substantial noise, government-coded missing values, and
class imbalance. Sentinel codes (97, 98, 99) are treated as missing rather
than clinical values. Engineered features include comorbidity count, age
groups, and symptom-to-admission intervals. Among several models evaluated,
the tuned XGBoost classifier achieved the strongest performance.

REPORTED RESULTS (TEST SET)
---------------------------
Accuracy:              0.72
Positive-class Recall: 0.73
Macro F1-Score:        0.72
ROC-AUC:               0.80

REPOSITORY OVERVIEW
-------------------
This repository contains the complete reproducible pipeline associated with
the published IEEE paper:

  - Code_ML.ipynb                      Main analysis notebook
  - mexico_covid19.csv                 Raw dataset (~263,000 records)
  - final_xgb_covid_model_bundle.joblib Saved tuned XGBoost model
  - project_delta.pdf                  Project report
  - requirements.txt                   Python dependencies

DATASET
-------
Source:   Mexico Ministry of Health open COVID-19 data
          (National Epidemiological Surveillance System)
Records:  ~263,007 patient entries, 41 raw features
Target:   covid_test_result (binary: positive = 1, negative = 0)

METHODOLOGY SUMMARY
-------------------

1. DATA CLEANING
   - Spanish column names renamed to English
   - Sentinel missing codes (97, 98, 99) converted to NaN
   - Dates converted to ordinal numeric features
   - Non-predictive IDs and administrative text removed

2. EXPLORATORY DATA ANALYSIS
   - Summary statistics, skewness, and missingness analysis
   - Histograms, boxplots, and categorical frequency plots
   - Target class distribution and imbalance assessment

3. FEATURE ENGINEERING
   - Comorbidity count
   - Age-group categories
   - Symptom-to-admission delay (days)
   - Mortality indicators and admission-to-death intervals
   - Seasonal month features

   Features are grouped into biological, behavioral, system/governmental,
   and temporal categories.

4. PREPROCESSING
   - ColumnTransformer with median imputation + StandardScaler (numeric)
   - Mode imputation + one-hot encoding (categorical)
   - Stratified train/test split

5. MODEL TRAINING AND EVALUATION
   Models evaluated:
     - Decision Tree, Random Forest, k-Nearest Neighbors
     - Logistic Regression, HistGradientBoosting
     - XGBoost, LightGBM, CatBoost
     - Stacking ensemble (XGBoost + LightGBM -> Logistic Regression)

   Metrics: accuracy, precision, recall, F1, ROC-AUC, confusion matrices

6. HYPERPARAMETER TUNING
   - Randomized search on XGBoost optimized for validation ROC-AUC
   - Final model evaluated on held-out test set

7. INTERPRETABILITY
   - Gini-based feature importances (XGBoost)
   - Permutation importance (ROC-AUC drop on shuffle)

8. MODEL DEPLOYMENT
   - Final bundle saved with joblib (model, imputer, feature names)

CITATION
--------
@inproceedings{manda2026mlbased,
  title={ML-based Medical Diagnostics System for Infectious Diseases
         (Case Study: COVID-19)},
  author={Manda, Sanjay and Vinnakota, Siddhartha and Adapa, Manohar and
          Reddy, Bindu Chandra Shekar and Ojha, Akanksha and
          Molokwu, Bonaventure C.},
  booktitle={2026 IEEE International Systems Conference (SysCon)},
  year={2026},
  doi={10.1109/syscon66367.2026.11503514}
}

DISCLAIMER
----------
This software is for research and educational use only. It is not intended
for clinical diagnosis or use as a medical device.

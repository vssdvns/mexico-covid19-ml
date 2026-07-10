# ML-Based Medical Diagnostics for Infectious Diseases (COVID-19)

[![IEEE Xplore](https://img.shields.io/badge/IEEE-Published-blue)](https://ieeexplore.ieee.org/abstract/document/11503514)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-Research%20%2F%20Educational-lightgrey)](LICENSE)

Official code repository for the IEEE SysCon 2026 paper:

> **ML-based Medical Diagnostics System for Infectious Diseases (Case Study: COVID-19)**  
> Sanjay Manda, Siddhartha Vinnakota, Manohar Adapa, Bindu Chandra Shekar Reddy, Akanksha Ojha, Bonaventure C. Molokwu  
> *California State University, Sacramento*  
> [IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/11503514) · [DOI: 10.1109/syscon66367.2026.11503514](https://doi.org/10.1109/syscon66367.2026.11503514)

---

## Abstract

Early and reliable identification of COVID-19 cases is critical for timely public-health response, particularly in settings where laboratory capacity is limited. This work presents a supervised machine learning framework to predict COVID-19 infection status using the **Mexico National Epidemiological Surveillance Dataset** — a large-scale registry containing demographics, comorbidities, clinical indicators, and symptom-related dates.

The dataset presents significant practical challenges: government-coded missing values (97, 98, 99), label noise, and class imbalance. We address these through a structured preprocessing pipeline, domain-informed feature engineering, and systematic model comparison. Among nine classifiers evaluated, **tuned XGBoost** achieved the strongest held-out performance.

## Key Results

| Metric | Score |
|--------|-------|
| **Accuracy** | 0.72 |
| **Positive-class Recall** | 0.73 |
| **Macro F1-Score** | 0.72 |
| **ROC-AUC** | 0.80 |

These findings demonstrate that a well-designed preprocessing pipeline combined with gradient-boosting methods can deliver reliable COVID-19 predictions from large-scale epidemiological surveillance data.

## Highlights

- End-to-end pipeline: ingestion → EDA → feature engineering → preprocessing → training → evaluation → deployment
- Handles Mexican health-record conventions (sentinel missing codes, Spanish schema, ordinal date encoding)
- Compares **9 models**: Decision Tree, Random Forest, KNN, Logistic Regression, HistGradientBoosting, XGBoost, LightGBM, CatBoost, and a stacking ensemble
- **Two-level stacking** ensemble (XGBoost + LightGBM → Logistic Regression meta-learner)
- Hyperparameter tuning via randomized search optimized for ROC-AUC
- Model interpretability via Gini-based and permutation feature importances
- Production-ready model bundle exported with `joblib`

## Dataset

| Property | Value |
|----------|-------|
| Source | [Mexico COVID-19 Open Data](https://www.gob.mx/salud/documentos/datos-abiertos-de-covid-19-mexico) (National Epidemiological Surveillance System) |
| Records | ~263,000 patient entries |
| Features | 41 raw fields → engineered feature set after cleaning |
| Target | `covid_test_result` — binary (positive = 1, negative = 0) |

## Methodology

### 1. Data Cleaning
- Rename Spanish columns to English equivalents
- Convert sentinel codes (97, 98, 99) to proper `NaN` values
- Parse dates into ordinal numeric features
- Remove non-predictive administrative fields

### 2. Feature Engineering
- Comorbidity count per patient
- Categorical age groups
- Symptom-to-admission delay (days)
- Mortality flags and admission-to-death intervals
- Seasonal month features from admission and symptom dates

Feature groups follow epidemiological categories: **biological**, **behavioral**, **system/governmental**, and **temporal**.

### 3. Preprocessing
`ColumnTransformer` pipeline:
- **Numeric:** median imputation → `StandardScaler`
- **Categorical:** mode imputation → one-hot encoding
- **Split:** stratified train/test to preserve class distribution

### 4. Modeling & Evaluation
Models are evaluated with accuracy, precision, recall, F1-score, ROC-AUC, confusion matrices, and classification reports. The final XGBoost model is selected after randomized hyperparameter search and exported for inference.

## Repository Structure

```
├── Code_ML.ipynb                        # Full reproducible analysis notebook
├── mexico_covid19.csv                   # Raw epidemiological dataset
├── final_xgb_covid_model_bundle.joblib  # Tuned XGBoost model + imputer + feature names
├── project_delta.pdf                    # Project report
├── requirements.txt                     # Python dependencies
├── README.md                            # This file
└── README.txt                           # Extended technical documentation
```

## Getting Started

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
git clone https://github.com/vssdvns/mexico-covid19-ml.git
cd mexico-covid19-ml
pip install -r requirements.txt
```

### Run the Notebook

```bash
jupyter notebook Code_ML.ipynb
```

Place `mexico_covid19.csv` in the same directory as the notebook.

### Load the Saved Model

```python
import joblib

bundle = joblib.load("final_xgb_covid_model_bundle.joblib")
model = bundle["model"]
imputer = bundle["imputer"]
feature_names = bundle["feature_names"]
```

## Models Evaluated

| Model | Category |
|-------|----------|
| Decision Tree | Baseline |
| Random Forest | Ensemble |
| k-Nearest Neighbors | Similarity-based |
| Logistic Regression | Probability-based |
| HistGradientBoosting | Gradient boosting |
| **XGBoost** | **Gradient boosting (final model)** |
| LightGBM | Gradient boosting |
| CatBoost | Gradient boosting |
| Stacking Ensemble | XGBoost + LightGBM → Logistic Regression |

## Citation

If you use this code or build upon this work, please cite our paper:

```bibtex
@inproceedings{manda2026mlbased,
  title={ML-based Medical Diagnostics System for Infectious Diseases (Case Study: COVID-19)},
  author={Manda, Sanjay and Vinnakota, Siddhartha and Adapa, Manohar and Reddy, Bindu Chandra Shekar and Ojha, Akanksha and Molokwu, Bonaventure C.},
  booktitle={2026 IEEE International Systems Conference (SysCon)},
  year={2026},
  doi={10.1109/syscon66367.2026.11503514},
  url={https://ieeexplore.ieee.org/abstract/document/11503514}
}
```

## Authors

| Author | Affiliation |
|--------|-------------|
| Sanjay Manda | California State University, Sacramento |
| Siddhartha Vinnakota | California State University, Sacramento |
| Manohar Adapa | California State University, Sacramento |
| Bindu Chandra Shekar Reddy | California State University, Sacramento |
| Akanksha Ojha | California State University, Sacramento |
| Bonaventure C. Molokwu | California State University, Sacramento |

## Disclaimer

This repository is provided for **research and educational purposes**. The models and code are not intended for clinical diagnosis or deployment as a medical device. Always consult qualified healthcare professionals for medical decisions.

## License

The underlying COVID-19 dataset is published as open data by the Mexican Ministry of Health. Code and documentation in this repository are shared for academic and research use in connection with the published IEEE work.

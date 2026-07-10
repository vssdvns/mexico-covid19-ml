# Mexico COVID-19 Machine Learning Pipeline

An end-to-end machine learning project for predicting COVID-19 test outcomes using the [Mexico COVID-19 open dataset](https://www.gob.mx/salud/documentos/datos-abiertos-de-covid-19-mexico). The workflow follows the formal stages of modern ML practice: data ingestion, exploration, feature engineering, preprocessing, model training, evaluation, comparison, hyperparameter tuning, and deployment.

## Project Overview

This project analyzes `mexico_covid19.csv` (~263K patient records, 41 features) to predict whether a COVID-19 test result is positive or negative. The pipeline is implemented in a single Jupyter notebook and aligns with CSC 215/CSC 219 coursework concepts including data exploration, feature engineering, information-based learning, similarity-based learning, and probability-based learning.

### Key Steps

1. **Data Cleaning** — Spanish column names are renamed to English; unknown values (97, 98, 99) are converted to NaN; dates are parsed into ordinal features.
2. **Exploratory Data Analysis** — Summary statistics, histograms, boxplots, and class distribution analysis.
3. **Feature Engineering** — Comorbidity counts, age groups, symptom-to-admission delays, mortality flags, and seasonal month features.
4. **Preprocessing** — `ColumnTransformer` with median imputation + `StandardScaler` for numeric features and mode imputation + one-hot encoding for categoricals.
5. **Model Training** — Decision Tree, Random Forest, KNN, Logistic Regression, HistGradientBoosting, XGBoost, LightGBM, CatBoost, and a stacking ensemble.
6. **Hyperparameter Tuning** — Randomized search on XGBoost optimized for ROC-AUC.
7. **Interpretability** — Gini-based and permutation feature importances.
8. **Model Export** — Final tuned XGBoost model saved as `final_xgb_covid_model_bundle.joblib`.

## Repository Structure

```
├── Code_ML.ipynb                      # Main analysis notebook
├── mexico_covid19.csv                 # Raw dataset
├── final_xgb_covid_model_bundle.joblib  # Saved model bundle
├── project_delta.pdf                  # Project report
├── requirements.txt                   # Python dependencies
└── README.md                          # This file
```

## Getting Started

### Prerequisites

- Python 3.10+
- pip

### Installation

```bash
git clone https://github.com/Sanjay1016/mexico-covid19-ml.git
cd mexico-covid19-ml
pip install -r requirements.txt
```

### Running the Notebook

```bash
jupyter notebook Code_ML.ipynb
```

Ensure `mexico_covid19.csv` is in the same directory as the notebook.

### Loading the Saved Model

```python
import joblib

bundle = joblib.load("final_xgb_covid_model_bundle.joblib")
model = bundle["model"]
imputer = bundle["imputer"]
feature_names = bundle["feature_names"]
```

## Models Evaluated

| Model | Type |
|-------|------|
| Decision Tree | Baseline |
| Random Forest | Ensemble |
| K-Nearest Neighbors | Similarity-based |
| Logistic Regression | Probability-based |
| HistGradientBoosting | Gradient boosting |
| XGBoost | Gradient boosting (final model) |
| LightGBM | Gradient boosting |
| CatBoost | Gradient boosting |
| Stacking Ensemble | XGBoost + LightGBM → Logistic Regression meta-learner |

## Evaluation Metrics

All models are evaluated using:

- Accuracy, Precision, Recall, F1-score
- ROC-AUC
- Confusion matrices
- Classification reports

## Dataset

The dataset contains anonymized patient records from Mexico's Ministry of Health, including demographics, comorbidities, hospitalization details, and test results. The target variable `RESULTADO` is binarized: positive = 1, negative = 0.

## License

This project is for educational purposes (CSC 215/CSC 219). The underlying COVID-19 dataset is published as open data by the Mexican government.

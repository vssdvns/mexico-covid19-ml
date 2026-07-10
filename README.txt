README
Mexico COVID-19 Machine Learning Pipeline

This project presents a complete end-to-end machine learning system for predicting COVID-19 test outcomes using the mexico_covid19.csv dataset. The workflow reflects the methodology taught in CSC 215/CSC 219, following the formal stages of modern machine learning practice: data ingestion, data exploration, feature engineering, preprocessing, model training, model evaluation, model comparison, hyperparameter tuning, and final model deployment. Every major stage implemented in the notebook is directly supported by concepts from the course lectures, including Data Exploration, Feature Engineering, Information-Based Learning, Similarity-Based Learning, and Probability-Based Learning.

Overview of the Project

The analysis begins by loading the original dataset and performing an initial inspection to understand its structure, size, data types, and missingness patterns. Because the dataset uses Spanish variable names, all columns are systematically renamed into clear English equivalents such as age, sex, pneumonia, admission_date, and covid_test_result. This improves interpretability and consistency throughout the workflow.

The target variable (covid_test_result) is transformed into a binary outcome where a positive COVID test is encoded as 1 and a negative test as 0. Non-predictive fields such as IDs, administrative text labels, and redundant geographic descriptors are removed. Date fields are converted into numerical ordinal representations so that machine learning models can interpret them properly. In addition, several Mexican health-record conventions use numeric codes like 97, 98, and 99 to represent unknown values; these are converted to proper NaN markers for later imputation.

A structured grouping of features is created to reflect the conceptual categories used in the course: biological characteristics (such as age, pregnancy status, and chronic conditions), human behavioral factors (such as smoking or contact with confirmed cases), system-level and governmental attributes (including health sector, patient type, and ICU admission), and time-related fields (such as symptom-onset dates and admission dates). These groupings help guide both analysis and interpretation.

Exploratory Data Analysis (EDA)

After cleaning the dataset, the notebook performs a detailed exploratory analysis. Summary statistics, data types, skewness values, and missingness distributions are examined. Histograms and boxplots are generated for numeric fields so that the breadth, normality, and outlier behavior of each feature become immediately visible. Categorical features are explored through frequency tables and count plots. The distribution of the target variable is also visualized to evaluate class imbalance, a key factor influencing downstream modeling decisions.

Feature Engineering

The project introduces several higher-level features that enrich the predictive power of the dataset. A comorbidity count variable is created by tallying chronic illnesses per patient. Age values are converted into categorical age groups, offering an interpretable demographic segmentation. Time-delay features quantify the number of days between symptom onset and hospital admission. Mortality-related features identify whether a patient died and how many days passed between admission and death. Additional temporal variables, such as the month of admission or symptom onset, capture seasonal trends in infection behavior.

These engineered features align with the Feature Generation and Feature Transformation concepts taught in Lecture 3, which emphasize converting raw fields into meaningful, domain-informed predictors.

Preprocessing and Train/Test Splitting

The notebook constructs a preprocessing pipeline using scikit-learn’s ColumnTransformer. Numeric features are imputed using median values and scaled with StandardScaler, while categorical features undergo mode imputation followed by one-hot encoding. This ensures that downstream learning algorithms receive uniformly clean, numerical input.

The dataset is then split into training and testing partitions using a stratified split, guaranteeing that both subsets preserve the original class distribution. This principle is consistent with the model evaluation and cross-validation strategies covered in the course.

Model Training and Evaluation

Multiple machine learning models are trained, each wrapped in a unified pipeline that applies the shared preprocessing steps. The baseline models include a Decision Tree, a Random Forest, and a k-Nearest Neighbors classifier; the KNN model is evaluated on a reduced dataset for computational efficiency.

Each model is evaluated using accuracy, precision, recall, F1-score, ROC-AUC, confusion matrices, and full classification reports. These metrics correspond directly to the Classification Objective Functions introduced in Lecture 3, including Accuracy, Precision, Recall, F-measure, and AUC.

The project then proceeds to more advanced models. A balanced Random Forest and a balanced Logistic Regression model are trained to better handle class imbalance. A HistGradientBoosting classifier is also introduced, requiring a dense preprocessing pipeline due to its architectural constraints. The analysis further incorporates CatBoost, XGBoost, and LightGBM for state-of-the-art boosting performance.

Stacking Ensemble

A two-level stacking model is constructed, combining predictions from XGBoost and LightGBM using Logistic Regression as a meta-learner. Out-of-fold predictions from a Stratified K-Fold cross-validation procedure form the training data for the meta-model. This ensemble approach enhances generalization and often outperforms the individual base models.

Final XGBoost Model and Hyperparameter Tuning

A final XGBoost model is refit using only numeric features and median imputation. The notebook performs a randomized hyperparameter search across multiple XGBoost settings, selecting the parameter combination that yields the highest validation ROC-AUC. The tuned model is then evaluated on the test set using the full suite of classification metrics.

Model Comparison and Interpretability

A consolidated evaluation framework is used to compare all major models. ROC curves for each model are plotted on a shared axis to visualize discriminative performance, and confusion matrices are displayed to assess classification behavior in detail.

Feature importance is examined in two ways. First, Gini-based (mean decrease in impurity) importances from the final XGBoost model reveal which variables contribute most strongly to the learned decision surfaces. Second, permutation importance quantifies the drop in ROC-AUC caused by shuffling each feature, providing a more robust, model-agnostic measure of predictive influence.

Saving the Final Model

The final tuned XGBoost model is stored along with its imputer and list of feature names using joblib. This bundle allows for predictable and consistent inference in any external environment and can be reloaded with a few lines of Python code.
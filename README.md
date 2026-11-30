# Heart Disease Prediction

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Classification-blue)

## Project Overview

An end-to-end machine learning project designed to predict the presence of heart disease using patient health and cardiovascular measurements.

The project compares six classification algorithms using both original preprocessed features and PCA-reduced features, with model selection based on stratified cross-validation.

**Final Model:** Logistic Regression (Original Preprocessed Features)

**Test Accuracy:** 88.89% | **Test Recall:** 93.75% | **Test ROC-AUC:** 94.69%

## Project Objectives

- Perform data analysis to understand patient characteristics and data quality.
- Build and compare machine learning models for binary classification.
- Evaluate the impact of dimensionality reduction using PCA.
- Select a suitable model based on cross-validation performance.
- Provide hospital recommendations and document challenges and limitations.
- Save the trained preprocessing and classification pipeline for future application development.

## Dataset

The dataset originates from the DrivenData [Machine Learning with a Heart](https://www.drivendata.org/competitions/54/machine-learning-with-a-heart/page/107/) project.

| Attribute | Details |
|---|---|
| Patient Records | 180 |
| Raw Predictor Features | 13 |
| Preprocessed Features | 16 |
| PCA Components | 13 |
| Target Variable | `heart_disease_present` |
| Class 0 | 100 records (55.56%) — No Heart Disease |
| Class 1 | 80 records (44.44%) — Heart Disease Present |

The predictors include age, sex, resting blood pressure, serum cholesterol, chest pain type, maximum heart rate, ECG results, and other cardiovascular measurements.

The feature and label datasets are joined using `patient_id`, which is subsequently removed from the predictors.

## Project Workflow

```mermaid
flowchart TD
    A[Data Collection and Merging] --> B[Exploratory Data Analysis]
    B --> C[Outlier Detection]
    C --> D[Stratified Train-Test Split]
    D --> E[Data Preprocessing]
    E --> F[Original Processed Features]
    E --> G[PCA-Reduced Features]
    F --> H[Six Classification Algorithms]
    G --> H
    H --> I[5-Fold Stratified Cross-Validation]
    I --> J[Final Model Selection]
    J --> K[Final Model Evaluation]
    K --> L[Model Serialization]
```

## Data Analysis and Preprocessing

- Dataset inspection, descriptive statistics, missing-value and duplicate checks.
- Target distribution and numerical feature distributions using KDE plots.
- IQR-based outlier detection; potentially genuine medical observations were retained.
- Stratified 80:20 train-test split (144 training and 36 testing records).
- StandardScaler for selected numerical features.
- Yeo-Johnson transformation for skewed numerical features.
- One-Hot Encoding for categorical variables and passthrough for binary variables.
- PCA reduced 16 processed features to 13 components, retaining approximately **97.09%** of variance on the training data.
- Preprocessing and PCA were incorporated into pipelines for cross-validation to avoid data leakage between training and validation folds.

## Machine Learning Algorithms

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. K-Nearest Neighbors (KNN)
5. Support Vector Machine (SVM)
6. Extreme Gradient Boosting (XGBoost)

Each algorithm was evaluated using both feature sets, resulting in 12 model configurations. Models were ranked by mean F1-score from 5-fold stratified cross-validation.

## Model Comparison

| Algorithm | Original Features — CV F1 | PCA Features — CV F1 |
|---|---:|---:|
| **Logistic Regression** | **79.89%** | 77.55% |
| Random Forest | 77.78% | 76.55% |
| XGBoost | 76.69% | 75.92% |
| Support Vector Machine | 75.22% | 75.42% |
| Decision Tree | 71.62% | 72.20% |
| K-Nearest Neighbors | 71.53% | 71.46% |

**Logistic Regression with Original Preprocessed Features** achieved the highest mean cross-validation F1-score and was selected as the final model.

### Final Model Performance

| Evaluation Metric | Cross-Validation (Mean) | Test Dataset |
|---|---:|---:|
| Accuracy | 82.66% | 88.89% |
| Precision | 85.70% | 83.33% |
| Recall | 76.54% | 93.75% |
| F1-Score | 79.89% | 88.24% |
| ROC-AUC | 87.09% | 94.69% |

The model correctly identified **15 out of 16 heart disease cases** in the test dataset, demonstrating promising predictive performance, particularly in recall.

These results are exploratory because the same test dataset was previously used for model comparisons.

The final model was serialized using Joblib along with its complete preprocessing pipeline for future application development.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | scikit-learn, XGBoost |
| Dimensionality Reduction | PCA |
| Model Validation | Stratified K-Fold Cross-Validation |
| Model Serialization | Joblib |
| Development Environment | Jupyter Notebook |
| Planned Web Application | Streamlit |

## Repository Structure

```text
Heart-Disease-Prediction/
├── Dataset/
│   ├── values.csv
│   └── labels.csv
├── Heart_Disease_Prediction.ipynb
├── heart_disease_pipeline.pkl
├── requirements.txt
└── README.md
```

## Limitations

- The dataset contains only 180 patient records.
- The limited dataset size may affect model generalization.
- Model performance may vary across different patient populations.
- The test dataset was previously used for exploratory model comparisons.
- External clinical validation is necessary before real-world medical use.

## Future Scope

- Develop an interactive and user-friendly web application using Streamlit.
- Integrate the trained machine learning pipeline for real-time predictions.
- Display prediction results and model-estimated probabilities through interactive visualizations.
- Deploy the application on Streamlit Community Cloud.
- Implement Explainable AI (XAI) techniques such as SHAP to improve model interpretability.
- Evaluate and improve model performance using larger and more diverse datasets.

## Disclaimer

This project is intended for educational and demonstration purposes only. Model outputs are not clinical diagnoses or validated medical risk estimates and must not replace professional medical advice.

## Author

**Anurag Chakravarty**

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/anurag-chakravarty/)

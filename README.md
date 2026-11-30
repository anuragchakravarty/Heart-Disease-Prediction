# Heart Disease Prediction

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Classification-blue)

## Project Overview

An end-to-end machine learning project for predicting the presence of heart disease using patient health and cardiovascular measurements. The project compares six classification algorithms using both original preprocessed features and PCA-reduced features, with model selection based on stratified cross-validation.

**Project ID:** PRCP-1016 — DataMites Capstone  
**Final model:** Logistic Regression (original preprocessed features)  
**Test accuracy:** 88.89% | **Test recall:** 93.75% | **Test ROC-AUC:** 94.69%

## Project Objectives

- Perform data analysis to understand patient characteristics and data quality.
- Build and compare machine learning models for binary classification.
- Select a suitable model based on cross-validation performance.
- Provide hospital recommendations and document challenges and limitations.
- Save the trained preprocessing and classification pipeline for future application development.

## Dataset

The dataset originates from the DrivenData [Machine Learning with a Heart](https://www.drivendata.org/competitions/54/machine-learning-with-a-heart/page/107/) project.

| Attribute | Details |
|---|---|
| Patient records | 180 |
| Raw predictor features | 13 |
| Preprocessed features | 16 |
| PCA components | 13 |
| Target variable | `heart_disease_present` |
| Class 0 | 100 records (55.56%) — No heart disease |
| Class 1 | 80 records (44.44%) — Heart disease present |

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
    J --> K[Final Evaluation]
    K --> L[Saved Model Pipeline]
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
- Preprocessing and PCA were incorporated into pipelines for cross-validation to avoid leakage between training and validation folds.

## Machine Learning Algorithms

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. K-Nearest Neighbors (KNN)
5. Support Vector Machine (SVM)
6. XGBoost

Each algorithm was evaluated using both feature sets, resulting in 12 configurations. Models were ranked by mean F1-score from 5-fold stratified cross-validation.

## Model Comparison

| Algorithm | Original features — CV F1 | PCA features — CV F1 |
|---|---:|---:|
| **Logistic Regression** | **79.89%** | 77.55% |
| Random Forest | 77.78% | 76.55% |
| XGBoost | 76.69% | 75.92% |
| SVM | 75.22% | 75.42% |
| Decision Tree | 71.62% | 72.20% |
| KNN | 71.53% | 71.46% |

**Logistic Regression with original preprocessed features** achieved the highest mean cross-validation F1-score and was selected as the final model.

### Final Model Performance

| Evaluation Metric | Cross-Validation (mean) | Test Dataset |
|---|---:|---:|
| Accuracy | 82.66% | 88.89% |
| Precision | 85.70% | 83.33% |
| Recall | 76.54% | 93.75% |
| F1-Score | 79.89% | 88.24% |
| ROC-AUC | 87.09% | 94.69% |

The model correctly identified 15 of the 16 heart disease cases in the test dataset. These results are exploratory because the same test dataset was previously used for model comparisons.

## Technology Stack

- **Language:** Python
- **Data analysis:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine learning:** scikit-learn, XGBoost
- **Model serialization:** Joblib
- **Development environment:** Jupyter Notebook
- **Planned application:** Streamlit

## Repository Structure

```text
Heart-Disease-Prediction/
├── Dataset/
│   ├── values.csv
│   └── labels.csv
├── Instructions/
│   ├── PRCP-1016-HeartDieseasePred.docx
│   └── description.docx
├── Heart_Disease_Prediction.ipynb
├── heart_disease_pipeline.pkl
├── requirements.txt
└── README.md
```

## Installation and Usage

### 1. Clone the repository

```bash
git clone https://github.com/anuragchakravarty/Heart-Disease-Prediction.git
cd Heart-Disease-Prediction
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the notebook

```bash
jupyter notebook Heart_Disease_Prediction.ipynb
```

Open the notebook and run the cells in order. Ensure the CSV paths point to `Dataset/values.csv` and `Dataset/labels.csv`, and the model output path points to `heart_disease_pipeline.pkl` in the project directory.

### 4. Load the saved pipeline

```python
import joblib
import pandas as pd

model = joblib.load('heart_disease_pipeline.pkl')

# Illustrative input for an educational prediction
patient = pd.DataFrame([{
    'age': 55,
    'sex': 1,
    'chest_pain_type': 3,
    'resting_blood_pressure': 145,
    'serum_cholesterol_mg_per_dl': 250,
    'fasting_blood_sugar_gt_120_mg_per_dl': 0,
    'resting_ekg_results': 1,
    'max_heart_rate_achieved': 140,
    'exercise_induced_angina': 1,
    'oldpeak_eq_st_depression': 2.3,
    'slope_of_peak_exercise_st_segment': 2,
    'num_major_vessels': 1,
    'thal': 'reversible_defect'
}])

prediction = model.predict(patient)[0]
probability = model.predict_proba(patient)[0]

print('Predicted class:', prediction)
print('Model-estimated probability of class 1:', probability[1])
```

The saved pipeline accepts 13 raw features and automatically transforms them into the 16 processed features required by the final classifier. Use compatible library versions and load only trusted serialized model files.

## Limitations

- The dataset contains only 180 patient records.
- Generalization to other patient populations has not been established.
- The test dataset was previously used for exploratory model comparisons.
- External clinical validation is necessary before real-world medical use.

## Future Scope

- Develop an interactive Streamlit application for entering patient features and displaying model predictions.
- Deploy the application on Streamlit Community Cloud.
- Explore Explainable AI (XAI) techniques such as SHAP.
- Evaluate the model using larger, more diverse datasets.

## Disclaimer

This project is intended for educational and demonstration purposes only. Model outputs are not clinical diagnoses or validated medical risk estimates and must not replace professional medical advice.

## Author

**Anurag Chakravarty**  
[GitHub](https://github.com/anuragchakravarty)

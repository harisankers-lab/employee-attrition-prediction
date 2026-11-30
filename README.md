# Employee Attrition Prediction

## Overview

This project uses machine learning to predict whether an employee is likely to leave an organization based on various factors such as age, job role, income, work experience, job satisfaction, and overtime.

The objective is to explore employee data, identify important features associated with attrition, and compare different classification algorithms to find a suitable predictive model.

## Dataset

- Total records: 1,470 employees
- Total original features: 35
- Target variable: `Attrition`
- Target classes: Yes / No
- Missing values: None
- Duplicate records: None

The dataset contains both numerical and categorical employee information.

## Project Workflow

1. **Exploratory Data Analysis (EDA)**
   - Dataset structure and statistical summaries
   - Missing values and duplicate checks
   - Target class distribution
   - Numerical and categorical data visualization

2. **Data Preprocessing**
   - Removal of constant and identifier columns
   - Separation of features and target
   - Stratified train-validation-test split (70:15:15)

3. **Feature Encoding**
   - Binary encoding
   - Ordinal encoding
   - One-hot encoding

4. **Feature Scaling**
   - StandardScaler

5. **Feature Selection**
   - Correlation analysis
   - Selection of nine relevant features

6. **Handling Class Imbalance**
   - Synthetic Minority Oversampling Technique (SMOTE)
   - Applied only to the training data

7. **Model Building and Evaluation**
   - Logistic Regression
   - K-Nearest Neighbors (KNN)
   - Decision Tree Classifier

8. **Model Comparison**
   - Accuracy
   - Precision
   - Recall
   - F1-score
   - ROC-AUC

## Model Comparison

| Model | Validation Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.673 | 0.287 | 0.714 | 0.410 | 0.717 |
| KNN (k=21) | 0.700 | 0.293 | 0.629 | 0.400 | 0.737 |
| Decision Tree (depth=5) | 0.705 | 0.279 | 0.543 | 0.369 | 0.629 |

## Final Model

Logistic Regression was selected based on its highest validation recall and F1-score.

Since identifying employees who are likely to leave is important, recall was given particular importance during model selection.

### Final Test Results

| Metric | Score |
|---|---:|
| Accuracy | 0.679 |
| Precision | 0.303 |
| Recall | 0.750 |
| F1-score | 0.432 |
| ROC-AUC | 0.753 |

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- Google Colab

## How to Run

1. Clone this repository.
2. Install the required libraries.
3. Open the notebook using Google Colab or Jupyter Notebook.
4. Update the dataset path to your local dataset location.
5. Run the notebook cells sequentially.

### Install Dependencies

```bash
pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn
```

## Conclusion

The project demonstrates an end-to-end machine learning workflow for employee attrition prediction.

Among the three evaluated models, Logistic Regression achieved the highest validation recall (71.4%) and F1-score (41.0%). On the final test set, it achieved a recall of 75%.

The results highlight the importance of evaluating classification models using multiple metrics, particularly when working with imbalanced datasets.

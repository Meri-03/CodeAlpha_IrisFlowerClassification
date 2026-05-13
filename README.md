# Iris Flower Classification — CodeAlpha Internship Task 1

## Overview
A machine learning project that classifies Iris flower species 
(Setosa, Versicolor, Virginica) based on sepal and petal measurements.
Built as part of the CodeAlpha Data Science Internship.

** Meron Ashenafi | ID: CA/DF1/59837
---

##  Project Structure
CodeAlpha_IrisFlowerClassification/
├── iris_classification.py
├── README.md
└── outputs/
    ├── eda_plots.png
    ├── model_comparison.png
    ├── confusion_matrix.png
    └── feature_importance.png

---

## Tech Stack
- Python 3.x
- Pandas, NumPy
- Scikit-learn
- Matplotlib, Seaborn

---

##  Dataset
- Source: Scikit-learn built-in Iris dataset
- 150 samples | 4 features | 3 classes | 0 missing values
- Perfectly balanced: 50 samples per class

---

## Models Trained
| Model               | CV Accuracy | Test Accuracy |
|---------------------|-------------|---------------|
| SVM (RBF)           | 96.67%      | 96.67%   |
| Logistic Regression | 95.83%      | 93.33%        |
| KNN                 | 96.67%      | 93.33%        |
| Decision Tree       | 94.17%      | 93.33%        |
| Random Forest       | 95.00%      | 90.00%        |

 Best Model: SVM with RBF Kernel — 96.67% Test Accuracy

---

##  Key Findings
- Petal length and width are the most important features
- Setosa is perfectly separable from other species
- Versicolor and Virginica show slight overlap in feature space
- SVM handles non-linear boundaries best for this dataset

---

##  How to Run
pip install numpy pandas matplotlib seaborn scikit-learn
python iris_classification.py

---

## Output Visualizations
| EDA Plots | Model Comparison | Confusion Matrix |
|-----------|-----------------|-----------------|
| ![EDA](outputs/eda_plots.png) | ![Models](outputs/model_comparison.png) | ![CM](outputs/confusion_matrix.png) |
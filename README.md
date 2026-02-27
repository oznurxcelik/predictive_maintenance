# **Predictive Maintenance with Machine Learning: From Binary to Multiclass Classification**

---

This repository contains an academic graduation project focused on predicting machine failures and identifying spesific failure types using various Machine Learning algorithms on industrial sensor data.

The project is structured in two main phases:

1. **Phase 1 (Binary Classification):** Predicting whether a machine will fail or not based on continuous sensor readings.

2. **Phase 2 (Multiclass Classification):** Identifying the spesific root cause of the failure (e.g., Heat Dissipation, Overstrain) when a defect occurs.

---

**Dataset**

The dataset used in this project is the **Machine Predictive Maintenance Classification** dataset, sourced from Kaggle. 
(https://www.kaggle.com/datasets/shivamb/machine-predictive-maintenance-classification/data)
It consists of 10,000 data points containing various industrial sensor recordings designed to simulate real-world manufacturing and predictive maintenance scenarios.

## **Models Implemented** 

Across both phases, the following Machine Learning architectures are utilized, optimized via GridSearchCV, and compared:

* **SVC (Support Vector Classifier):** Utilizes the RBF kernel to find the optimal hyperplane for seperating failure and non-failure states in a high-dimensional space.
* **Random Forest:** An ensemble learning method that constructs multiple decision trees to improve predictive accuracy and control over-fitting.
* **XGBoost (Extreme Gradient Boosting):** An advanced, highly efficient gradient boosting algorithm utilized for its speed and native ability to handle complex class imbalances.

---

### **Phase 1: Binary Classification (Failure Detection)**
This phase serves as the foundation of the project, establishing the core data preprocessing and anomaly detection logic to predict general machine breakdowns.

* **Features Used:** `Air Temperature`, `Process Temperature`, `Rotational Speed`, `Torque`, `Tool Wear`
* **Target Variable:** `Target` (0: No Failure, 1: Failure)

**Preprocessing & Statistical Evaluation** 
- **Preprocessing:** Inconsistent data points were corrected, and outliers were handled using the IQR (Interquartile Range) method. Features were standardized using `StandardScaler`.
- **Evaluation Metrics:** Evaluated using `Accuracy`, `F1-Score`, `Confusion Matrix` and `ROC-AUC`.
- **Statistical Testing:** 10-Fold Cross-Validation was performed. The Shapiro-Wilk test was applied for normality, followed by the non-paramedic Friedman Test (p<0.05) to prove the statistical significance of the performance differences between the three models.

---

### **Phase 2: Multiclass Classification (Failure Type Diagnosis)**
This phase scales the complexity by filtering only the defective data points from the dataset to classify the exact nature of the machinery failure.

- **Target Variable:** `Failure Type` (e.g., Heat Dissipation Failure, Power Failure, Tool Wear Failure)

**Advanced Handling & Statistical Evaluation**
- **Feature Engineering:** The categorical target variables were converted to numeric arrays using `LabelEncoder`.
- **Handling Imbalance:** Applied `compute_sample_weight` spesifically for the XGBoosr algorithm to assign sample-spesific weights, maximizing minority class prediction accuracy.
- **Evaluation Metrics:** `Accuracy`, `Macro F1-Score` and `Weighted F1-Score`.
- **Statistical Testing:** Following 10-Fold CV, the Shapiro-Wilk test confirmed normal distribution (p>0.05). Consequently, **Repeated Measures ANOVA** was utilized to validate the significance of the models' macro F1-score differences.

---

## **Installation & Usage**

**1. Clone the repository:**

```bash
git clone https://github.com/oznurxcelik/predictive_maintenance.git
cd predictive_maintenance
```

**2. Install dependencies:**
Ensure you have Python installed, then install the required libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost scipy statsmodels
```

**3. Run the analysis:**
Ensure your dataset file `(predictive_maintenance.csv)` is placed in the root directory.

- To run the Phase 1 Binary Classification Experiment:
Launch Jupyter Notebook and open:

```bash
binary_classification.ipynb
```

-To run the Phase 2 Multiclass Classification Experiment:
Launch Jupyter Notebook and open:

```bash
multiclass_classification.ipynb
```

---

## Visualizations
The notebooks automatically generate performance plots and statistical summaries. (Below are placeholder examples from the Project outputs):

* **Dataset Overview**

*Distribution of Failures:*
![Distribution of Failures](pie_chart.png)

*Distribution of Causes of Machine Failures:*
![Distribution of Causes](pie_chart2.png)


* **Phase 1: Binary Classification Results**

*Model Performance Comparison*
![Binary Performance Comparison](binary_model_comparison.png)

*F1-Scores Comparison:*
![Binary F1-Scores](binary_f1scores.png)


* **Phase 2: Multiclass Classification Results**

*Model Performance Comparison*
![Multiclass Performance Comparison](multiclass_model_comparison.png)

*F1-Scores Comparison:*
![Multiclass F1-Scores](multiclass_f1scores.png)

---

## **License**
**All rights reserved.**
This project was developed as an academic school project. It is shared for educational purposes.



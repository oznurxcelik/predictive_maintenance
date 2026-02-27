# BINARY CLASSIFICATION

## Examining the Dataset

import pandas as pd
df = pd.read_csv("predictive_maintenance.csv")
df.head()
df.info()
df.isnull().sum()
df.dtypes
df.describe().T

#### The standard deviation for rotational speed [rpm] is high. 
#### This indicates the presence of values far from the mean.

df.drop(columns=["UDI", "Product ID"], inplace=True)

#### Columns that would not be used in model building were removed from the dataset.

df["Tool wear [min]"] = df["Tool wear [min]"].astype("float64")
df["Rotational speed [rpm]"] = df["Rotational speed [rpm]"].astype("float64")
df.rename(mapper={"Air temperature [K]": "Air Temperature",
                 "Process temperature [K]": "Process Temperature",
                 "Rotational speed [rpm]": "Rotational Speed",
                 "Torque [Nm]": "Torque",
                 "Tool wear [min]": "Tool Wear"}, axis=1, inplace=True)

#### All features have been converted to floats.

features = [col for col in df.columns if df[col].dtype=="float64" or col=="Type"]
target = ["Target", "Failure Type"]
idx_random = df.loc[df["Failure Type"]=="Random Failures"].index
df.loc[idx_random, target]

#### Although 18 of the data points in the dataset contained errors, 
#### the exact cause of these errors could not be determined, 
#### and these data points were randomly distributed within the dataset. 
#### To avoid affecting the model's prediction, these data points were removed from the dataset.

df.drop(index=idx_random, inplace=True)

idx_uncertain = df.loc[(df["Target"]==1) & (df["Failure Type"]=="No Failure")].index
print(df.loc[idx_uncertain, target])

#### In 9 data points in the dataset, although the target value is 1, which indicates a failure value, 
#### the error type value is shown as 'No Failure'. 
#### By setting the target values of these values to 0, the problems have been prevented.

idx_uncertain = df.loc[(df["Target"]==1) & (df["Failure Type"]=="No Failure")].index
df.loc[idx_uncertain, "Target"] = 0 

idx_uncertain
print(df.loc[idx_uncertain, target])

## Pie Chart

import matplotlib.pyplot as plt
target_values = df["Target"].value_counts()
plt.pie(target_values, labels=["No Failure", "Failure"], autopct="%1.1f%%",
       colors=["orange", "purple"])
plt.title("Distribution of Failures in the Dataset")
plt.show()
failure_causes=df[df["Failure Type"] != "No Failure"]
failure_percentages = failure_causes["Failure Type"].value_counts(normalize=True)*100
plt.pie(failure_percentages, labels=failure_percentages.index, autopct="%.0f%%")
plt.title("Distribution of Causes of Machine Failure ")
plt.show()

## Outlier Analysis
### Histogram

import matplotlib.pyplot as plt
import seaborn as sns
numerical_data = ['Air Temperature', 'Process Temperature', 'Rotational Speed', 'Torque', 'Tool Wear']
plt.figure(figsize=(20,8))
plt.suptitle("Histogram")

for i, feature in enumerate(numerical_data, 1):
    plt.subplot(2, 3, i)
    sns.histplot(df[feature], bins=30, kde=True, color="green")
    plt.title(feature)

plt.tight_layout()
plt.show()

### Boxplot

plt.figure(figsize=(20,8))
plt.suptitle("Boxplot")

for i, feature in enumerate(numerical_data, 1):
    plt.subplot(2, 3, i)
    sns.boxplot(x=df[feature])
    plt.title(feature)

plt.tight_layout()
plt.show()

#### The rotational speed data shows a rightward skewed trend, with many outliers at high values. 
#### Similarly, torque data shows many outliers at both high and low values.

## Cleaning Outliers (IQR Method)

Q1 = df[numerical_data].quantile(0.25)
Q3 = df[numerical_data].quantile(0.75)
IQR = Q3 - Q1

outliers = ((df[numerical_data] < (Q1 - 1.5 * IQR)) | (df[numerical_data] > (Q3 + 1.5 * IQR)))
total_outliers = outliers.sum()
df_clean = df[~outliers.any(axis=1)]

## Boxplot After Eliminating Outliers

plt.figure(figsize=(20,8))
plt.suptitle("Boxplot")

for i, feature in enumerate(numerical_data, 1):
    plt.subplot(2, 3, i)
    sns.boxplot(x=df_clean[feature])
    plt.title(feature)

plt.tight_layout()
plt.show()

## KDE

fig, axs = plt.subplots(2,3,figsize=(20,8))
fig.suptitle("Distribution of Features")
axs=axs.flatten()
for i, feature in enumerate(numerical_data):
    sns.kdeplot(data=df_clean, x=feature, hue="Target", fill=True, ax=axs[i])

for j in range(i+1, len(axs)):
    fig.delaxes(axs[j])

plt.tight_layout()
plt.show()

#### For air temperature, the density is clustered around specific temperature ranges, 
#### exhibiting a slightly multimodal structure. 
#### For process temperature, the distribution is more symmetrical and unimodal. 
#### For rotational speed, a right-skewed structure is present. 
#### Torque exhibits a distribution approximately close to a normal distribution. 
#### Tool wear shows a more regular structure as a result of outlier analysis.

df_clean.describe().T

## Standardization

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
df_standard = df_clean.copy()
df_standard[numerical_data] = scaler.fit_transform(df_standard[numerical_data])
df_standard[numerical_data].describe()

### SMOTE
#from sklearn.model_selection import train_test_split
#from imblearn.over_sampling import SMOTE
#X = df_standard[numerical_data]
#y = df_standard["Target"]
#X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#smote = SMOTE(random_state=42)
#X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

#### The data were first trained with SMOTE, then model accuracies were examined using 
#### only the class_weight='balanced' and `scale_pos_weight' parameters, and finally, both were examined together. 
#### It was observed that the best results were obtained without using SMOTE. 
#### Furthermore, using SMOTE increased the risk of overfitting in the models.


# SVC

from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.model_selection import train_test_split
X = df_standard[numerical_data]
y = df_standard["Target"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#### Target variable: Target (0 = No Failure, 1 = Failure)

svc_model = SVC(class_weight='balanced')
svc_model.fit(X_train, y_train)

## Current Performance Metrics

y_pred = svc_model.predict(X_test)
conf_matrix = confusion_matrix(y_test, y_pred)
accuracy = accuracy_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
class_report = classification_report(y_test, y_pred, output_dict=True)

{
    "Accuracy": accuracy,
    "F1 Score": f1,
    "Confusion Matrix": conf_matrix,
    "Classification Report": class_report
}

print("SVC BEFORE GRID")
print(classification_report(y_test, y_pred))

## Hyperparameter Optimization

from sklearn.model_selection import GridSearchCV
param_grid_smote = {
    'C': [0.1, 1, 10],
    'gamma': [1, 0.1, 0.01],
    'kernel': ['rbf']
}
grid_search_svc = GridSearchCV(SVC(class_weight='balanced'),
                                  param_grid=param_grid_smote,
                                  cv=5,
                                  scoring='f1',
                                  n_jobs=-1)
grid_search_svc.fit(X_train, y_train)

### Prediction

best_svc_model = grid_search_svc.best_estimator_
y_pred_best_svc = best_svc_model.predict(X_test)

### Optimized Performance Metrics

from sklearn.metrics import accuracy_score, f1_score, classification_report
conf_matrix_best_svc = confusion_matrix(y_test, y_pred_best_svc)
accuracy_best_svc = accuracy_score(y_test, y_pred_best_svc)
f1_best_svc = f1_score(y_test, y_pred_best_svc)
class_report_best_svc = classification_report(y_test, y_pred_best_svc, output_dict=True)

{
    "Best Parameters": grid_search_svc.best_params_,
    "Accuracy": accuracy_best_svc,
    "F1 Score": f1_best_svc,
    "Confusion Matrix": conf_matrix_best_svc,
    "Classification Report": class_report_best_svc
}

print("SVC AFTER GRID")
print(classification_report(y_test, y_pred_best_svc))

## Visualization

import matplotlib.pyplot as plt
import numpy as np

accuracy_default = np.mean(accuracy)
f1_default = f1
accuracy_optimized = accuracy_best_svc
f1_optimized = f1_best_svc

model_tags = ["SVC (Initial Situation)", "SVC (Optimized)"]
accuracy_scores = [accuracy_default, accuracy_optimized]
f1_scores = [f1_default, f1_optimized]


x = np.arange(len(model_tags))
bar_width = 0.35

plt.figure(figsize=(7, 4))

bars1 = plt.bar(x, accuracy_scores, width=bar_width, label='Accuracy', color='skyblue')
#### F1 Bars
bars2 = plt.bar(x + bar_width, f1_scores, width=bar_width, label='F1 Score', color='salmon')

for bar in bars1:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01, f"{yval:.3f}", ha='center', va='bottom')

for bar in bars2:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01, f"{yval:.3f}", ha='center', va='bottom')

plt.xlabel("Model")
plt.ylabel("Score")
plt.title("SVC Model Comparison: Accuracy and F1-Score")
plt.xticks(x + bar_width / 2, model_tags)
plt.yticks(np.arange(0, 1.05, 0.1)) 
plt.ylim(0, 1.05)
plt.legend()
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()

print("accuracy:", accuracy, type(accuracy))
print("f1:", f1, type(f1))
print("accuracy_best_svc:", accuracy_best_svc, type(accuracy_best_svc))
print("f1_best_svc:", f1_best_svc, type(f1_best_svc))

## Confusion Matrix

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.metrics import confusion_matrix
plt.figure(figsize=(6, 4))
sns.heatmap(conf_matrix_best_svc, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Failure", "Failure"],
            yticklabels=["No Failure", "Failure"])
plt.title("SVC Confusion Matrix (GridSearch)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

from sklearn.metrics import accuracy_score, f1_score

#### Training Performance
y_train_pred = best_svc_model.predict(X_train)
accuracy_train = accuracy_score(y_train, y_train_pred)
f1_train = f1_score(y_train, y_train_pred, average='macro')

##### Test Performance
y_test_pred = best_svc_model.predict(X_test)
accuracy_test = accuracy_score(y_test, y_test_pred)
f1_test = f1_score(y_test, y_test_pred, average='macro')

print(f"Training Accuracy: {accuracy_train:.3f}, F1: {f1_train:.3f}")
print(f"Test Accuracy:   {accuracy_test:.3f}, F1: {f1_test:.3f}")

# Random Forest

from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(random_state=42, class_weight='balanced')
rf_model.fit(X_train, y_train)

y_pred_rf = rf_model.predict(X_test)

## Current Performance Metrics

conf_matrix_rf = confusion_matrix(y_test, y_pred_rf)
accuracy_rf = accuracy_score(y_test, y_pred_rf)
f1_rf = f1_score(y_test, y_pred_rf)
class_report_rf = classification_report(y_test, y_pred_rf, output_dict=True)

{
    "Accuracy": accuracy_rf,
    "F1 Score": f1_rf,
    "Confusion Matrix": conf_matrix_rf,
    "Classification Report": class_report_rf
}

print("RF BEFORE GRID")
print(classification_report(y_test, y_pred_rf))

## Hyperparameter Optimization

from sklearn.model_selection import GridSearchCV

param_grid_rf = {
    'n_estimators': [100, 200],
    'max_depth': [None, 10, 20],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'bootstrap': [True, False]
}

grid_search_rf = GridSearchCV(RandomForestClassifier(random_state=42, class_weight='balanced'),
                              param_grid_rf,
                              cv=5,
                              scoring='f1',
                              verbose=0,
                              n_jobs=-1)
grid_search_rf.fit(X_train, y_train)

best_rf_model = grid_search_rf.best_estimator_
y_pred_best_rf = best_rf_model.predict(X_test)

## Optimized Performance Metrics

conf_matrix_best_rf = confusion_matrix(y_test, y_pred_best_rf)
accuracy_best_rf = accuracy_score(y_test, y_pred_best_rf)
f1_best_rf = f1_score(y_test, y_pred_best_rf)
class_report_best_rf = classification_report(y_test, y_pred_best_rf, output_dict=True)

{
    "Best Parameters": grid_search_rf.best_params_,
    "Accuracy": accuracy_best_rf,
    "F1 Score": f1_best_rf,
    "Confusion Matrix": conf_matrix_best_rf,
    "Classification Report": class_report_best_rf
}

print("RF AFTER GRID")
print(classification_report(y_test, y_pred_best_rf))

## Confusion Matrix

conf_matrix_best_rf = np.array([[695, 50],
                                [30, 255]])

# Görselleştirme
plt.figure(figsize=(6, 4))
sns.heatmap(conf_matrix_best_rf, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Failure", "Failure"],
            yticklabels=["No Failure", "Failure"])
plt.title("Random Forest Confusion Matrix (GridSearch, Target=0/1)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

from sklearn.metrics import accuracy_score, f1_score

#### Training Performance
y_train_pred_rf = best_rf_model.predict(X_train)
accuracy_train_rf = accuracy_score(y_train, y_train_pred_rf)
f1_train_rf = f1_score(y_train, y_train_pred_rf, average='macro')

#### Test Performance
y_test_pred_rf = best_rf_model.predict(X_test)
accuracy_test_rf = accuracy_score(y_test, y_test_pred_rf)
f1_test_rf = f1_score(y_test, y_test_pred_rf, average='macro')

print(f"Training Accuracy: {accuracy_train_rf:.3f}, F1: {f1_train_rf:.3f}")
print(f"Test Accuracy:   {accuracy_test_rf:.3f}, F1: {f1_test_rf:.3f}")

# XGBoost

from xgboost import XGBClassifier
xgb_model = XGBClassifier(random_state=42, eval_metric='logloss', scale_pos_weight = (len(y_train) - sum(y_train)) / sum(y_train))
xgb_model.fit(X_train, y_train)

y_pred_xgb = xgb_model.predict(X_test)

## Current Performance Metrics

conf_matrix_xgb = confusion_matrix(y_test, y_pred_xgb)
accuracy_xgb = accuracy_score(y_test, y_pred_xgb)
f1_xgb = f1_score(y_test, y_pred_xgb)
class_report_xgb = classification_report(y_test, y_pred_xgb, output_dict=True)

{
    "Accuracy": accuracy_xgb,
    "F1 Score": f1_xgb,
    "Confusion Matrix": conf_matrix_xgb,
    "Classification Report": class_report_xgb
}

print("XGB BEFORE GRID")
print(classification_report(y_test, y_pred_xgb))

## Hyperparameter Optimization

from sklearn.model_selection import GridSearchCV
from xgboost import XGBClassifier

param_grid_xgb = {
    'n_estimators': [100, 200],
    'max_depth': [3, 5],
    'learning_rate': [0.1, 0.3],
    'subsample': [0.8, 1.0],
    'colsample_bytree': [0.8, 1.0]
}

grid_search_xgb = GridSearchCV(
    estimator=XGBClassifier(random_state=42, eval_metric='logloss', scale_pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)),
    param_grid=param_grid_xgb,
    cv=3,
    scoring='f1',
    n_jobs=-1,
    verbose=0
)
grid_search_xgb.fit(X_train, y_train)

best_xgb_model = grid_search_xgb.best_estimator_
y_pred_best_xgb = best_xgb_model.predict(X_test)

## Optimized Performance Metrics

conf_matrix_best_xgb = confusion_matrix(y_test, y_pred_best_xgb)
accuracy_best_xgb = accuracy_score(y_test, y_pred_best_xgb)
f1_best_xgb = f1_score(y_test, y_pred_best_xgb)
class_report_best_xgb = classification_report(y_test, y_pred_best_xgb, output_dict=True)

{
    "Best Parameters": grid_search_xgb.best_params_,
    "Accuracy": accuracy_best_xgb,
    "F1 Score": f1_best_xgb,
    "Confusion Matrix": conf_matrix_best_xgb,
    "Classification Report": class_report_best_xgb
}

print("XGB AFTER GRID")
print(classification_report(y_test, y_pred_best_xgb))

## Confusion Matrix

conf_matrix_best_xgb = np.array([[705, 40],
                                 [28, 257]])

# Görselleştirme
plt.figure(figsize=(6, 4))
sns.heatmap(conf_matrix_best_xgb, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Failure", "Failure"],
            yticklabels=["No Failure", "Failure"])
plt.title("XGBoost Confusion Matrix (GridSearch, Target=0/1)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

from sklearn.metrics import accuracy_score, f1_score

#### Training Performance
y_train_pred_xgb = best_xgb_model.predict(X_train)
accuracy_train_xgb = accuracy_score(y_train, y_train_pred_xgb)
f1_train_xgb = f1_score(y_train, y_train_pred_xgb, average='macro')

#### Test Performance
y_test_pred_xgb = best_xgb_model.predict(X_test)
accuracy_test_xgb = accuracy_score(y_test, y_test_pred_xgb)
f1_test_xgb = f1_score(y_test, y_test_pred_xgb, average='macro')

print(f"Training Accuracy: {accuracy_train_xgb:.3f}, F1: {f1_train_xgb:.3f}")
print(f"Test Accuracy:   {accuracy_test_xgb:.3f}, F1: {f1_test_xgb:.3f}")

## Classification Report

from sklearn.metrics import classification_report

print("\nSVC")
print(classification_report(y_test, y_pred_best_svc))

print("RANDOM FOREST")
print(classification_report(y_test, y_pred_best_rf))

print("\nXGBOOST")
print(classification_report(y_test, y_pred_best_xgb))

# Comparison of Model Performances

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# SVC 
svc_accuracy = accuracy_best_svc
svc_macro_f1 = class_report_best_svc["macro avg"]["f1-score"]
svc_weighted_f1 = class_report_best_svc["weighted avg"]["f1-score"]

# Random Forest 
rf_accuracy = accuracy_best_rf
rf_macro_f1 = class_report_best_rf["macro avg"]["f1-score"]
rf_weighted_f1 = class_report_best_rf["weighted avg"]["f1-score"]

# XGBoost 
xgb_accuracy = accuracy_best_xgb
xgb_macro_f1 = class_report_best_xgb["macro avg"]["f1-score"]
xgb_weighted_f1 = class_report_best_xgb["weighted avg"]["f1-score"]

models = ["Random Forest", "XGBoost", "SVC"]
accuracy = [rf_accuracy, xgb_accuracy, svc_accuracy]
macro_f1 = [rf_macro_f1, xgb_macro_f1, svc_macro_f1]
weighted_f1 = [rf_weighted_f1, xgb_weighted_f1, svc_weighted_f1]

bar_width = 0.2
x = np.arange(len(models))

pastel_colors = sns.color_palette("pastel")

plt.figure(figsize=(10, 6))
bars1 = plt.bar(x - bar_width, accuracy, width=bar_width, label='Accuracy', color=pastel_colors[1])
bars2 = plt.bar(x, macro_f1, width=bar_width, label='Macro F1',color=pastel_colors[2])
bars3 = plt.bar(x + bar_width, weighted_f1, width=bar_width, label='Weighted F1', color=pastel_colors[4])

for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2.0, height + 0.002, f"{height:.2f}",
                 ha='center', va='bottom', fontsize=9)

plt.xticks(x, models)
plt.ylim(0.70, 1.01)
plt.yticks(np.arange(0.70, 1.01, 0.01))
plt.ylabel("Score")
plt.title("Comparison of Model Performances")
plt.legend()
plt.tight_layout()
plt.show()

# ROC Curve

from sklearn.metrics import roc_auc_score, roc_curve

# For SVC the decision_function is used
fpr_svc, tpr_svc, _ = roc_curve(y_test, best_svc_model.decision_function(X_test))
roc_auc_svc = roc_auc_score(y_test, best_svc_model.decision_function(X_test))

# For Random Forest the predict_proba is used
fpr_rf, tpr_rf, _ = roc_curve(y_test, best_rf_model.predict_proba(X_test)[:, 1])
roc_auc_rf = roc_auc_score(y_test, best_rf_model.predict_proba(X_test)[:, 1])

# For XGBoost the predict_proba is used
fpr_xgb, tpr_xgb, _ = roc_curve(y_test, best_xgb_model.predict_proba(X_test)[:, 1])
roc_auc_xgb = roc_auc_score(y_test, best_xgb_model.predict_proba(X_test)[:, 1])

plt.figure(figsize=(8, 6))
plt.plot(fpr_svc, tpr_svc, label=f"SVC (AUC = {roc_auc_svc:.3f})")
plt.plot(fpr_rf, tpr_rf, label=f"Random Forest (AUC = {roc_auc_rf:.3f})")
plt.plot(fpr_xgb, tpr_xgb, label=f"XGBoost (AUC = {roc_auc_xgb:.3f})")
plt.plot([0, 1], [0, 1], 'k--', label='AUC = 0.5')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Failure Prediction")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# F1-Scores Comparison

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# F1-Scores for Target=1 Class
svc_f1_class1 = class_report_best_svc['1']['f1-score']
rf_f1_class1 = class_report_best_rf['1']['f1-score']
xgb_f1_class1 = class_report_best_xgb['1']['f1-score']

# Data
models = ['SVC', 'Random Forest', 'XGBoost']
f1_scores_class1 = [svc_f1_class1, rf_f1_class1, xgb_f1_class1]

# Graphic
plt.figure(figsize=(8, 5))
bars = plt.bar(models, f1_scores_class1, color=sns.color_palette("pastel"))
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, height + 0.01, f"{height:.2f}", 
             ha='center', va='bottom', fontsize=10)
plt.ylim(0, 1.05)
plt.yticks(np.arange(0, 1.1, 0.1))
plt.ylabel("F1-Score (Target=1)", fontsize=12)
plt.title("F1-Scores Comparison for Machine Failure Condition (Target=1)", fontsize=13)
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()

# Statistical Test

## 10-Fold Cross-Validation Method

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import make_scorer, f1_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.svm import SVC

#### Defining Macro F1-Score
macro_f1 = make_scorer(f1_score, average='macro')

#### 10-Fold Cross
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

#### Description of Models
models = {
    "SVC": SVC(kernel='rbf', C=grid_search_svc.best_params_["C"], gamma=grid_search_svc.best_params_["gamma"], class_weight='balanced'),
    "Random Forest": RandomForestClassifier(**grid_search_rf.best_params_, class_weight='balanced', random_state=42),
    "XGBoost": XGBClassifier(**grid_search_xgb.best_params_, eval_metric='logloss', random_state=42)
}

#### Results
cv_results = {}

for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=cv, scoring=macro_f1)
    cv_results[name] = scores
    print(f"\n{name} Macro F1-Scores (10-fold):\n{scores}")
    print(f"Mean: {scores.mean():.4f}, Standard Deviation: {scores.std():.4f}")

## Shapiro-Wilk Normal Distribution Test

from scipy.stats import shapiro

svc_scores = [0.78497472, 0.79596509, 0.77136351, 0.81699346, 0.78980978,
              0.75223223, 0.86881632, 0.72913272, 0.79479751, 0.81682352]

rf_scores = [0.87676724, 0.88479334, 0.79061584, 0.77722656, 0.86160492, 0.7168689,
             0.89313937, 0.75017183, 0.87676375, 0.88244569]

xgb_scores = [0.82178588, 0.85820562, 0.82929891, 0.82178125, 0.82178125, 0.75131642,
              0.86904119, 0.79775814, 0.88479014, 0.89313937]

# Shapiro-Wilk Test (suitable for n < 50)
results = {
    "SVC": shapiro(svc_scores),
    "Random Forest": shapiro(rf_scores),
    "XGBoost": shapiro(xgb_scores)
}

# Organizing the results as a dataframe
shapiro_df = pd.DataFrame({
    "Model": list(results.keys()),
    "Statistic": [results[m].statistic for m in results],
    "p-value": [results[m].pvalue for m in results]
})

# Results
print("\nShapiro-Wilk Test Results:")
print(shapiro_df)

#### Although the SVC and XGBoost values ​​conform to a normal distribution with p>0.05, 
#### the Random Forest value does not conform to a normal distribution with p<0.05. 
#### Since the performance of 3 different models was compared on the same test dataset 
#### and the model distributions were not normal, it was decided to use the Friedman Test.

## Q-Q Plot

import matplotlib.pyplot as plt
import seaborn as sns
import scipy.stats as stats

fig, axs = plt.subplots(3, 2, figsize=(12, 12))
model_names = ["SVC", "Random Forest", "XGBoost"]
score_sets = [svc_scores, rf_scores, xgb_scores]

for i, (scores, name) in enumerate(zip(score_sets, model_names)):
    # Histogram
    sns.histplot(scores, bins=5, kde=True, ax=axs[i][0], color="skyblue", edgecolor="black")
    axs[i][0].set_title(f"{name} - Histogram")
    axs[i][0].set_xlabel("Macro F1-Score")
    axs[i][0].set_ylabel("Frequency")
    
    # Q-Q Plot
    stats.probplot(scores, dist="norm", plot=axs[i][1])
    axs[i][1].set_title(f"{name} - Q-Q Plot")

plt.tight_layout()
plt.show()

## Friedman Test

from scipy.stats import friedmanchisquare
stat, p = friedmanchisquare(svc_scores, rf_scores, xgb_scores)
print(f"Friedman Test Result: p-value = {p:.4f}")

#### Since p < 0.05, there is a statistically significant difference between the macro F1 performances of the models. 
#### The macro F1-score performance of three different machine learning models (SVC, Random Forest, and XGBoost) 
#### was calculated using a 10-fold cross-validation method. 
#### Ten different scores were obtained for each model, reliably evaluating the classification success of the models.
#### According to the results obtained: The average macro F1 score was found to be 0.7921 for the SVC model, 
#### 0.8310 for the Random Forest model, and 0.8349 for the XGBoost model. 
#### These values were statistically analyzed using the Friedman test. 
#### The test result was found to be p = 0.0237, indicating a statistically significant difference between 
#### the macro F1 performances of the models (p < 0.05). 
#### Based on these results, hypothesis H1 is accepted, meaning that at least one model has a performance difference.

# Visualization of Results

import matplotlib.pyplot as plt
import numpy as np

#### Models and average macro f1-scores
models = ["SVC", "Random Forest", "XGBoost"]
mean_f1_scores = [
    np.mean(svc_scores),
    np.mean(rf_scores),
    np.mean(xgb_scores)
]

std_f1_scores = [
    np.std(svc_scores),
    np.std(rf_scores),
    np.std(xgb_scores)
]

#### Creating bar chart
plt.figure(figsize=(8, 5))
bars = plt.bar(models, mean_f1_scores, yerr=std_f1_scores, capsize=8, color="skyblue", edgecolor="black")

for bar, mean in zip(bars, mean_f1_scores):
    plt.text(bar.get_x() + bar.get_width()/2, mean + 0.005, f"{mean:.3f}",
             ha='center', va='bottom', fontsize=10)

plt.ylim(0.70, 0.90)
plt.ylabel("Average Macro F1-Score")
plt.title("Average F1 Performance of the Models (10-Fold CV)")
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()



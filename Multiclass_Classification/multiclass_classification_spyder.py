# Predicting the Machine Failure Class
# Multiclass Classification

import pandas as pd
df = pd.read_csv("predictive_maintenance.csv")
df.drop(columns=["UDI", "Product ID"], inplace=True)
df["Tool wear [min]"] = df["Tool wear [min]"].astype("float64")
df["Rotational speed [rpm]"] = df["Rotational speed [rpm]"].astype("float64")
df.rename(mapper={"Air temperature [K]": "Air Temperature",
                 "Process temperature [K]": "Process Temperature",
                 "Rotational speed [rpm]": "Rotational Speed",
                 "Torque [Nm]": "Torque",
                 "Tool wear [min]": "Tool Wear"}, axis=1, inplace=True)
features = [col for col in df.columns if df[col].dtype=="float64" or col=="Type"]
target = ["Target", "Failure Type"]
idx_random = df.loc[df["Failure Type"]=="Random Failures"].index
df.loc[idx_random, target]
df.drop(index=idx_random, inplace=True)
idx_uncertain = df.loc[(df["Target"]==1) & (df["Failure Type"]=="No Failure")].index
print(df.loc[idx_uncertain, target])
idx_uncertain = df.loc[(df["Target"]==1) & (df["Failure Type"]=="No Failure")].index
df.loc[idx_uncertain, "Target"] = 0 
idx_uncertain
print(df.loc[idx_uncertain, target])
numerical_data = ['Air Temperature', 'Process Temperature', 'Rotational Speed', 'Torque', 'Tool Wear']
Q1 = df[numerical_data].quantile(0.25)
Q3 = df[numerical_data].quantile(0.75)
IQR = Q3 - Q1
outliers = ((df[numerical_data] < (Q1 - 1.5 * IQR)) | (df[numerical_data] > (Q3 + 1.5 * IQR)))
total_outliers = outliers.sum()
df_clean = df[~outliers.any(axis=1)]
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
df_standard = df_clean.copy()
df_standard[numerical_data] = scaler.fit_transform(df_standard[numerical_data])
df_standard[numerical_data].describe()
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

#### The data preprocessing steps up to this point are identical to the previous section.

df_failures = df_standard[df_standard["Failure Type"] != "No Failure"]

#### Only the faulty data was used.

# SVC

from sklearn.svm import SVC
X_type = df_failures[numerical_data]
y_type = df_failures["Failure Type"]
X_train_type, X_test_type, y_train_type, y_test_type = train_test_split(X_type, y_type, test_size=0.2, random_state=42)

## Hyperparameter Optimization

from sklearn.model_selection import GridSearchCV

param_grid_svc = {
    'C': [0.01, 0.1, 1, 10, 100],
    'gamma': [0.001, 0.01, 0.1, 1],
    'kernel': ['rbf']
}

grid_search_svc_type = GridSearchCV(SVC(class_weight='balanced'), 
                                    param_grid_svc, 
                                    cv=3, 
                                    scoring='f1_macro', 
                                    n_jobs=-1, 
                                    verbose=0)
grid_search_svc_type.fit(X_train_type, y_train_type)


best_svc_type = grid_search_svc_type.best_estimator_
y_pred_best_type = best_svc_type.predict(X_test_type)
conf_matrix_best_svc = confusion_matrix(y_test_type, y_pred_best_type)
accuracy_best_svc= accuracy_score(y_test_type, y_pred_best_type)
class_report_best_svc = classification_report(y_test_type, y_pred_best_type, output_dict=True)

{
    "Best Parameters": grid_search_svc_type.best_params_,
    "Accuracy": accuracy_best_svc,
    "Confusion Matrix": conf_matrix_best_svc,
    "Classification Report": class_report_best_svc
}

print(classification_report(y_test_type, y_pred_best_type))

## Confusion Matrix

from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
plt.figure(figsize=(6, 4))
sns.heatmap(conf_matrix_best_svc, annot=True, fmt="d", cmap="Blues",
            xticklabels=sorted(y_test_type.unique()),
            yticklabels=sorted(y_test_type.unique()))
plt.title("SVC Confusion Matrix (GridSearch)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

## Overfitting Check

from sklearn.metrics import accuracy_score, f1_score

#### Training Performance
y_train_pred_type  = best_svc_type.predict(X_train_type)
accuracy_train_type = accuracy_score(y_train_type, y_train_pred_type)
f1_train_type = f1_score(y_train_type, y_train_pred_type, average='macro')

#### Test Performance
accuracy_test_type  = accuracy_best_svc
f1_test_type = f1_score(y_test_type, y_pred_best_type, average='macro')

print(f"Training Accuracy: {accuracy_train_type:.3f}, F1: {f1_train_type:.3f}")
print(f"Test Accuracy:   {accuracy_test_type:.3f}, F1: {f1_test_type:.3f}")

# Random Forest

from sklearn.ensemble import RandomForestClassifier
X_multi = df_failures[numerical_data]
y_multi = df_failures["Failure Type"]
X_train_m, X_test_m, y_train_m, y_test_m = train_test_split(X_multi, y_multi, test_size=0.2, random_state=42)

## Hyperparameter Optimization

param_grid_rf = {
    'n_estimators': [300, 400, 500],
    'max_depth': [10, 12, 15],
    'min_samples_split': [4, 6],
    'min_samples_leaf': [2, 3],
    'bootstrap': [True]
}
rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=42, class_weight='balanced'),
    param_grid_rf,
    cv=3,
    scoring='f1_macro',
    n_jobs=-1
)
rf_grid.fit(X_train_m, y_train_m)

best_model_rf = rf_grid.best_estimator_
y_pred = best_model_rf.predict(X_test_m)

conf_matrix_best_rf = confusion_matrix(y_test_m, y_pred)
accuracy_best_rf = accuracy_score(y_test_m, y_pred)
class_report_best_rf = classification_report(y_test_m, y_pred, output_dict=True)

{
    "Best Parameters": rf_grid.best_params_,
    "Accuracy": accuracy_best_rf,
    "Confusion Matrix": conf_matrix_best_rf,
    "Classification Report": class_report_best_rf
}

print(classification_report(y_test_m, y_pred))

## Confusion Matrix

labels = sorted(y_test_m.unique())
plt.figure(figsize=(6, 4))
sns.heatmap(conf_matrix_best_rf, annot=True, fmt="d", cmap="Blues",
            xticklabels=labels, yticklabels=labels)
plt.title("Random Forest Confusion Matrix (GridSearch)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

## Overfitting Check

#### Prediction for training data
y_train_pred_rf = best_model_rf.predict(X_train_m)
acc_train_rf = accuracy_score(y_train_m, y_train_pred_rf)
f1_train_rf = f1_score(y_train_m, y_train_pred_rf, average='macro')

#### Prediction for test data
acc_test_rf = accuracy_best_rf
f1_test_rf = class_report_best_rf["macro avg"]["f1-score"]

print(f"Training Accuracy: {acc_train_rf:.3f}, F1: {f1_train_rf:.3f}")
print(f"Test Accuracy: {acc_test_rf:.3f}, F1: {f1_test_rf:.3f}")

# XGBoost

from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
X_train_x, X_test_x, y_train_x, y_test_x = train_test_split(X_multi, y_multi, test_size=0.2, random_state=42)

#### Converting labels to numerical values
le = LabelEncoder()
y_train_encoded = le.fit_transform(y_train_x)
y_test_encoded = le.transform(y_test_x)

### Using Sample Weight

#### For the XGBoost model, the class_weight parameter will only use binary class sample_weight, 
#### and the weights generated by the class_weight parameter will be used for class weights.

from sklearn.utils.class_weight import compute_sample_weight
sample_weights = compute_sample_weight(class_weight='balanced', y=y_train_encoded)

## Hyperparameter Optimization

from sklearn.model_selection import GridSearchCV
param_grid_xgb = {
    'n_estimators': [100, 200, 300],              
    'max_depth': [3, 5, 7],                       
    'learning_rate': [0.01, 0.05, 0.1],           
    'subsample': [0.7, 0.9, 1.0],                 
    'colsample_bytree': [0.7, 0.9, 1.0],          
    'gamma': [0, 1, 5],                           
    'reg_alpha': [0, 0.1, 1],                     
    'reg_lambda': [1, 5, 10]                      
}
grid_search_xgb = GridSearchCV(
    estimator=XGBClassifier(eval_metric='mlogloss', random_state=42),
    param_grid=param_grid_xgb,
    cv=3,
    scoring='f1_macro',
    n_jobs=-1,
    verbose=1
)
grid_search_xgb.fit(X_train_x, y_train_encoded, sample_weight=sample_weights)

best_xgb_model = grid_search_xgb.best_estimator_
y_pred_best_xgb = best_xgb_model.predict(X_test_x)
y_pred_best_labels = le.inverse_transform(y_pred_best_xgb)
conf_matrix_best_xgb = confusion_matrix(y_test_x, y_pred_best_labels)
accuracy_best_xgb = accuracy_score(y_test_x, y_pred_best_labels)
class_report_best_xgb = classification_report(y_test_x, y_pred_best_labels, output_dict=True)
{
    "Best Parameters": grid_search_xgb.best_params_,
    "Accuracy": accuracy_best_xgb,
    "Confusion Matrix": conf_matrix_best_xgb,
    "Classification Report": class_report_best_xgb
}

print(classification_report(y_test_x, y_pred_best_labels))

## Confusion Matrix

plt.figure(figsize=(6, 4))
sns.heatmap(conf_matrix_best_xgb, annot=True, fmt="d", cmap="Blues",
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title("XGBoost Confusion Matrix (sample_weight + GridSearch)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()
plt.show()

## Overfitting Check

#### Training Performance
y_train_pred = best_xgb_model.predict(X_train_x)
acc_train = accuracy_score(y_train_encoded, y_train_pred)
f1_train = f1_score(y_train_encoded, y_train_pred, average='macro')

#### Test Performance
acc_test = accuracy_best_xgb
f1_test = f1_score(y_test_x, y_pred_best_labels, average='macro')

print(f"Training Accuracy: {acc_train:.3f}, F1: {f1_train:.3f}")
print(f"Test Accuracy:   {acc_test:.3f}, F1: {f1_test:.3f}")

# Comparison of Results

from sklearn.metrics import classification_report

print("\nSVC")
print(classification_report(y_test_type, y_pred_best_type))

print("RANDOM FOREST")
print(classification_report(y_test_m, y_pred))

print("\nXGBOOST")
print(classification_report(y_test_x, y_pred_best_labels))

# Visualization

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

models = ["SVC", "Random Forest", "XGBoost"]
accuracy = [svc_accuracy, rf_accuracy, xgb_accuracy]
macro_f1 = [svc_macro_f1, rf_macro_f1, xgb_macro_f1]
weighted_f1 = [svc_weighted_f1, rf_weighted_f1, xgb_weighted_f1]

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
plt.ylim(0.85, 1.01)
plt.yticks(np.arange(0.85, 1.01, 0.01))
plt.ylabel("Score")
plt.title("Comparison of Model Performances")
plt.legend()
plt.tight_layout()
plt.show()

# F1-Scores

plt.figure(figsize=(10, 5))
classes = ['Heat Dissipation Failure', 'Overstrain Failure', 'Power Failure', 'Tool Wear Failure']
x = np.arange(len(classes))

report_svc = classification_report(y_test_type, y_pred_best_type, output_dict=True)
report_rf = classification_report(y_test_type, y_pred, output_dict=True)
report_xgb = class_report_best_xgb = classification_report(y_test_x, y_pred_best_labels, output_dict=True)

svc_f1 = [report_svc[c]['f1-score'] for c in classes]
rf_f1 = [report_rf[c]['f1-score'] for c in classes]
xgb_f1 = [report_xgb[c]['f1-score'] for c in classes]

f1_svc = plt.bar(x - 0.25, svc_f1, width=0.25, label='SVC',color="yellow")
f1_xgb = plt.bar(x, xgb_f1, width=0.25, label='XGBoost', color="orange")
f1_rf = plt.bar(x + 0.25, rf_f1, width=0.25, label='Random Forest', color="red")

for bars in [f1_rf, f1_xgb, f1_svc]:
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2.0, height + 0.01, f"{height:.2f}",
                 ha='center', va='bottom', fontsize=8)

plt.xticks(x, classes)
plt.ylim(0.7, 1.05)
plt.ylabel("F1-Score")
plt.title("Comparison of F1-Scores of Models based on Failure Types")
plt.legend()
plt.tight_layout()
plt.show()

# Statistical Analysis (Multiclass Classification)

df['Failure Type'].value_counts()

#### The number of data points is n > 30.

# 10-Fold Cross-Validation Method

from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import make_scorer, f1_score
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

X_defective = df_failures[numerical_data]
y_defective = df_failures["Failure Type"]

#### Converting labels to numerical values
y_num_defective = le.fit_transform(y_defective)

#### Macro F1-Score
macro_f1 = make_scorer(f1_score, average='macro')

#### 10-Fold CV
cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

#### Models
models = {
    "SVC": SVC(C=grid_search_svc_type.best_params_["C"],
               gamma=grid_search_svc_type.best_params_["gamma"],
               kernel='rbf', class_weight='balanced'),
    "Random Forest": RandomForestClassifier(**rf_grid.best_params_, class_weight='balanced', random_state=42),
    "XGBoost": XGBClassifier(**grid_search_xgb.best_params_, eval_metric='mlogloss', random_state=42)
}

#### CV Results

cv_results = {}
for name, model in models.items():
    scores = cross_val_score(model, X_defective, y_num_defective, cv=cv, scoring=macro_f1)
    cv_results[name] = scores
    print(f"\n{name} Macro F1-Scores (10-fold):\n{scores}")
    print(f"Mean: {scores.mean():.4f}, Standard Deviation: {scores.std():.4f}")

# Shapiro-Wilk Normal Distribution Test

from scipy.stats import shapiro
import pandas as pd

#### Scores
svc_scores = [1.0, 0.95555556, 0.90196078, 0.94957983, 0.8487395,
              0.89949495, 0.94761905, 1.0, 0.97142857, 0.95299145]

rf_scores = [0.90684524, 0.84722222, 0.95238095, 0.88650794, 0.77191558,
             0.97338936, 0.92113095, 0.91153846, 0.88303571, 0.79516807]

xgb_scores = [0.90684524, 0.82291667, 0.92489177, 0.88650794, 0.90625,
              1.0, 0.86893813, 0.91153846, 0.88303571, 0.88303571]

#### Shapiro-Wilk Tests
shapiro_results = {
    "SVC": shapiro(svc_scores),
    "Random Forest": shapiro(rf_scores),
    "XGBoost": shapiro(xgb_scores)
}

#### Converting the results into a dataframe
shapiro_df = pd.DataFrame({
    "Model": list(shapiro_results.keys()),
    "Statistic": [shapiro_results[m].statistic for m in shapiro_results],
    "p-value": [shapiro_results[m].pvalue for m in shapiro_results]
})

print("\nShapiro-Wilk Test Results:")
print(shapiro_df)

#### Since all p-values are > 0.05, the data are assumed to be normally distributed. 
#### Because the measurements are evaluated on the same cross-validation folds, they are dependent,
#### and there are three different groups/models. For these reasons, 
#### it was decided to use Repeated Measures Analysis of Variance.

# Q-Q Plot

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

# Repeated Measures ANOVA

import pandas as pd
from scipy.stats import shapiro
from statsmodels.stats.anova import AnovaRM

# Creating long-format data frames for repeated measurements
df_long = pd.DataFrame({
    'fold': list(range(1, 11)) * 3,
    'model': ['SVC'] * 10 + ['Random Forest'] * 10 + ['XGBoost'] * 10,
    'score': svc_scores + rf_scores + xgb_scores
})

anova = AnovaRM(df_long, depvar='score', subject='fold', within=['model'])
anova_results = anova.fit()

anova_results.summary()

#### Since p < 0.05, there is a statistically significant difference between 
#### the macro F1 scores of the SVC, Random Forest, and XGBoost models.
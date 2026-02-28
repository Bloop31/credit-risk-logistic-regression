import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt
import os
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    classification_report,
    roc_curve
)

#loading data
data_path=os.path.join("data","cs-training.csv")
df=pd.read_csv(data_path)

#drop unnecessary columns
if "Unnamed: 0" in df.columns:
    df=df.drop(columns=["Unnamed: 0"])

#defining the features and target
y=df["SeriousDlqin2yrs"]
X=df.drop("SeriousDlqin2yrs",axis=1)

#Handle missing values
X=X.fillna(X.median())

#train_test_split
X_train,X_test,y_train,y_test=train_test_split(
    X,y,test_size=0.2,random_state=42,stratify=y
)

#feature scaling
scaler=StandardScaler()
X_train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.transform(X_test)

#logistic regression
#l1
model_l2=LogisticRegression(
    penalty='l2',
    C=1.0,
    max_iter=1000
)

model_l2.fit(X_train_scaled, y_train)

y_pred_l2 = model_l2.predict(X_test_scaled)
y_prob_l2 = model_l2.predict_proba(X_test_scaled)[:, 1]
print("\n--- L2 Logistic Regression ---")
print("Accuracy:", accuracy_score(y_test, y_pred_l2))
print("ROC-AUC:", roc_auc_score(y_test, y_prob_l2))
print(classification_report(y_test, y_pred_l2))

#l1
model_l1 = LogisticRegression(
    penalty='l1',
    solver='liblinear',
    C=1.0,
    max_iter=1000
)

model_l1.fit(X_train_scaled, y_train)
y_pred_l1 = model_l1.predict(X_test_scaled)
y_prob_l1 = model_l1.predict_proba(X_test_scaled)[:, 1]
print("\n--- L1 Logistic Regression ---")
print("Accuracy:", accuracy_score(y_test, y_pred_l1))
print("ROC-AUC:", roc_auc_score(y_test, y_prob_l1))
print(classification_report(y_test, y_pred_l1))

#coefficient analysis
coef_df = pd.DataFrame({
    "Feature": X.columns,
    "L2_Coefficient": model_l2.coef_[0],
    "L1_Coefficient": model_l1.coef_[0]
})

coef_df["Abs_L2"] = coef_df["L2_Coefficient"].abs()

print("\nTop 10 Most Important Features (L2):")
print(coef_df.sort_values("Abs_L2", ascending=False).head(10))

print("\nNumber of Features Removed by L1:",
      np.sum(model_l1.coef_ == 0))

#ROC curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob_l2)

plt.figure(figsize=(6, 5))
plt.plot(fpr, tpr)
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve (L2 Logistic Regression)")
plt.show()

#threshold tuning
custom_threshold = 0.3
custom_pred = (y_prob_l2 > custom_threshold).astype(int)

print("\n--- Custom Threshold (0.3) ---")
print(classification_report(y_test, custom_pred))

#save result
results = {
    "L2_ROC_AUC": roc_auc_score(y_test, y_prob_l2),
    "L1_ROC_AUC": roc_auc_score(y_test, y_prob_l1)
}

results_df = pd.DataFrame([results])
results_df.to_csv("results.csv", index=False)

print("\nResults saved to results.csv")
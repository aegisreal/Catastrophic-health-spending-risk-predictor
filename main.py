import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
import shap

# Simulate household panel data
np.random.seed(42)
n = 1000
df = pd.DataFrame({
    'income': np.random.lognormal(10, 1.5, n),
    'chronic_illness': np.random.binomial(1, 0.3, n),
    'dependents': np.random.randint(0, 6, n),
    'rural': np.random.binomial(1, 0.4, n),
    'insurance': np.random.binomial(1, 0.35, n),
})

df['oop_ratio'] = np.random.beta(1.5, 5, n) + (df['chronic_illness'] * 0.15)  # higher in sick
df['chs_risk'] = (df['oop_ratio'] > 0.1).astype(int)

# Train model
X = df[['income', 'chronic_illness', 'dependents', 'rural', 'insurance']]
y = df['chs_risk']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y)

model = XGBClassifier(use_label_encoder=False, eval_metric='logloss')
model.fit(X_train, y_train)
y_proba = model.predict_proba(X_test)[:, 1]

print(f"ROC-AUC Score: {roc_auc_score(y_test, y_proba):.3f}")

# SHAP for interpretability
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)
shap.summary_plot(shap_values, X_test, feature_names=X.columns)

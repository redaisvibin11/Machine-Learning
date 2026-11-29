from json import load

from matplotlib import transforms
import numpy as np
import joblib
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier

data = load_wine()
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
standard_scaler = StandardScaler()
model = {
    "LogisticRegression": make_pipeline(
        standard_scaler, LogisticRegression(random_state=42)
    ),
    "DecisionTreeClassifier": make_pipeline(
        standard_scaler, DecisionTreeClassifier(random_state=42)
    ),
    "RandomForestClassifier": make_pipeline(
        standard_scaler, RandomForestClassifier(random_state=42)
    ),
    "HistGradBoostingClassifier": make_pipeline(
        HistGradientBoostingClassifier(random_state=42)
    ),
    "MLPClassifier": make_pipeline(
        standard_scaler,
        MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42),
    ),
}

for name, m in model.items():
    m.fit(X_train, y_train)
    preds = m.predict(X_test)
    report = classification_report(y_test, preds, target_names=data.target_names)
    hist = m.predict_proba(X_test[:5])
    scores = cross_val_score(m, X, y, cv=5)
    print(
        f"{name} Accuracy: {accuracy_score(y_test, preds):.2f}\n"
        f"{name} Confusion Matrix: {confusion_matrix(y_test, preds)}\n"
        f"{name} Mean Score: {scores.mean():.2f}| std: {scores.std():.2f}\n"
        f"{name} Classification Report: {report}\n"
        f"{name} Proba: {hist}"
    )

joblib.dump(model, "wine_mlp.joblib")
loaded_model = joblib.load("wine_mlp.joblib")
print("loaded accuracy: ", loaded_model["MLPClassifier"].score(X_test, y_test))

scaler = StandardScaler().fit(X_train)
clf = MLPClassifier(hidden_layer_sizes=(64, 32), random_state=42)
classes = np.unique(y)
for epoch in range(50):
    clf.partial_fit(scaler.transform(X_train[:70]), y_train[:70], classes=classes)
    clf.partial_fit(scaler.transform(X_train[70:]), y_train[70:])
    print("partial fit accuracy:", clf.score(scaler.transform(X_test), y_test))
joblib.dump({"scaler": scaler, "clf": clf}, "wine_partial_mlp.joblib")

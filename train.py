#!/usr/bin/env python3
"""
train.py — Predicción de churn: compara Regresión Logística, Random Forest
y Gradient Boosting con validación cruzada, evalúa en un test set y guarda
el mejor modelo y gráficos (matriz de confusión, curva ROC, importancia).

Uso:
    python3 generate_data.py
    python3 train.py
"""
import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay,
                             classification_report, roc_auc_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CSV = "churn_data.csv"
OUT = "outputs"
SEED = 42


def main():
    if not os.path.exists(CSV):
        print("[!] Falta churn_data.csv. Ejecuta: python3 generate_data.py")
        return
    os.makedirs(OUT, exist_ok=True)

    df = pd.read_csv(CSV)
    X, y = df.drop(columns="churn"), df["churn"]
    num = X.select_dtypes("number").columns.tolist()
    cat = ["plan"]
    pre = ColumnTransformer([("num", StandardScaler(), num),
                             ("cat", OneHotEncoder(drop="first"), cat)])

    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=SEED, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
    }

    print("Validación cruzada (5 folds, ROC-AUC) sobre el set de entrenamiento:")
    results = {}
    for name, clf in models.items():
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        scores = cross_val_score(pipe, X_tr, y_tr, cv=5, scoring="roc_auc")
        results[name] = (scores.mean(), pipe)
        print(f"  {name:<20} AUC = {scores.mean():.3f} ± {scores.std():.3f}")

    best_name = max(results, key=lambda k: results[k][0])
    best = results[best_name][1].fit(X_tr, y_tr)
    pred = best.predict(X_te)
    proba = best.predict_proba(X_te)[:, 1]

    print(f"\nMejor modelo: {best_name}")
    print(f"ROC-AUC en test: {roc_auc_score(y_te, proba):.3f}\n")
    print(classification_report(y_te, pred, target_names=["se queda", "abandona"]))

    joblib.dump(best, f"{OUT}/best_model.joblib")

    ConfusionMatrixDisplay.from_predictions(y_te, pred, display_labels=["se queda", "abandona"])
    plt.title(f"Matriz de confusión — {best_name}")
    plt.tight_layout(); plt.savefig(f"{OUT}/confusion_matrix.png", dpi=120); plt.close()

    RocCurveDisplay.from_predictions(y_te, proba)
    plt.title(f"Curva ROC — {best_name}")
    plt.tight_layout(); plt.savefig(f"{OUT}/roc_curve.png", dpi=120); plt.close()

    clf = best.named_steps["clf"]
    names = best.named_steps["pre"].get_feature_names_out()
    if hasattr(clf, "feature_importances_"):
        imp = pd.Series(clf.feature_importances_, index=names).sort_values()
    else:
        imp = pd.Series(clf.coef_[0], index=names).sort_values()
    imp.plot(kind="barh", color="#2563eb", figsize=(7, 4))
    plt.title("Importancia / peso de variables")
    plt.tight_layout(); plt.savefig(f"{OUT}/feature_importance.png", dpi=120); plt.close()

    print(f"Modelo y gráficos guardados en ./{OUT}/")


if __name__ == "__main__":
    main()

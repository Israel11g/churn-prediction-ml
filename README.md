# 🎯 Churn Prediction (Machine Learning)

Pipeline completo de predicción de abandono de clientes (churn) con **scikit-learn**: preprocesamiento, comparación de 3 modelos con validación cruzada, evaluación en test set y gráficos.

> ℹ️ **Nota sobre los datos:** `churn_data.csv` se genera con `generate_data.py` usando una semilla fija (datos **sintéticos**, no de una empresa real). Para usar datos reales, reemplaza el CSV manteniendo las columnas.

## 🧰 Stack

Python · pandas · NumPy · scikit-learn · matplotlib · joblib

## 🚀 Cómo correrlo

```bash
pip install -r requirements.txt
python3 generate_data.py   # genera churn_data.csv (5000 filas)
python3 train.py           # entrena, evalúa y guarda outputs/
```

## 📊 Resultados (semilla 42)

Validación cruzada de 5 folds, métrica ROC-AUC:

| Modelo               | AUC (CV)      |
|----------------------|---------------|
| Logistic Regression  | 0.747 ± 0.021 |
| Gradient Boosting    | 0.729 ± 0.024 |
| Random Forest        | 0.692 ± 0.027 |

Mejor modelo: **Logistic Regression** — ROC-AUC en test: **0.745**.

### ⚠️ Lectura honesta de los resultados

Con el umbral por defecto (0.5), el modelo detecta bien a quienes se quedan (recall 0.97) pero **solo captura el 15 % de los clientes que abandonan** (precision 0.55, recall 0.15). Es un resultado típico en datos desbalanceados (~21 % de churn): el AUC indica que el modelo ordena razonablemente bien el riesgo, pero el umbral de decisión no está ajustado.

Mejoras naturales (próximos pasos):
- Ajustar el umbral de decisión según el costo de perder un cliente vs. el costo de una campaña de retención
- Usar `class_weight="balanced"` o técnicas de remuestreo
- Optimizar hiperparámetros (GridSearchCV / Optuna)
- Evaluar con precision-recall AUC, más informativa con clases desbalanceadas

## 📁 Estructura

```
churn-prediction-ml/
├── generate_data.py
├── train.py
├── requirements.txt
└── outputs/   (modelo y gráficos generados)
    ├── best_model.joblib
    ├── confusion_matrix.png
    ├── roc_curve.png
    └── feature_importance.png
```

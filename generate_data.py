#!/usr/bin/env python3
"""
generate_data.py — Genera churn_data.csv con datos SINTÉTICOS (semilla fija)
de clientes de un servicio de suscripción. No provienen de ninguna empresa real.
Para usar datos reales, reemplaza el CSV manteniendo las mismas columnas.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
N = 5000

df = pd.DataFrame({
    "tenure_months": rng.integers(1, 61, N),
    "monthly_hours": np.round(rng.gamma(4, 8, N), 1),
    "support_tickets": rng.poisson(1.2, N),
    "plan": rng.choice(["free", "individual", "family"], N, p=[0.45, 0.4, 0.15]),
    "skips_per_day": np.round(rng.gamma(2, 6, N), 1),
    "payment_failures": rng.poisson(0.3, N),
})

# Probabilidad de churn: más alta con poco uso, poca antigüedad, tickets y fallos de pago
z = (
    -0.8
    - 0.035 * df["tenure_months"]
    - 0.03 * df["monthly_hours"]
    + 0.30 * df["support_tickets"]
    + 0.04 * df["skips_per_day"]
    + 0.70 * df["payment_failures"]
    + np.where(df["plan"] == "free", 0.6, 0.0)
)
p = 1 / (1 + np.exp(-z))
df["churn"] = (rng.random(N) < p).astype(int)

df.to_csv("churn_data.csv", index=False)
print(f"churn_data.csv: {len(df)} filas, tasa de churn = {df['churn'].mean():.1%} (datos sintéticos)")

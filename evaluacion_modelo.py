from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
)

BASE_DIR = Path(__file__).resolve().parent
ARCHIVO_CSV = BASE_DIR / "gym_churn_us.csv"
ARCHIVO_ARTEFACTO = BASE_DIR / "artefacto_gimnasio.pkl"
IMG_MODELO = BASE_DIR / "reporte_modelo.png"

if not ARCHIVO_CSV.exists() or not ARCHIVO_ARTEFACTO.exists():
    raise FileNotFoundError(
        "Faltan 'gym_churn_us.csv' o 'artefacto_gimnasio.pkl'. "
        "Ejecuta primero 'modelo_gimnasio.py'."
    )

# 1. Cargar dataset y artefacto entrenado
df = pd.read_csv(ARCHIVO_CSV)
artefacto = joblib.load(ARCHIVO_ARTEFACTO)
modelo = artefacto["modelo"]
scaler = artefacto["scaler"]
features = artefacto["features"]

# 2. Reconstruir variable objetivo (Regla C) y features
puntaje_z = (
    -1.2
    + (df["Age"] <= 25).astype(int) * 2.8
    + (df["Contract_period"] <= 6).astype(int) * 1.1
    + (df["Promo_friends"] == 1).astype(int) * 0.9
    + (df["Avg_class_frequency_total"] >= 2.0).astype(int) * 0.5
    - (df["Age"] - 24) * 0.18
)
np.random.seed(42)
df["Tarifa_Estudiante"] = (np.random.rand(len(df)) < (1 / (1 + np.exp(-puntaje_z)))).astype(int)
df["Es_Joven_25"] = (df["Age"] <= 25).astype(int)
df["Contrato_Corto"] = (df["Contract_period"] <= 6).astype(int)
df["Frecuencia_Alta"] = (df["Avg_class_frequency_total"] >= 2.0).astype(int)

X = df[features]
y = df["Tarifa_Estudiante"]

_, X_test, _, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
X_test_scaled = scaler.transform(X_test)
y_pred = modelo.predict(X_test_scaled)
y_prob = modelo.predict_proba(X_test_scaled)[:, 1]

# 3. Generar panel 2x2 de evaluación del modelo
plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle(
    "Evaluación del Modelo de Regresión Logística (Balanceado)",
    fontsize=14,
    fontweight="bold",
)

# Subgráfico 1: Matriz de Confusión
ax = axes[0, 0]
cm = confusion_matrix(y_test, y_pred)
im = ax.imshow(cm, cmap="Blues")
ax.grid(False)
ax.set_xticks([0, 1])
ax.set_yticks([0, 1])
ax.set_xticklabels(["Pred: General", "Pred: Estudiante"])
ax.set_yticklabels(["Real: General", "Real: Estudiante"])
ax.set_title("Matriz de Confusión (Conjunto de Prueba)")
total = cm.sum()
for i in range(2):
    for j in range(2):
        color_txt = "white" if cm[i, j] > cm.max() / 2 else "black"
        ax.text(
            j,
            i,
            f"{cm[i, j]}\n({cm[i, j] / total * 100:.1f}%)",
            ha="center",
            va="center",
            color=color_txt,
            fontweight="bold",
            fontsize=11,
        )
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

# Subgráfico 2: Curva ROC (compatible con todas las versiones)
ax = axes[0, 1]
fpr, tpr, _ = roc_curve(y_test, y_prob)
auc_val = roc_auc_score(y_test, y_prob)
ax.plot(fpr, tpr, color="#16a34a", linewidth=2.2, label=f"Reg. Logística (AUC = {auc_val:.4f})")
ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Azar (AUC = 0.50)")
ax.set_title("Curva ROC")
ax.set_xlabel("Tasa de Falsos Positivos (FPR)")
ax.set_ylabel("Tasa de Verdaderos Positivos (TPR)")
ax.legend(loc="lower right")

# Subgráfico 3: Curva Precision-Recall (compatible con todas las versiones)
ax = axes[1, 0]
precision_vals, recall_vals, _ = precision_recall_curve(y_test, y_prob)
ap_val = average_precision_score(y_test, y_prob)
ax.plot(
    recall_vals,
    precision_vals,
    color="#2563eb",
    linewidth=2.2,
    label=f"Reg. Logística (AP = {ap_val:.4f})",
)
ax.set_title("Curva Precision-Recall")
ax.set_xlabel("Sensibilidad (Recall)")
ax.set_ylabel("Precisión (Precision)")
ax.legend(loc="lower left")

# Subgráfico 4: Pesos Aprendidos
ax = axes[1, 1]
orden = np.argsort(modelo.coef_[0])
vars_ordenadas = [features[i] for i in orden]
coefs_ordenados = modelo.coef_[0][orden]
colores_barras = ["#dc2626" if c < 0 else "#16a34a" for c in coefs_ordenados]

barras = ax.barh(vars_ordenadas, coefs_ordenados, color=colores_barras, height=0.55)
ax.axvline(0, color="black", linewidth=1)
ax.set_title("Pesos Aprendidos (Coeficientes Estandarizados)")
ax.set_xlabel("Impacto en Log-Odds de Tarifa Estudiante")
for barra in barras:
    w = barra.get_width()
    alineacion = "left" if w >= 0 else "right"
    desplazamiento = 0.04 if w >= 0 else -0.04
    ax.text(
        w + desplazamiento,
        barra.get_y() + barra.get_height() / 2,
        f"{w:.2f}",
        va="center",
        ha=alineacion,
        fontweight="bold",
    )
margen = max(abs(coefs_ordenados)) * 0.28
ax.set_xlim(coefs_ordenados.min() - margen, coefs_ordenados.max() + margen)

plt.tight_layout()
fig.savefig(IMG_MODELO, dpi=150, bbox_inches="tight")
print(f"[OK] Imagen guardada en: {IMG_MODELO}")
plt.show()
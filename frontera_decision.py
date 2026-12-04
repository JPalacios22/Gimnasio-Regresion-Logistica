from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
ARCHIVO_CSV = BASE_DIR / "gym_churn_us.csv"
ARCHIVO_ARTEFACTO = BASE_DIR / "artefacto_gimnasio.pkl"
IMG_FRONTERA = BASE_DIR / "frontera_decision.png"

if not ARCHIVO_CSV.exists() or not ARCHIVO_ARTEFACTO.exists():
    raise FileNotFoundError("Ejecuta primero 'modelo_gimnasio.py' para generar los archivos base.")

# Cargar dataset y artefacto entrenado
df = pd.read_csv(ARCHIVO_CSV)
artefacto = joblib.load(ARCHIVO_ARTEFACTO)
modelo = artefacto["modelo"]
scaler = artefacto["scaler"]
features = artefacto["features"]

# Reconstruir etiqueta real (Regla C) para superponer puntos reales de muestra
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

# Crear malla 2D sobre el plano: Edad (X) vs Frecuencia Semanal (Y)
x_min, x_max = 18, 45
y_min, y_max = 0.0, 6.0
xx, yy = np.meshgrid(
    np.linspace(x_min, x_max, 300),
    np.linspace(y_min, y_max, 300),
)

escenarios = [
    {"titulo": "Escenario A: Contrato 6 meses + Con Referido (Promo=1)", "meses": 6, "promo": 1},
    {"titulo": "Escenario B: Contrato 12 meses + Sin Referido (Promo=0)", "meses": 12, "promo": 0},
]

plt.style.use("seaborn-v0_8-whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
fig.suptitle(
    "Frontera de Decisión en el Plano: Edad vs. Frecuencia de Visitas",
    fontsize=14,
    fontweight="bold",
)

for ax, esc in zip(axes, escenarios):
    edad_flat = xx.ravel()
    freq_flat = yy.ravel()
    meses_flat = np.full_like(edad_flat, esc["meses"], dtype=int)
    promo_flat = np.full_like(edad_flat, esc["promo"], dtype=int)

    grid_df = pd.DataFrame({
        "Age": edad_flat,
        "Es_Joven_25": (edad_flat <= 25).astype(int),
        "Contract_period": meses_flat,
        "Contrato_Corto": (meses_flat <= 6).astype(int),
        "Promo_friends": promo_flat,
        "Avg_class_frequency_total": freq_flat,
        "Frecuencia_Alta": (freq_flat >= 2.0).astype(int),
    })[features]

    grid_scaled = scaler.transform(grid_df)
    zz = modelo.predict_proba(grid_scaled)[:, 1].reshape(xx.shape)

    # Mapa de probabilidad y frontera de decisión en P = 0.50
    contorno = ax.contourf(xx, yy, zz, levels=20, cmap="RdYlGn", alpha=0.75, vmin=0, vmax=1)
    ax.contour(xx, yy, zz, levels=[0.50], colors="#111827", linewidths=2.5, linestyles="--")

    # Filtrar muestra de socios reales que cumplen el escenario para visualizar dispersión
    if esc["promo"] == 1:
        sub_df = df[(df["Contract_period"] <= 6) & (df["Promo_friends"] == 1)].sample(
            n=min(250, len(df)), random_state=42
        )
    else:
        sub_df = df[(df["Contract_period"] == 12) & (df["Promo_friends"] == 0)].sample(
            n=min(250, len(df)), random_state=42
        )

    ax.scatter(
        sub_df[sub_df["Tarifa_Estudiante"] == 0]["Age"],
        sub_df[sub_df["Tarifa_Estudiante"] == 0]["Avg_class_frequency_total"],
        c="#1d4ed8",
        edgecolors="white",
        s=32,
        alpha=0.85,
        label="Real: General (0)",
    )
    ax.scatter(
        sub_df[sub_df["Tarifa_Estudiante"] == 1]["Age"],
        sub_df[sub_df["Tarifa_Estudiante"] == 1]["Avg_class_frequency_total"],
        c="#15803d",
        edgecolors="white",
        s=32,
        alpha=0.85,
        label="Real: Estudiante (1)",
    )

    # Anotaciones de regiones
    ax.text(20.0, 5.4, "Zona Estudiante\n(P ≥ 0.50)", fontsize=9.5, fontweight="bold", color="#14532d")
    ax.text(36.0, 0.5, "Zona General\n(P < 0.50)", fontsize=9.5, fontweight="bold", color="#7f1d1d")

    ax.set_title(esc["titulo"], fontsize=11, fontweight="bold")
    ax.set_xlabel("Edad del Socio (Age)")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)

axes[0].set_ylabel("Visitas Promedio / Semana (Avg_class_frequency_total)")

cbar = fig.colorbar(contorno, ax=axes.ravel().tolist(), shrink=0.9, pad=0.02)
cbar.set_label("Probabilidad Estimada de Tarifa Estudiante P(E = 1)", fontweight="bold")

fig.savefig(IMG_FRONTERA, dpi=150, bbox_inches="tight")
print(f"[OK] Frontera de decisión guardada en '{IMG_FRONTERA.name}'.")
plt.show()
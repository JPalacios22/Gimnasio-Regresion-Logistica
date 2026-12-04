from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    log_loss,
    confusion_matrix,
    classification_report,
    RocCurveDisplay,
    PrecisionRecallDisplay,
)

BASE_DIR = Path(__file__).resolve().parent
ARCHIVO_CSV = BASE_DIR / "gym_churn_us.csv"
ARCHIVO_ARTEFACTO = BASE_DIR / "artefacto_gimnasio.pkl"
IMG_DATASET = BASE_DIR / "reporte_dataset.png"
IMG_MODELO = BASE_DIR / "reporte_modelo.png"


def verificar_archivos() -> None:
    if not ARCHIVO_CSV.exists() or not ARCHIVO_ARTEFACTO.exists():
        raise FileNotFoundError(
            "Faltan 'gym_churn_us.csv' o 'artefacto_gimnasio.pkl'. "
            "Ejecuta primero 'modelo_gimnasio.py'."
        )


def preparar_datos(df: pd.DataFrame) -> pd.DataFrame:
    """Reconstruye la variable objetivo (Regla C) y las 7 features del modelo."""
    df = df.copy()
    puntaje_z = (
        -1.2
        + (df["Age"] <= 25).astype(int) * 2.8
        + (df["Contract_period"] <= 6).astype(int) * 1.1
        + (df["Promo_friends"] == 1).astype(int) * 0.9
        + (df["Avg_class_frequency_total"] >= 2.0).astype(int) * 0.5
        - (df["Age"] - 24) * 0.18
    )
    np.random.seed(42)
    prob_estudiante = 1 / (1 + np.exp(-puntaje_z))
    df["Tarifa_Estudiante"] = (np.random.rand(len(df)) < prob_estudiante).astype(int)

    # Ingeniería de características idéntica a modelo_gimnasio.py
    df["Es_Joven_25"] = (df["Age"] <= 25).astype(int)
    df["Contrato_Corto"] = (df["Contract_period"] <= 6).astype(int)
    df["Frecuencia_Alta"] = (df["Avg_class_frequency_total"] >= 2.0).astype(int)
    return df


def imprimir_metricas_dataset(df: pd.DataFrame) -> None:
    print("=" * 65)
    print("1. AUDITORÍA Y MÉTRICAS DEL DATASET")
    print("=" * 65)
    print(f"Total de registros : {len(df)}")
    print(f"Total de columnas  : {df.shape[1]}")
    print(f"Valores nulos      : {df.isnull().sum().sum()}\n")

    conteo = df["Tarifa_Estudiante"].value_counts()
    porcentaje = df["Tarifa_Estudiante"].value_counts(normalize=True) * 100
    print("--- Distribución de la Variable Objetivo ---")
    print(f"General (0)   : {conteo.get(0, 0):>4} socios ({porcentaje.get(0, 0.0):.2f}%)")
    print(f"Estudiante (1): {conteo.get(1, 0):>4} socios ({porcentaje.get(1, 0.0):.2f}%)\n")

    cols_clave = ["Age", "Contract_period", "Promo_friends", "Avg_class_frequency_total"]
    print("--- Estadísticas Descriptivas de Variables Clave ---")
    resumen = df[cols_clave].describe().T[["mean", "std", "min", "50%", "max"]]
    resumen.columns = ["Media", "Desv.Est", "Mínimo", "Mediana", "Máximo"]
    print(resumen.round(2))
    print()


def imprimir_metricas_modelo(
    modelo, features: list[str], y_test: pd.Series, y_pred: np.ndarray, y_prob: np.ndarray
) -> None:
    print("=" * 65)
    print("2. MÉTRICAS DE RENDIMIENTO DEL MODELO (CONJUNTO DE PRUEBA - 25%)")
    print("=" * 65)
    print(f"Exactitud (Accuracy) : {accuracy_score(y_test, y_pred) * 100:.2f}%")
    print(f"Precisión (Precision): {precision_score(y_test, y_pred) * 100:.2f}%")
    print(f"Sensibilidad (Recall): {recall_score(y_test, y_pred) * 100:.2f}%")
    print(f"Puntaje F1 (F1-Score): {f1_score(y_test, y_pred) * 100:.2f}%")
    print(f"ROC-AUC              : {roc_auc_score(y_test, y_prob):.4f}")
    print(f"Log-Loss             : {log_loss(y_test, y_prob):.4f}\n")

    print("--- Reporte Detallado por Clase ---")
    print(classification_report(y_test, y_pred, target_names=["General (0)", "Estudiante (1)"]))

    print("--- Coeficientes Estandarizados y Odds Ratios ---")
    df_pesos = pd.DataFrame({
        "Variable": features,
        "Coeficiente": modelo.coef_[0],
        "Odds_Ratio": np.exp(modelo.coef_[0]),
    }).sort_values(by="Coeficiente", ascending=False)
    print(df_pesos.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nIntercepto (Bias): {modelo.intercept_[0]:.4f}\n")


def graficar_dataset(df: pd.DataFrame) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Análisis Exploratorio del Dataset - Gimnasio", fontsize=14, fontweight="bold")

    # 1. Balance de clases
    ax = axes[0, 0]
    conteos = df["Tarifa_Estudiante"].value_counts().sort_index()
    etiquetas = ["General (0)", "Estudiante (1)"]
    colores = ["#2563eb", "#16a34a"]
    barras = ax.bar(etiquetas, conteos.values, color=colores, width=0.55)
    ax.set_title("Distribución de Tarifas")
    ax.set_ylabel("Cantidad de Socios")
    for barra in barras:
        h = barra.get_height()
        ax.text(
            barra.get_x() + barra.get_width() / 2,
            h + 40,
            f"{h} ({h / len(df) * 100:.1f}%)",
            ha="center",
            fontweight="bold",
        )
    ax.set_ylim(0, conteos.max() * 1.15)

    # 2. Distribución de Edad por Clase + Umbral 25 años
    ax = axes[0, 1]
    bins_edad = np.arange(18, 47, 2)
    ax.hist(
        df[df["Tarifa_Estudiante"] == 0]["Age"],
        bins=bins_edad,
        alpha=0.65,
        label="General (0)",
        color="#2563eb",
    )
    ax.hist(
        df[df["Tarifa_Estudiante"] == 1]["Age"],
        bins=bins_edad,
        alpha=0.65,
        label="Estudiante (1)",
        color="#16a34a",
    )
    ax.axvline(25.5, color="#dc2626", linestyle="--", linewidth=1.8, label="Corte Regla C (≤ 25)")
    ax.set_title("Distribución de Edad por Tipo de Tarifa")
    ax.set_xlabel("Edad (años)")
    ax.set_ylabel("Frecuencia")
    ax.legend()

    # 3. Tasa de Tarifa Estudiante según Duración de Contrato y Promo
    ax = axes[1, 0]
    tabla_contrato = (
        df.groupby(["Contract_period", "Promo_friends"])["Tarifa_Estudiante"].mean().unstack() * 100
    )
    tabla_contrato.plot(
        kind="bar", ax=ax, color=["#64748b", "#0ea5e9"], width=0.65, rot=0
    )
    ax.set_title("% de Tarifa Estudiante por Contrato y Referido")
    ax.set_xlabel("Duración del Contrato (meses)")
    ax.set_ylabel("% Socios con Tarifa Estudiante")
    ax.legend(["Sin Promo (0)", "Con Promo_friends (1)"])
    ax.set_ylim(0, 100)

    # 4. Frecuencia semanal de clases por clase (Boxplot)
    ax = axes[1, 1]
    datos_freq = [
        df[df["Tarifa_Estudiante"] == 0]["Avg_class_frequency_total"],
        df[df["Tarifa_Estudiante"] == 1]["Avg_class_frequency_total"],
    ]
    bp = ax.boxplot(datos_freq, tick_labels=etiquetas, patch_artist=True, widths=0.45)
    for patch, color in zip(bp["boxes"], colores):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax.axhline(2.0, color="#d97706", linestyle=":", linewidth=1.5, label="Umbral Regla C (≥ 2.0)")
    ax.set_title("Visitas Promedio por Semana según Tarifa")
    ax.set_ylabel("Visitas / semana")
    ax.legend()

    plt.tight_layout()
    fig.savefig(IMG_DATASET, dpi=150)
    print(f"[OK] Gráfico del dataset guardado en '{IMG_DATASET.name}'.")


def graficar_modelo(
    modelo,
    features: list[str],
    y_test: pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Evaluación del Modelo de Regresión Logística (Balanceado)", fontsize=14, fontweight="bold")

    # 1. Matriz de Confusión
    ax = axes[0, 0]
    cm = confusion_matrix(y_test, y_pred)
    im = ax.imshow(cm, cmap="Blues")
    ax.grid(False)
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred: General", "Pred: Estudiante"])
    ax.set_yticklabels(["Real: General", "Real: Estudiante"])
    ax.set_title("Matriz de Confusión (Test)")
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

    # 2. Curva ROC
    ax = axes[0, 1]
    RocCurveDisplay.from_predictions(y_test, y_prob, ax=ax, color="#16a34a", name="Reg. Logística")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Azar (AUC = 0.50)")
    ax.set_title("Curva ROC")
    ax.legend(loc="lower right")

    # 3. Curva Precision-Recall
    ax = axes[1, 0]
    PrecisionRecallDisplay.from_predictions(
        y_test, y_prob, ax=ax, color="#2563eb", name="Reg. Logística"
    )
    ax.set_title("Curva Precision-Recall")

    # 4. Importancia de Variables (7 Coeficientes Estandarizados)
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
    fig.savefig(IMG_MODELO, dpi=150)
    print(f"[OK] Gráfico del modelo guardado en '{IMG_MODELO.name}'.")


def generar_reporte() -> None:
    verificar_archivos()

    df = pd.read_csv(ARCHIVO_CSV)
    df = preparar_datos(df)

    artefacto = joblib.load(ARCHIVO_ARTEFACTO)
    modelo = artefacto["modelo"]
    scaler = artefacto["scaler"]
    features = artefacto["features"]

    X = df[features]
    y = df["Tarifa_Estudiante"]

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    X_test_scaled = scaler.transform(X_test)
    y_pred = modelo.predict(X_test_scaled)
    y_prob = modelo.predict_proba(X_test_scaled)[:, 1]

    imprimir_metricas_dataset(df)
    imprimir_metricas_modelo(modelo, features, y_test, y_pred, y_prob)

    graficar_dataset(df)
    graficar_modelo(modelo, features, y_test, y_pred, y_prob)

    plt.show()


if __name__ == "__main__":
    generar_reporte()
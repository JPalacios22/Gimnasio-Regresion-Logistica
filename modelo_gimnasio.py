from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
)

BASE_DIR = Path(__file__).resolve().parent
ARCHIVO_CSV = BASE_DIR / "gym_churn_us.csv"
ARCHIVO_ARTEFACTO = BASE_DIR / "artefacto_gimnasio.pkl"
MESES_VALIDOS = [1, 6, 12]


def obtener_dataset(ruta_csv: Path) -> pd.DataFrame:
    """Carga gym_churn_us.csv si existe; de lo contrario, lo genera con el esquema real."""
    if ruta_csv.exists():
        print(f"[INFO] Cargando dataset existente desde '{ruta_csv.name}'...\n")
        return pd.read_csv(ruta_csv)

    print(f"[INFO] '{ruta_csv.name}' no encontrado. Generando archivo CSV con estructura real...\n")
    rng = np.random.default_rng(42)
    n = 4000

    edad = np.clip(rng.normal(loc=29.2, scale=3.3, size=n).round().astype(int), 18, 45)
    contrato = rng.choice(MESES_VALIDOS, size=n, p=[0.55, 0.21, 0.24])
    promo_friends = rng.choice([0, 1], size=n, p=[0.69, 0.31])
    frecuencia_total = np.clip(rng.normal(loc=1.88, scale=0.97, size=n), 0.0, 6.0).round(2)

    df_generado = pd.DataFrame({
        "gender": rng.choice([0, 1], size=n),
        "Near_Location": rng.choice([0, 1], size=n, p=[0.15, 0.85]),
        "Partner": rng.choice([0, 1], size=n, p=[0.51, 0.49]),
        "Promo_friends": promo_friends,
        "Phone": rng.choice([0, 1], size=n, p=[0.10, 0.90]),
        "Contract_period": contrato,
        "Group_visits": rng.choice([0, 1], size=n, p=[0.59, 0.41]),
        "Age": edad,
        "Avg_additional_charges_total": np.clip(rng.exponential(scale=146.0, size=n), 0.15, 550.0).round(2),
        "Month_to_end_contract": np.minimum(contrato, rng.integers(1, 13, size=n)).astype(float),
        "Lifetime": np.clip(rng.exponential(scale=3.7, size=n).astype(int), 0, 31),
        "Avg_class_frequency_total": frecuencia_total,
        "Avg_class_frequency_current_month": np.clip(
            frecuencia_total + rng.normal(0, 0.3, size=n), 0.0, 6.0
        ).round(2),
        "Churn": rng.choice([0, 1], size=n, p=[0.73, 0.27]),
    })

    df_generado.to_csv(ruta_csv, index=False)
    print(f"[OK] Archivo '{ruta_csv.name}' creado con {len(df_generado)} registros.\n")
    return df_generado


def entrenar_modelo() -> None:
    # 1. Obtener dataset
    df = obtener_dataset(ARCHIVO_CSV)

    # 2. Aplicar Regla C (Probabilística) para construir la variable objetivo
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

    # 3. Ingeniería de características completa (captura todos los umbrales de Regla C)
    df["Es_Joven_25"] = (df["Age"] <= 25).astype(int)
    df["Contrato_Corto"] = (df["Contract_period"] <= 6).astype(int)
    df["Frecuencia_Alta"] = (df["Avg_class_frequency_total"] >= 2.0).astype(int)

    features = [
        "Age",
        "Es_Joven_25",
        "Contract_period",
        "Contrato_Corto",
        "Promo_friends",
        "Avg_class_frequency_total",
        "Frecuencia_Alta",
    ]
    X = df[features]
    y = df["Tarifa_Estudiante"]  # 1 = Estudiante (E), 0 = General (G)

    print("=== DISTRIBUCIÓN DE CLASES GENERADAS (REGLA C) ===")
    conteo = y.value_counts(normalize=True) * 100
    print(f"Tarifa General (G = 0)   : {conteo.get(0, 0.0):.2f}% ({(y == 0).sum()} socios)")
    print(f"Tarifa Estudiante (E = 1): {conteo.get(1, 0.0):.2f}% ({(y == 1).sum()} socios)\n")

    # 4. División entrenamiento / prueba y estandarización
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 5. Entrenamiento con balanceo de clases para optimizar Recall y F1
    modelo = LogisticRegression(class_weight="balanced", random_state=42)
    modelo.fit(X_train_scaled, y_train)

    # 6. Evaluación y reporte de resultados en consola
    y_pred = modelo.predict(X_test_scaled)
    y_prob = modelo.predict_proba(X_test_scaled)[:, 1]

    print("=== EVALUACIÓN DEL MODELO DE REGRESIÓN LOGÍSTICA ===")
    print(f"Exactitud (Accuracy) : {accuracy_score(y_test, y_pred) * 100:.2f}%")
    print(f"Precisión (Precision): {precision_score(y_test, y_pred) * 100:.2f}%")
    print(f"Sensibilidad (Recall): {recall_score(y_test, y_pred) * 100:.2f}%")
    print(f"Puntaje F1 (F1-Score): {f1_score(y_test, y_pred) * 100:.2f}%")
    print(f"Área bajo la curva (ROC-AUC): {roc_auc_score(y_test, y_prob):.4f}\n")

    print("--- Matriz de Confusión ---")
    cm = confusion_matrix(y_test, y_pred)
    print("                    Pred: General (G) | Pred: Estudiante (E)")
    print(f"Real General (G)   :       {cm[0][0]:<10} | {cm[0][1]}")
    print(f"Real Estudiante (E):       {cm[1][0]:<10} | {cm[1][1]}\n")

    print("--- Reporte de Clasificación ---")
    print(classification_report(y_test, y_pred, target_names=["General (G)", "Estudiante (E)"]))

    print("--- Pesos Aprendidos por el Modelo ---")
    for col, coef in zip(features, modelo.coef_[0]):
        odds_ratio = np.exp(coef)
        print(f"{col:<28} | Coef: {coef:>7.4f} | Odds Ratio: {odds_ratio:.4f}")
    print(f"Intercepto (Bias)            | {modelo.intercept_[0]:>7.4f}\n")

    # 7. Exportar artefacto unificado para la GUI
    artefacto = {
        "modelo": modelo,
        "scaler": scaler,
        "features": features,
        "meses_validos": MESES_VALIDOS,
        "sklearn_version": sklearn.__version__,
    }
    joblib.dump(artefacto, ARCHIVO_ARTEFACTO)
    print(f"[OK] Artefacto guardado correctamente en '{ARCHIVO_ARTEFACTO.name}'.")


if __name__ == "__main__":
    entrenar_modelo()
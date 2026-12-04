from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd
import joblib

BASE_DIR = Path(__file__).resolve().parent
ARCHIVO_ARTEFACTO = BASE_DIR / "artefacto_gimnasio.pkl"

if not ARCHIVO_ARTEFACTO.exists():
    raise FileNotFoundError(
        f"No se encontró '{ARCHIVO_ARTEFACTO.name}'. "
        "Primero ejecuta 'modelo_gimnasio.py' para entrenar y exportar el modelo."
    )

# Cargar artefacto unificado
artefacto = joblib.load(ARCHIVO_ARTEFACTO)
modelo = artefacto["modelo"]
scaler = artefacto["scaler"]
FEATURES = artefacto["features"]
MESES_VALIDOS = artefacto["meses_validos"]

# Tarifas base del gimnasio (USD) y descuentos alineados al entrenamiento
TARIFA_GENERAL_BASE = 40.00
TARIFA_ESTUDIANTE_BASE = 25.00
DESCUENTO_POR_MESES = {1: 0.00, 6: 0.10, 12: 0.15}


def limpiar_resultados() -> None:
    """Restablece los indicadores visuales cuando ocurre un error de entrada."""
    lbl_clase.config(text="Tarifa Estimada: ---", foreground="#1f2937")
    lbl_prob_e.config(text="Probabilidad Estudiante (E): ---")
    lbl_prob_g.config(text="Probabilidad General (G)   : ---")
    lbl_detalle_cobro.config(
        text="Descuento por plan: ---\nCuota Mensual: $0.00  |  Total a Cobrar: $0.00"
    )
    lbl_alerta.config(text="")


def evaluar_socio(event=None) -> None:
    try:
        edad = int(entry_edad.get().strip())
        meses = int(combo_meses.get())
        promo = 1 if var_promo.get() else 0
        frecuencia = float(entry_frecuencia.get().strip())

        if not (15 <= edad <= 90):
            limpiar_resultados()
            messagebox.showwarning("Edad inválida", "Ingresa una edad entre 15 y 90 años.")
            return

        if meses not in DESCUENTO_POR_MESES:
            limpiar_resultados()
            messagebox.showwarning("Plan inválido", f"Selecciona un plan válido: {MESES_VALIDOS}.")
            return

        if not (0.0 <= frecuencia <= 14.0):
            limpiar_resultados()
            messagebox.showwarning("Frecuencia inválida", "Ingresa visitas por semana entre 0 y 14.")
            return

        # Ingeniería de características idéntica al entrenamiento (7 variables)
        es_joven_25 = 1 if edad <= 25 else 0
        contrato_corto = 1 if meses <= 6 else 0
        frecuencia_alta = 1 if frecuencia >= 2.0 else 0

        datos_nuevo = pd.DataFrame(
            [[edad, es_joven_25, meses, contrato_corto, promo, frecuencia, frecuencia_alta]],
            columns=FEATURES,
        )
        datos_escalados = scaler.transform(datos_nuevo)

        # Predicción de probabilidades [P(General), P(Estudiante)]
        probabilidades = modelo.predict_proba(datos_escalados)[0]
        prob_g = probabilidades[0] * 100
        prob_e = probabilidades[1] * 100
        clase = modelo.predict(datos_escalados)[0]

        # Cálculo de cobro mensual y total
        descuento = DESCUENTO_POR_MESES[meses]
        if clase == 1:
            etiqueta = "TARIFA ESTUDIANTE (E)"
            color = "#15803d"
            cuota_mensual = TARIFA_ESTUDIANTE_BASE * (1 - descuento)
        else:
            etiqueta = "TARIFA GENERAL (G)"
            color = "#1d4ed8"
            cuota_mensual = TARIFA_GENERAL_BASE * (1 - descuento)

        total_contrato = cuota_mensual * meses

        # Alertas operativas para casos límite o fuera de rango de entrenamiento
        avisos = []
        if 40.0 <= prob_e <= 60.0:
            avisos.append("Zona límite: solicitar carné estudiantil antes de facturar.")
        if edad > 45 or frecuencia > 6.0:
            avisos.append("Dato fuera del rango habitual de entrenamiento (extrapolación).")

        # Actualizar interfaz
        lbl_clase.config(text=f"Tarifa Estimada: {etiqueta}", foreground=color)
        lbl_prob_e.config(text=f"Probabilidad Estudiante (E): {prob_e:.2f}%")
        lbl_prob_g.config(text=f"Probabilidad General (G)   : {prob_g:.2f}%")
        lbl_detalle_cobro.config(
            text=(
                f"Descuento por plan ({meses} mes/es): {int(descuento * 100)}%\n"
                f"Cuota Mensual: ${cuota_mensual:.2f}  |  Total a Cobrar: ${total_contrato:.2f}"
            )
        )
        lbl_alerta.config(text="\n".join(avisos))

    except ValueError:
        limpiar_resultados()
        messagebox.showerror(
            "Error de formato", "Verifica que la edad y la frecuencia sean números válidos."
        )


# --- Configuración de la GUI ---
root = tk.Tk()
root.title("Proyecto 9 - Cobro Mensual de Gimnasio")
root.geometry("480x500")
root.resizable(False, False)
root.configure(padx=22, pady=20)

style = ttk.Style()
style.theme_use("clam")

ttk.Label(
    root, text="Estimador de Tarifa y Cobro de Gimnasio", font=("Segoe UI", 13, "bold")
).pack(pady=(0, 15))

frame_inputs = ttk.Frame(root)
frame_inputs.pack(fill="x")
frame_inputs.columnconfigure(0, weight=1)

# Campo 1: Age
ttk.Label(frame_inputs, text="Edad del socio (Age):", font=("Segoe UI", 10)).grid(
    row=0, column=0, sticky="w", pady=7
)
entry_edad = ttk.Entry(frame_inputs, width=16, font=("Segoe UI", 10))
entry_edad.grid(row=0, column=1, sticky="e", pady=7)
entry_edad.insert(0, "21")
entry_edad.focus()

# Campo 2: Contract_period
ttk.Label(frame_inputs, text="Meses del contrato (Contract_period):", font=("Segoe UI", 10)).grid(
    row=1, column=0, sticky="w", pady=7
)
combo_meses = ttk.Combobox(
    frame_inputs, values=MESES_VALIDOS, state="readonly", width=13, font=("Segoe UI", 10)
)
combo_meses.grid(row=1, column=1, sticky="e", pady=7)
combo_meses.current(1)  # 6 meses por defecto

# Campo 3: Avg_class_frequency_total
ttk.Label(frame_inputs, text="Visitas promedio / semana:", font=("Segoe UI", 10)).grid(
    row=2, column=0, sticky="w", pady=7
)
entry_frecuencia = ttk.Entry(frame_inputs, width=16, font=("Segoe UI", 10))
entry_frecuencia.grid(row=2, column=1, sticky="e", pady=7)
entry_frecuencia.insert(0, "3.0")

# Campo 4: Promo_friends
var_promo = tk.BooleanVar(value=True)
ttk.Checkbutton(
    frame_inputs,
    text="Ingresó con promoción o referido (Promo_friends)",
    variable=var_promo,
).grid(row=3, column=0, columnspan=2, sticky="w", pady=10)

ttk.Button(root, text="Estimar Probabilidad y Calcular Cobro", command=evaluar_socio).pack(
    fill="x", pady=12
)

ttk.Separator(root, orient="horizontal").pack(fill="x", pady=8)

frame_salida = ttk.Frame(root)
frame_salida.pack(fill="x", pady=5)

lbl_clase = ttk.Label(frame_salida, text="Tarifa Estimada: ---", font=("Segoe UI", 12, "bold"))
lbl_clase.pack(anchor="w", pady=(0, 6))

lbl_prob_e = ttk.Label(frame_salida, text="Probabilidad Estudiante (E): ---", font=("Segoe UI", 10))
lbl_prob_e.pack(anchor="w", pady=2)

lbl_prob_g = ttk.Label(frame_salida, text="Probabilidad General (G)   : ---", font=("Segoe UI", 10))
lbl_prob_g.pack(anchor="w", pady=2)

lbl_detalle_cobro = ttk.Label(
    frame_salida,
    text="Descuento por plan: ---\nCuota Mensual: $0.00  |  Total a Cobrar: $0.00",
    font=("Segoe UI", 10, "bold"),
    foreground="#1f2937",
)
lbl_detalle_cobro.pack(anchor="w", pady=(10, 4))

lbl_alerta = ttk.Label(
    frame_salida,
    text="",
    font=("Segoe UI", 9, "italic"),
    foreground="#b45309",
)
lbl_alerta.pack(anchor="w", pady=(4, 0))

root.bind("<Return>", evaluar_socio)
root.mainloop()
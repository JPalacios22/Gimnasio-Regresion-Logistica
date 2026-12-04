# Sistema Inteligente de Clasificación Tarifaria y Cobro de Gimnasio

Proyecto de aprendizaje automático (*Machine Learning*) de extremo a extremo que predice la elegibilidad de socios para **Tarifa Estudiante** frente a **Tarifa General** mediante **Regresión Logística balanceada**, e integra una interfaz gráfica de escritorio (`Tkinter`) para simular transacciones, aplicar descuentos por permanencia y emitir alertas operativas en tiempo real.

---

## Documentación del Repositorio

* **[Guía de Instalación y Ejecución (`INSTALACION.md`)](./INSTALACION.md):** Requisitos del entorno, dependencias y orden de ejecución de los scripts.
* **[Reglas de Negocio y Modelo (`REGLAS_DE_NEGOCIO.md`)](./REGLAS_DE_NEGOCIO.md):** Estructura de precios, descuentos por contrato, formulación matemática de la Regla C, ingeniería de características y controles de riesgo.
* **[Informe (`INFORME.md`)](./INFORME.md):** Métricas obtenidas por EL modelo entrenado y conclusiones.

---

## Arquitectura y Estructura del Proyecto

```text
proyecto-gimnasio-ml/
├── modelo_gimnasio.py        # Ingesta/simulación de datos, feature engineering, entrenamiento y exportación
├── gui_gimnasio.py           # Aplicación de escritorio (Tkinter) para simulación de cobro en tiempo real
├── reporte_metricas.py       # Auditoría estadística del dataset, métricas del modelo y generación de gráficos
├── frontera_decision.py      # Visualización 2D de la frontera de decisión (Edad vs. Frecuencia semanal)
├── gym_churn_us.csv          # Dataset base (se genera automáticamente si no existe)
├── artefacto_gimnasio.pkl    # Paquete serializado (modelo, escalador, features y metadatos)
├── README.md                 # Documentación principal del proyecto
├── INSTALACION.md            # Instrucciones de instalación y puesta en marcha
└── REGLAS_DE_NEGOCIO.md      # Definición de tarifas, umbrales y validaciones comerciales
```

---

## Flujo del Pipeline de Machine Learning

1. **Ingesta y Simulación de Datos (`modelo_gimnasio.py`):** Carga `gym_churn_us.csv` mediante `pandas` o sintetiza $n = 4,000$ registros con distribuciones realistas (`numpy.random.default_rng`) si el archivo no está presente.
2. **Construcción de Variable Objetivo e Ingeniería de Características:** Genera la etiqueta `Tarifa_Estudiante` bajo la **Regla C** y extrae 7 variables predictoras (4 base y 3 indicadores binarios de umbral) para capturar saltos no lineales.
3. **Preprocesamiento sin Fuga de Datos (*Data Leakage*):** División estratificada `75% / 25%` (`random_state=42`) y estandarización (`StandardScaler`) ajustada exclusivamente sobre el conjunto de entrenamiento.
4. **Entrenamiento Balanceado:** Ajuste de `LogisticRegression(class_weight="balanced", random_state=42)` para maximizar la sensibilidad (*Recall*) y el equilibrio *F1-Score* sobre la clase minoritaria.
5. **Despliegue en Interfaz Operativa (`gui_gimnasio.py`):** Carga `artefacto_gimnasio.pkl` y ejecuta inferencia probabilística en tiempo real con validaciones de rango, cálculo de cuotas y alertas de verificación documental.

---

## Resumen de Scripts

| Script | Propósito Principal | Salidas Generadas |
| :--- | :--- | :--- |
| `modelo_gimnasio.py` | Entrena y valida el clasificador logístico. | `gym_churn_us.csv`, `artefacto_gimnasio.pkl` |
| `gui_gimnasio.py` | Interfaz gráfica para cotización y cobro en caja. | Predicción en pantalla, cuotas y alertas |
| `reporte_metricas.py` | Genera métricas detalladas y paneles exploratorios. | `reporte_dataset.png`, `reporte_modelo.png` |
| `frontera_decision.py` | Proyecta la frontera de decisión $P = 0.50$ en el plano. | `frontera_decision.png` |
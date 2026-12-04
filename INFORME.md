# Informe Técnico: Sistema Inteligente de Clasificación Tarifaria y Simulación de Cobro en Gimnasios

## 1. Introducción y Objetivo del Proyecto

El presente trabajo implementa una solución integral de aprendizaje automático (*Machine Learning*) orientada a automatizar la asignación de tarifas (**Tarifa General** de `$40.00` vs. **Tarifa Estudiante** de `$25.00`) y simular la facturación comercial en tiempo real para un gimnasio. El sistema abarca desde la ingesta o simulación estadística de datos hasta el despliegue de una interfaz gráfica operativa (`Tkinter`) capaz de tomar decisiones tarifarias, calcular descuentos escalonados por permanencia, detectar anomalías por extrapolación y emitir alertas de verificación documental en caja.

---

## 2. Origen de los Datos y Metodología de Preprocesamiento

### 2.1. Adquisición y Simulación del Dataset
El módulo de entrenamiento (`modelo_gimnasio.py`) verifica la existencia del archivo real `gym_churn_us.csv` y lo carga mediante `pandas`. En caso de no existir en el directorio local, el sistema sintetiza automáticamente **$n = 4,000$ registros** (superando ampliamente el mínimo de $m = 200$) utilizando un generador determinista (`np.random.default_rng(42)`) con distribuciones ajustadas a cada variable:

* **Variables continuas:** Edad (`Age`, distribución normal con $\mu = 29.2$, $\sigma = 3.3$, acotada en $[18, 45]$ años) y frecuencia semanal de asistencia (`Avg_class_frequency_total`, distribución normal con $\mu = 1.88$, $\sigma = 0.97$, acotada en $[0, 6]$ visitas/semana).
* **Variables discretas y categóricas:** Duración del contrato (`Contract_period` $\in \{1, 6, 12\}$ meses con proporciones $55\%$, $21\%$ y $24\%$) e ingreso mediante programa de referidos (`Promo_friends` $\in \{0, 1\}$, con $31\%$ de incidencia).

![Análisis Exploratorio del Dataset](./reporte_dataset.png)
*Figura 1. Distribución de clases generadas, histograma de edad respecto al umbral de 25 años, porcentaje de tarifa estudiante por contrato/referido y dispersión de visitas semanales.*

### 2.2. Construcción de la Variable Objetivo e Ingeniería de Características
La etiqueta binaria `Tarifa_Estudiante` ($1 = \text{Estudiante}$, $0 = \text{General}$) se construyó mediante un modelo probabilístico sigmoide (**Regla C**) que combina efectos lineales y saltos por umbral:

$$z = -1.2 + 2.8 \cdot \mathbb{I}(\text{Age} \le 25) + 1.1 \cdot \mathbb{I}(\text{ContractPeriod} \le 6) + 0.9 \cdot \mathbb{I}(\text{PromoFriends} = 1) + 0.5 \cdot \mathbb{I}(\text{Freq} \ge 2.0) - 0.18(\text{Age} - 24)$$

Para evitar fuga de datos (*data leakage*), el conjunto se dividió de forma estratificada en **75% entrenamiento** ($3,000$ registros) y **25% prueba** ($1,000$ registros, con $598$ socios generales y $402$ estudiantes), ajustando el estandarizador (`StandardScaler`) exclusivamente sobre el subconjunto de entrenamiento.

---

## 3. Métricas Obtenidas por los Modelos Entrenados

Se evaluaron dos iteraciones de Regresión Logística sobre el conjunto de prueba ($25\%$):

1. **Modelo Base (Iteración 1):** Entrenado con 5 variables (`Age`, `Es_Joven_25`, `Contract_period`, `Promo_friends`, `Avg_class_frequency_total`) y pesos uniformes (`class_weight=None`).
2. **Modelo Optimizado Balanceado (Iteración 2):** Incorpora las 7 variables completas alineadas a todos los escalones de la Regla C (`Es_Joven_25`, `Contrato_Corto`, `Frecuencia_Alta`) y compensación de clases (`class_weight="balanced"`).

### 3.1. Comparativa Global de Rendimiento (Conjunto de Prueba - 1,000 socios)

| Métrica de Evaluación | Modelo Base (5 vars, sin balanceo) | Modelo Optimizado (7 vars, `balanced`) | Variación / Impacto |
| :--- | :---: | :---: | :--- |
| **Exactitud (*Accuracy*)** | `71.60%` | `70.30%` | `-1.30 pp` (trade-off esperado al mover umbral) |
| **Precisión (*Precision*)** | `74.79%` | `64.46%` | `-10.33 pp` (mayor cobertura de casos límite) |
| **Sensibilidad (*Recall*)** | `44.28%` | `58.21%` | **`+13.93 pp` de mejora en detección** |
| **Puntaje F1 (*F1-Score*)** | `55.62%` | `61.18%` | **`+5.56 pp` de equilibrio Precision/Recall** |
| **Área bajo la curva (ROC-AUC)** | `0.7498` | `0.7561` | **`+0.0063` en capacidad discriminante** |
| **Pérdida Logarítmica (*Log-Loss*)** | `0.5578` | `0.5616` | `+0.0038` (calibración estable) |

### 3.2. Reporte Detallado por Clase (Modelo Optimizado)

| Clase | Precisión (*Precision*) | Sensibilidad (*Recall*) | Puntaje F1 (*F1-Score*) | Soporte (*Support*) |
| :--- | :---: | :---: | :---: | :---: |
| **General (`0`)** | `0.74` | `0.78` | `0.76` | `598` |
| **Estudiante (`1`)** | `0.64` | `0.58` | `0.61` | `402` |
| **Promedio Macro** | `0.69` | `0.68` | `0.69` | `1000` |
| **Promedio Ponderado** | `0.70` | `0.70` | `0.70` | `1000` |

### 3.3. Pesos Aprendidos e Importancia de Variables (Odds Ratios)

| Variable | Coeficiente Estandarizado | *Odds Ratio* ($\exp(\beta)$) | Interpretación en el Modelo |
| :--- | :---: | :---: | :--- |
| `Es_Joven_25` | `+1.0196` | `2.7720` | Multiplica por `2.77x` los *odds* de tarifa estudiante si $\text{Age} \le 25$. |
| `Contrato_Corto` | `+0.4638` | `1.5901` | Incrementa en `59.0%` los *odds* cuando el plan es de `1` o `6` meses. |
| `Promo_friends` | `+0.3993` | `1.4908` | Incrementa en `49.1%` los *odds* si el socio ingresó por referido. |
| `Frecuencia_Alta` | `+0.1510` | `1.1630` | Aporta un impulso adicional de `16.3%` al superar `2.0` visitas/semana. |
| `Avg_class_frequency_total` | `+0.0892` | `1.0933` | Efecto continuo positivo por cada desviación estándar en asistencia. |
| `Contract_period` | `-0.0774` | `0.9255` | Penalización leve conforme aumenta la duración total del contrato. |
| `Age` | `-0.5805` | `0.5596` | Principal factor de penalización: reduce los *odds* a medida que sube la edad. |
| **Intercepto (Bias)** | `+0.0574` | — | Sesgo base ajustado tras el balanceo de clases. |

![Evaluación del Modelo de Regresión Logística](./reporte_modelo.png)
*Figura 2. Matriz de confusión sobre el conjunto de prueba, curva ROC (AUC = 0.7561), curva Precision-Recall y pesos estandarizados aprendidos por el clasificador.*

### 3.4. Análisis de Resultados
* **Superación del sesgo por umbral:** En el modelo base sin balancear, el corte estándar en $P = 0.50$ castigaba a la clase minoritaria (`Estudiante`), logrando solo un `44.28%` de *Recall*. Al activar `class_weight="balanced"` e incorporar los indicadores binarios faltantes, el *Recall* subió a `58.21%` y el *F1-Score* alcanzó `61.18%`, reduciendo drásticamente los falsos negativos en caja.
* **Límite estadístico irreducible (Error de Bayes):** Debido a que la generación de etiquetas sigue un proceso estocástico (ensayo de Bernoulli sobre probabilidad sigmoide), existe solapamiento natural entre socios con perfiles intermedios, ubicando el techo teórico máximo de separación alrededor de $\text{ROC-AUC} \approx 0.76\text{–}0.78$.

---

## 4. Visualización de la Frontera de Decisión en el Plano

Para inspeccionar geométricamente el comportamiento del clasificador, se proyectó el espacio de decisión sobre las dos variables continuas principales: **Edad del socio (`Age`, eje X)** y **Visitas promedio por semana (`Avg_class_frequency_total`, eje Y)** bajo dos escenarios comerciales contrastantes.

![Frontera de Decisión en el Plano](./frontera_decision.png)
*Figura 3. Frontera de decisión ($P(\text{Estudiante}) = 0.50$, línea discontinua negra) y mapa de probabilidad estimada en el plano Edad vs. Frecuencia Semanal.*

### Interpretación Geométrica de la Frontera
* **Frontera Escalonada (Captura de No Linealidades):** Gracias a las variables binarias `Es_Joven_25` y `Frecuencia_Alta`, el modelo traza quiebres abruptos en lugar de una frontera puramente diagonal: un salto principal en **$\text{Age} = 25$ años** y un escalón secundario en **$\text{Frecuencia} = 2.0$ visitas/semana**.
* **Efecto de Incentivos Comerciales (Escenario A vs. Escenario B):**
  * En el **Escenario A** (contrato de 6 meses y referido activo), la combinación promocional desplaza la frontera $P = 0.50$ hasta el rango de **30 a 31 años** para socios de baja asistencia, y hasta **33–34.5 años** cuando superan las 2 visitas semanales.
  * En el **Escenario B** (contrato anual de 12 meses sin referido), la frontera $P = 0.50$ queda anclada verticalmente sobre **$\text{Age} = 25$**, demostrando que sin incentivos promocionales la elegibilidad depende estrictamente del requisito de edad.
* **Región de Tarifa General ($P < 0.50$):** A partir de los **35 años** en adelante, la penalización lineal por edad domina sobre cualquier combinación promocional, ubicando a los socios en la zona de tarifa general (tonalidades rojizas, $P < 0.15$).

---

## 5. Adaptación Operativa y Simulación en Tiempo Real

El modelo entrenado se desplegó en una aplicación de escritorio (`gui_gimnasio.py`) que traduce la salida probabilística en decisiones comerciales ejecutables:

1. **Asignación Tarifaria Automática:** Clasifica al socio en tiempo real y aplica la cuota base correspondiente (`$25.00` Estudiante o `$40.00` General).
2. **Simulación Financiera del Contrato:** Calcula el descuento comercial según el plazo elegido (`0%` en 1 mes, `10%` en 6 meses y `15%` en 12 meses), entregando la cuota mensual neta y el monto total del contrato.
3. **Banda de Verificación Documental:** Cuando la probabilidad cae en zona de incertidumbre ($40.0\% \le P(\text{Estudiante}) \le 60.0\%$), alerta al operador en pantalla para **solicitar el carné estudiantil vigente** antes de facturar.
4. **Detección de Anomalías por Extrapolación:** Advierte cuando los datos ingresados superan el dominio habitual observado en entrenamiento ($\text{Age} > 45$ o $\text{Frecuencia} > 6.0$).

---

## 6. Conclusiones

1. **La ingeniería de características permite modelar fronteras escalonadas con modelos lineales:** La incorporación explícita de los cortes `Es_Joven_25`, `Contrato_Corto` y `Frecuencia_Alta` permitió que una Regresión Logística capturara saltos no lineales sin sacrificar la interpretabilidad directa mediante *Odds Ratios*.
2. **El balanceo de clases es determinante en aplicaciones comerciales:** Ajustar `class_weight="balanced"` elevó el *Recall* en casi `14` puntos porcentuales (`44.28%` a `58.21%`) y el *F1-Score* a `61.18%`, evitando rechazar injustificadamente a socios elegibles para el beneficio estudiantil.
3. **Empaquetado único garantiza consistencia entre entrenamiento e inferencia:** Serializar el modelo, el escalador y la lista exacta de columnas en `artefacto_gimnasio.pkl` junto con los planes válidos (`[1, 6, 12]` meses) elimina desajustes de esquema y errores de extrapolación silenciosa en la interfaz gráfica.
4. **Hibridación entre Machine Learning y reglas de negocio:** En procesos de cobro real, combinar la predicción probabilística con alertas en bandas de incertidumbre ($40\%\text{–}60\%$) protege los ingresos del gimnasio ante falsos positivos y agiliza la atención al cliente.
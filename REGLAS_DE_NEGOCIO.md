# Reglas de Negocio y Lógica del Modelo

Este documento especifica las políticas tarifarias, los descuentos comerciales, la formulación matemática utilizada para etiquetar el conjunto de datos y los controles operativos implementados en la interfaz de usuario.

---

## 1. Esquema Tarifario Base

El sistema clasifica a cada nuevo socio en una de dos categorías tarifarias mensuales (expresadas en USD):

| Clase Predicha | Código | Categoría Tarifaria | Cuota Base Mensual | Beneficio sobre Tarifa General |
| :---: | :---: | :--- | :---: | :---: |
| `0` | `G` | **Tarifa General** | `$40.00` | Tarifa estándar (0%) |
| `1` | `E` | **Tarifa Estudiante** | `$25.00` | Descuento preferencial del **37.5%** |

---

## 2. Descuentos Escalonados por Duración de Contrato

Los planes disponibles están sincronizados estrictamente con los plazos observados durante el entrenamiento (`[1, 6, 12]` meses) para evitar extrapolaciones fuera de dominio:

| Plazo del Contrato | Descuento por Permanencia | Cuota Mensual General (`G`) | Total Contrato General (`G`) | Cuota Mensual Estudiante (`E`) | Total Contrato Estudiante (`E`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **1 mes** | `0%` | `$40.00` | `$40.00` | `$25.00` | `$25.00` |
| **6 meses** | `10%` | `$36.00` | `$216.00` | `$22.50` | `$135.00` |
| **12 meses** | `15%` | `$34.00` | `$408.00` | `$21.25` | `$255.00` |

**Fórmulas de facturación aplicadas en `gui_gimnasio.py`:**

$$\text{Cuota Mensual} = \text{Tarifa Base} \times (1 - \text{Descuento})$$

$$\text{Total a Cobrar} = \text{Cuota Mensual} \times \text{Meses del Contrato}$$

---

## 3. Regla C: Generación Probabilística de Elegibilidad

Para simular un comportamiento realista con solapamiento natural entre perfiles de socios, la variable objetivo `Tarifa_Estudiante` se construye mediante una función logística (**Regla C**) que combina factores demográficos, promocionales y de hábito de asistencia:

$$z = -1.2 + 2.8 \cdot \mathbb{I}(\text{Age} \le 25) + 1.1 \cdot \mathbb{I}(\text{Contract\_period} \le 6) + 0.9 \cdot \mathbb{I}(\text{Promo\_friends} = 1) + 0.5 \cdot \mathbb{I}(\text{Freq} \ge 2.0) - 0.18(\text{Age} - 24)$$

$$P(\text{Estudiante} = 1) = \frac{1}{1 + e^{-z}}$$

### Criterios de Impulso y Penalización
* **Umbral de edad joven ($\le 25$ años):** Aporta el mayor incremento positivo ($+2.8$ en log-odds), reflejando el perfil universitario estándar.
* **Penalización continua por edad:** Cada año por encima de los 24 años reduce el puntaje linealmente ($-0.18$ por año).
* **Contratos cortos ($\le 6$ meses):** Incrementa la probabilidad ($+1.1$), dado que los estudiantes prefieren compromisos semestrales o mensuales.
* **Programa de referidos (`Promo_friends = 1`):** Aporta $+0.9$, capturando la dinámica de inscripción grupal entre compañeros.
* **Frecuencia de asistencia alta ($\ge 2.0$ visitas/semana):** Suma $+0.5$ al puntaje de elegibilidad.

---

## 4. Variables del Modelo (Ingeniería de Características)

Para permitir que la Regresión Logística capture los escalones no lineales de la Regla C sin perder interpretabilidad, el modelo opera sobre **7 variables**:

1. `Age` *(continua)*: Edad del socio en años.
2. `Es_Joven_25` *(binaria)*: `1` si $\text{Age} \le 25$, `0` en caso contrario.
3. `Contract_period` *(discreta)*: Duración del plan en meses (`1`, `6` o `12`).
4. `Contrato_Corto` *(binaria)*: `1` si $\text{Contract\_period} \le 6$, `0` en caso contrario.
5. `Promo_friends` *(binaria)*: `1` si ingresó por referido/promoción, `0` en caso contrario.
6. `Avg_class_frequency_total` *(continua)*: Promedio de visitas semanales al gimnasio.
7. `Frecuencia_Alta` *(binaria)*: `1` si $\text{Avg\_class\_frequency\_total} \ge 2.0$, `0` en caso contrario.

---

## 5. Validaciones y Controles de Riesgo Operativo en Caja

La interfaz gráfica (`gui_gimnasio.py`) incorpora tres capas de control para prevenir errores humanos y pérdidas por falsos positivos:

1. **Validación estricta de entradas:**
   * **Edad:** Rango permitido de `15` a `90` años.
   * **Frecuencia semanal:** Rango permitido de `0.0` a `14.0` visitas/semana.
   * **Plazo:** Selección bloqueada únicamente a `[1, 6, 12]` meses.
   * Ante cualquier error de formato o rango, la interfaz limpia los resultados previos para evitar confusiones con cotizaciones anteriores.
2. **Banda de Verificación Documental (Zona Límite):**
   * Si la probabilidad estimada cae en el intervalo **$40.0\% \le P(\text{Estudiante}) \le 60.0\%$**, el sistema emite una alerta preventiva:
     > *"Zona límite: solicitar carné estudiantil antes de facturar."*
3. **Alerta de Extrapolación (Detección de Anomalías):**
   * Si se ingresan valores fuera del rango habitual observado en el dataset de entrenamiento ($\text{Age} > 45$ o $\text{Frecuencia} > 6.0$), el sistema advierte que la predicción corresponde a una extrapolación estadística:
     > *"Dato fuera del rango habitual de entrenamiento (extrapolación)."*
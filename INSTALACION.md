# Guía de Instalación y Ejecución

## 1. Requisitos Previos

* **Python:** Versión **3.10** o superior.
* **Sistema Operativo:** Windows, Linux o macOS.
* **Soporte gráfico (`Tkinter`):** Incluido por defecto en instalaciones estándar de Python en Windows y macOS. En distribuciones Linux basadas en Debian/Ubuntu/Mint, verifica que esté instalado:
  ```bash
  sudo apt update && sudo apt install -y python3-tk
  ```

---

## 2. Clonar el Repositorio y Crear Entorno Virtual

```bash
git clone <URL_DE_TU_REPOSITORIO>
cd <NOMBRE_DE_LA_CARPETA>
```

Crea y activa un entorno virtual aislado:

* **En Linux / macOS:**
  ```bash
  python3 -m venv venv
  source venv/bin/activate
  ```
* **En Windows (PowerShell):**
  ```powershell
  python -m venv venv
  .\venv\Scripts\Activate.ps1
  ```

---

## 3. Instalación de Dependencias

Instala las librerías científicas y de visualización necesarias:

```bash
pip install numpy pandas scikit-learn joblib matplotlib
```

*(Opcional)* Si deseas guardar el archivo `requirements.txt` en tu repositorio:

```bash
pip freeze > requirements.txt
```

---

## 4. Orden de Ejecución

### Paso 1: Entrenar el modelo y generar artefactos (Obligatorio)
Ejecuta primero el script de entrenamiento para generar el dataset (si no existe) y serializar el modelo junto con su escalador en `artefacto_gimnasio.pkl`:

```bash
python modelo_gimnasio.py
```

### Paso 2: Iniciar la interfaz gráfica de cobro
Una vez creado `artefacto_gimnasio.pkl`, lanza la aplicación de escritorio:

```bash
python gui_gimnasio.py
```

### Paso 3: Generar reportes métricos y gráficos (Opcional)
Para exportar las gráficas de análisis exploratorio, matriz de confusión, curvas ROC/Precision-Recall y la frontera de decisión en formato `.png`:

```bash
python reporte_metricas.py
python frontera_decision.py
```

---

## 5. Solución de Problemas Frecuentes

* **`FileNotFoundError: No se encontró 'artefacto_gimnasio.pkl'`:** Ocurre al abrir `gui_gimnasio.py` o `reporte_metricas.py` sin haber entrenado previamente el modelo. Ejecuta `python modelo_gimnasio.py` primero.
* **Incompatibilidad de versiones en `joblib`:** El artefacto almacena la clave `sklearn_version`. Si actualizas `scikit-learn` en tu entorno, vuelve a ejecutar `python modelo_gimnasio.py` para regenerar `artefacto_gimnasio.pkl`.
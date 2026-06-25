# Predicción del alquiler residencial en España mediante variables económicas

## Contexto del problema

El acceso a la vivienda se ha convertido en uno de los principales retos económicos en España. La evolución del alquiler no siempre sigue el crecimiento salarial, generando diferencias importantes entre ciudades y afectando a la capacidad adquisitiva de la población.

Este proyecto propone una herramienta predictiva capaz de estimar el precio del alquiler de una vivienda de 1 habitación en el centro urbano utilizando variables salariales, demográficas y económicas.

El objetivo no es sustituir plataformas inmobiliarias, sino ofrecer una herramienta exploratoria que ayude a comprender cómo determinados factores pueden influir en el precio del alquiler.

---

## Objetivo

Desarrollar un modelo de Machine Learning capaz de predecir el alquiler mensual de una vivienda de una habitación en el centro de ciudades españolas.

Variable objetivo:

```python
rent_1br_city_center_eur
```

---

## Dataset

Acerca del conjunto de datos:
España: Coste de la vida frente al salario medio por ciudad (2010-2024)

Descripción general
Este conjunto de datos de panel abarca 50 ciudades españolas de las 17 comunidades autónomas , desde 2010 hasta 2024, generando 750 filas de datos longitudinales. Se basa en la Encuesta Anual de Estructura Salarial del INE , la principal publicación oficial de estadísticas salariales de España, complementada con datos de coste de la vida de Numbeo para 23 ciudades observadas directamente.

España presenta un ejemplo elocuente de estancamiento salarial seguido de recuperación: durante el período de austeridad de 2010-2014, los salarios se congelaron prácticamente por completo; el crecimiento del SMI (salario mínimo) se aceleró drásticamente a partir de 2019 (+85% entre 2018 y 2024); y las extremas disparidades regionales del país —Madrid y el País Vasco entre un 25% y un 28% por encima de la media nacional, Extremadura y la Andalucía rural un 20% por debajo— se han mantenido obstinadamente persistentes a lo largo de los 15 años.

Fuente:
https://www.kaggle.com/datasets/franekwodarczyk/spain-cost-of-living-vs-salary-2010-2024

Periodo analizado:
2010–2024

Cobertura aproximada:
50 ciudades españolas

Variables utilizadas:

* salario bruto medio mensual;
* salario bruto mediano;
* salario neto mensual;
* población aproximada;
* inflación anual;
* alquiler centro ciudad;
* alquiler fuera del centro;
* coste de vida;
* ratio alquiler/salario.

---

## Estructura del repositorio

```text
Proyecto-Final/
├── README.md
├── requirements.txt
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_preprocesamiento.ipynb
│   └── 03_modelado.ipynb
├── src/
├── models/
├── assets/
└── app/
```

---
## Ciclo de vida del proyecto

El proyecto sigue un flujo completo de analítica y Machine Learning orientado a producto.

```text
Definición del problema
↓
Obtención y comprensión de datos
↓
Preprocesamiento
↓
Análisis exploratorio (EDA)
↓
Entrenamiento y comparación de modelos
↓
Evaluación y selección del modelo
↓
Persistencia del modelo
↓
Despliegue en Streamlit
↓
Interacción del usuario
↓
Mejora continua
```

### Etapas implementadas

**1. Definición del problema**
Estimación del precio del alquiler residencial utilizando variables económicas y demográficas.

**2. Preparación de datos**
Carga, limpieza, validación y transformación del dataset.

**3. Exploración de datos (EDA)**
Identificación de relaciones, tendencias y patrones relevantes.

**4. Modelado**
Entrenamiento de distintos algoritmos de regresión y selección del mejor modelo.

**5. Evaluación**
Comparación mediante métricas de error y capacidad explicativa.

**6. Producto final**
Desarrollo de una aplicación interactiva en Streamlit para realizar simulaciones y visualizar resultados.

**7. Evolución futura**
Posibilidad de incorporar nuevas fuentes de datos y ampliar el alcance del modelo.

## Metodología

### 1. Exploración de datos (EDA)

Se realizó análisis exploratorio para:

* validar calidad del dataset;
* estudiar relaciones entre variables;
* identificar tendencias temporales;
* detectar posibles problemas de calidad.

Principales hallazgos:

* el alquiler muestra tendencia creciente;
* existe relación positiva entre salario y alquiler;
* determinadas variables económicas presentan correlación relevante.

---

### 2. Preprocesamiento

Acciones realizadas:

* eliminación de duplicados;
* normalización de texto;
* validación de calidad;
* preparación del dataset;

Feature engineering:

* creación de `salary_to_national_ratio`.

Se generó la variable salary_to_national_ratio para representar el posicionamiento relativo del salario medio de cada ciudad respecto al salario nacional.

Transformaciones:

* `OneHotEncoder` para variables categóricas;
* `StandardScaler` para variables numéricas.

---

### 3. Modelado

Se aplicó una división temporal:

* entrenamiento → 2010–2021
* evaluación → 2022–2024

Modelos evaluados:

* Regresión lineal
* Ridge Regression
* Random Forest Regressor
* Gradient Boosting Regressor

Criterio principal de selección:

MAE (Mean Absolute Error).

---

## Resultados

Modelo seleccionado:

**Random Forest**

| Métrica | Resultado |
| ------- | --------: |
| MAE     |   91.29 € |
| RMSE    |  101.53 € |
| R²      |    0.6911 |

Interpretación:

El modelo presenta un error medio aproximado de 91 € mensuales.

Además, el valor RMSE próximo al MAE sugiere una distribución relativamente estable del error y ausencia de dependencia excesiva de errores extremos.

El modelo consigue explicar aproximadamente el 69% de la variabilidad observada utilizando únicamente variables económicas y demográficas.

---

## Producto final

Se desarrolló una aplicación interactiva en Streamlit que permite:

* seleccionar ciudad;
* modificar variables económicas;
* generar estimaciones en tiempo real;
* visualizar resultados del modelo.

---

## Ejecución

### Crear entorno

```bash
python -m venv .venv
```

### Instalar dependencias

```bash
pip install -r requirements.txt
```

### Entrenar modelo

```bash
python -m src.train_model
```

### Ejecutar aplicación

```bash
streamlit run app/streamlit_app.py
```

---

## Limitaciones

El modelo no contempla variables potencialmente relevantes como:

* presión turística;
* oferta de vivienda;
* tipos de interés;
* regulación local;
* factores urbanísticos.

---

## Mejoras futuras

* incorporar nuevas fuentes externas;
* añadir modelos avanzados;
* desplegar aplicación online.
* mapas interactivos

---

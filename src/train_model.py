# ==========================
# IMPORTAR LIBRERÍAS
# ==========================

import json # Guardar información en formato JSON
import joblib # Guardar y cargar modelos entrenados
import numpy as np # Operaciones matemáticas
import pandas as pd # Trabajar con tablas
from sklearn.compose import ColumnTransformer # Transformaciones distintas según tipo de columna
from sklearn.preprocessing import OneHotEncoder, StandardScaler # Transformaciones previas al modelo
from sklearn.pipeline import Pipeline # Encadenar pasos automáticamente
from sklearn.linear_model import LinearRegression, Ridge # Modelos candidatos
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor # Modelos candidatos
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score# Métricas de evaluación

from .config import FEATURES, TARGET, PROCESSED_DATA_PATH, MODEL_PATH, METRICS_PATH,TRAIN_YEAR_CUTOFF # Configuracion centralizada 




# ==========================
# ENTRENAR Y EVALUAR
# ==========================

def train_and_evaluate():

    # --------------------------
    # CARGAR DATOS
    # --------------------------

    df = pd.read_csv(PROCESSED_DATA_PATH)
    X = df[FEATURES] # Variables entrada
    y = df[TARGET] # Variable objetivo

    # --------------------------
    # DIVISIÓN TEMPORAL
    # --------------------------

    # Entrenar solo con
    # años hasta 2021
    train_mask = df['year'] <= TRAIN_YEAR_CUTOFF
    # Datos entrenamiento x_train, y_train datos evaluación x_test, y_test
    X_train, X_test = X[train_mask], X[~train_mask]
    y_train, y_test = y[train_mask], y[~train_mask]

    # --------------------------
    # IDENTIFICAR TIPOS
    # --------------------------
    cat_cols = X.select_dtypes(include='object').columns.tolist() # Columnas texto
    num_cols = [c for c in X.columns if c not in cat_cols] # Columnas numéricas

    # --------------------------
    # PREPROCESAMIENTO
    # --------------------------
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), num_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore'), cat_cols),
        ]
    )
    # --------------------------
    # MODELOS CANDIDATOS
    # --------------------------
    candidate_models = {
        'LinearRegression': LinearRegression(),
        'Ridge': Ridge(alpha=10),
        'RandomForest': RandomForestRegressor(
            n_estimators=300, random_state=42, min_samples_leaf=3
        ),
        'GradientBoosting': GradientBoostingRegressor(random_state=42),
    }
    # --------------------------
    # VARIABLES RESULTADO
    # --------------------------
    results = []
    best_model_name = None
    best_pipeline = None
    best_mae = float('inf')

    for name, model in candidate_models.items():
        # Crear flujo completo
        pipeline = Pipeline([
            ('preprocessor', preprocessor),
            ('model', model),
        ])
        # Aprender patrones
        pipeline.fit(X_train, y_train)
        # Generar predicción
        y_pred = pipeline.predict(X_test)

        # ----------------------
        # CALCULAR MÉTRICAS
        # ----------------------
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        # Guardar resultados
        results.append({
            'model': name,
            'MAE': round(float(mae), 2),
            'RMSE': round(float(rmse), 2),
            'R2': round(float(r2), 4),
        })

        # ----------------------
        # GUARDAR MEJOR
        # ----------------------
        if mae < best_mae:
            best_mae = mae
            best_model_name = name
            best_pipeline = pipeline
    # --------------------------
    # CREAR CARPETA
    # --------------------------    
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    # --------------------------
    # GUARDAR MODELO
    # --------------------------
    joblib.dump(best_pipeline, MODEL_PATH)

    # --------------------------
    # GUARDAR MÉTRICAS
    # --------------------------
    metrics = pd.DataFrame(results).sort_values('MAE')
    metrics.to_csv(METRICS_PATH, index=False)

    # --------------------------
    # GUARDAR INFORMACIÓN
    # --------------------------
    with open(MODEL_PATH.parent / 'model_info.json', 'w', encoding='utf-8') as f:
        json.dump({
            'target': TARGET,
            'features': FEATURES,
            'best_model': best_model_name,
            'train_years': '2010-2021',
            'test_years': '2022-2024',
            'metrics': results,
        }, f, indent=2, ensure_ascii=False)

    return metrics # Devolver resultados

# ==========================
# EJECUCIÓN DIRECTA
# ==========================
if __name__ == '__main__':
    print(train_and_evaluate())

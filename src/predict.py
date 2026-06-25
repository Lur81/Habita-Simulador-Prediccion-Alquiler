# ==========================
# IMPORTAR LIBRERÍAS
# ==========================

# Cargar modelos guardados
import joblib
# Crear tablas para entrada
import pandas as pd
# Importar configuración del proyecto
#
# MODEL_PATH:
# ruta al modelo guardado
#
# FEATURES:
# lista oficial de variables entrada
from .config import MODEL_PATH, FEATURES

# ==========================
# CARGAR MODELO
# ==========================

def load_model(path=MODEL_PATH):
    return joblib.load(path)   # Recupera el modelo entrenado desde el archivo .pkl

# ==========================
# HACER PREDICCIÓN
# ==========================
def predict_rent(input_data: dict) -> float:
    model = load_model()  # Cargar modelo
    X = pd.DataFrame([input_data])[FEATURES] # Convertir entrada dict → DataFrame y seleccionar columnas oficiales
    prediction = model.predict(X)[0]  # Realizar predicción
    return round(float(prediction), 2) # Devolver resultado con dos decimales

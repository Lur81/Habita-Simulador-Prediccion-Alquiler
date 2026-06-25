# ==========================
# IMPORTAR LIBRERÍAS
# ==========================

import pandas as pd # Trabajar con tablas
from .config import RAW_DATA_PATH, PROCESSED_DATA_PATH # Importar rutas configuradas desde config.py

# ==========================
# CARGAR DATOS RAW
# ==========================

def load_raw_data(path=RAW_DATA_PATH):
    return pd.read_csv(path) # Leer CSV original

# ==========================
# LIMPIAR DATOS
# ==========================
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df_clean = df.drop_duplicates().copy() # Eliminar filas duplicadas copy() evita modificar el original
    for col in df_clean.select_dtypes(include='object').columns:  # Recorrer columnas texto
        df_clean[col] = df_clean[col].astype(str).str.strip() # Convertir a texto eliminar espacios " Madrid " → "Madrid"
    return df_clean # Devolver versión limpia

# ==========================
# GUARDAR DATOS PROCESADOS
# ==========================
def save_processed_data(df: pd.DataFrame, path=PROCESSED_DATA_PATH):
    path.parent.mkdir(parents=True, exist_ok=True) # Crear carpeta si no existe
    df.to_csv(path, index=False)  # Guardar CSV limpio
# ==========================
# PIPELINE COMPLETA
# ==========================
def build_processed_dataset():
    df = load_raw_data() # 1. Cargar datos
    df_clean = clean_data(df) # 2. Limpiar datos
    save_processed_data(df_clean) # 3. Guardar datos procesados
    return df_clean # 4. Devolver resultado

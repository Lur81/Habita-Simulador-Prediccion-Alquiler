# ==========================
# IMPORTAR LIBRERÍA
# ==========================

#pathlib para trabajar con rutas de forma segura y multiplataforma
from pathlib import Path

# ==========================
# ENCONTRAR CARPETA RAÍZ
# ==========================

# __file__ = archivo actual
# resolve() = ruta absoluta
# parents[1] = subir dos niveles

ROOT_DIR = Path(__file__).resolve().parents[1]

# ==========================
# RUTAS DEL PROYECTO
# ==========================

RAW_DATA_PATH = ROOT_DIR / 'data' / 'raw' / 'spain_col_salary_longitudinal_2010_2024.csv' # Dataset original
PROCESSED_DATA_PATH = ROOT_DIR / 'data' / 'processed' / 'housing_salary_clean.csv' # Dataset limpio
MODEL_PATH = ROOT_DIR / 'models' / 'rent_predictor.pkl' # Modelo entrenado
METRICS_PATH = ROOT_DIR / 'models' / 'metrics.csv'# Métricas
LOGO_PATH = ROOT_DIR / 'assets' / 'logo.png' # Logo

# ==========================
# VARIABLE OBJETIVO
# ==========================

TARGET = 'rent_1br_city_center_eur'

# ==========================
# VARIABLES DEL MODELO
# ==========================
FEATURES = [
    'year', 'city', 'region_comunidad', 'city_tier', 'population_approx',
    'avg_salary_gross_eur_monthly', 'median_salary_gross_eur_monthly', 'net_salary_eur_monthly',
    'national_avg_gross_eur_monthly', 'national_smi_monthly_eur',
    'salary_to_national_ratio', 'cpi_annual_pct'
]

TRAIN_YEAR_CUTOFF = 2021
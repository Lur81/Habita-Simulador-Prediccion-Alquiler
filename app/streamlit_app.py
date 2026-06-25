# ==========================
# IMPORTAR LIBRERÍAS
# ==========================

import sys
from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px
from datetime import datetime
from PIL import Image

# ==========================
# CONFIGURAR RUTA PROYECTO
# ==========================

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT_DIR))

# ==========================
# IMPORTAR CÓDIGO PROPIO
# ==========================

from src.config import PROCESSED_DATA_PATH, METRICS_PATH, FEATURES, LOGO_PATH
from src.predict import load_model

# ==========================
# CONFIGURAR APP
# ==========================

st.set_page_config(page_title='Habita · Simulador de alquiler', layout='wide')

# ==========================
# CSS GLOBAL
# ==========================

st.markdown("""
<style>
.stApp {
    background-color: #FFFFFF;
    color: #111111 !important;
}
.block-container { padding-top: 4rem; padding-bottom: 2rem; max-width: 1200px; }

h1, h2, h3, h4, h5, h6 {
    font-family: sans-serif;
    color: #111111 !important;
    letter-spacing: -0.02em;
}
h1 { font-size: 2.8rem; font-weight: 700; margin-bottom: 0.25rem; color: #082D63 !important; }
h2 { font-size: 1.8rem; font-weight: 700; margin-top: 1.25rem; margin-bottom: 1.25rem; color: #082D63 !important; }
h3 { font-size: 1.3rem; font-weight: 600; }

p, li, span, div, label {
    font-family: sans-serif;
}

[data-testid="stMetric"] {
    border: 2px solid rgba(91, 149, 203, 0.50) !important;
    border-radius: 14px !important;
    background: rgba(91, 149, 203, 0.10) !important;
    padding: 16px 20px;
    text-align: center !important;
}
[data-testid="stMetric"] * {
    color: #111111 !important;
    text-align: center !important;
}
[data-testid="stMetricLabel"] {
    color: #111111 !important;
    display: flex !important;
    justify-content: center !important;
    align-items: center !important;
}
[data-testid="stMetricValue"] {
    color: #111111 !important;
    display: flex !important;
    justify-content: center !important;
}
[data-testid="stMetricDelta"] { color: #111111 !important; }

[data-testid="stExpander"] * {
    color: #111111 !important;
}

[data-testid="stSelectbox"],
[data-testid="stNumberInput"],
[data-testid="stNumberInput"] input,
[data-testid="stNumberInput"] button,
[data-testid="stSlider"] {
    background: #FFFFFF !important;
}
[data-testid="stSelectbox"] *,
[data-testid="stNumberInput"] *,
[data-testid="stSlider"] * {
    color: #222222 !important;
}

[data-testid="stSlider"] div:has(> div[role="slider"]) {
    background: #2C6FAF !important;
}
[data-testid="stSlider"] div[role="slider"] {
    background-color: #2C6FAF !important;
    border-color: #2C6FAF !important;
    box-shadow: 0 1px 4px rgba(0,0,0,0.12) !important;
}
[data-testid="stNumberInput"] svg {
    color: #222222 !important;
    fill: #222222 !important;
}

[data-baseweb="select"] > div,
[data-baseweb="select"] input {
    background: #FFFFFF !important;
}

[data-baseweb="popover"] {
    background: #FFFFFF !important;
}
[data-baseweb="popover"] [role="listbox"],
[data-baseweb="popover"] ul {
    background: #FFFFFF !important;
}
[data-baseweb="popover"] li[role="option"],
div[data-baseweb="select"] [role="option"],
li[role="option"] {
    color: #111111 !important;
    background: #FFFFFF !important;
}
li[role="option"]:hover,
li[role="option"][aria-selected="true"] {
    background: #E0EDF7 !important;
}

[data-testid="stDataFrame"] {
    border-radius: 12px;
    border: 1px solid #AAAAAA;
    overflow: hidden;
    background: rgba(255, 255, 255, 0.50) !important;
}

.stPlotlyChart {
    border: 2px solid #5B95CB !important;
    border-radius: 14px !important;
    background: rgba(91, 149, 203, 0.10) !important;
}

hr { margin-top: 3rem; margin-bottom: 1rem; border-color: #CCCCCC; }

.city-badge {
    display: inline-block;
    background: #C8D8F0;
    color: #1A3A6A;
    padding: 4px 16px;
    border-radius: 20px;
    font-size: 0.8rem;
    font-weight: 600;
    margin-top: 10px;
}
.value-lg {
    font-size: 1.5rem;
    font-weight: 600;
    color: #111111;
    margin-top: 0.25rem;
    margin-bottom: 1rem;
}
.value-xl {
    font-size: 2.8rem;
    font-weight: 700;
    color: #111111;
    line-height: 1.1;
}
.label-sm {
    font-size: 0.8rem;
    color: #222222;
    font-weight: 600;
    margin-bottom: 0.15rem;
}

[data-testid="stHtml"]:has(#sim-outer-start) + [data-testid="stVerticalBlock"] {
    border: 2px solid rgba(91, 149, 203, 0.50) !important;
    border-radius: 14px !important;
    background: rgba(91, 149, 203, 0.10) !important;
    padding: 12px;
    margin-bottom: 1rem;
}

[data-testid="stHtml"]:has(#sim-outer-start) + [data-testid="stVerticalBlock"] [data-testid="stVerticalBlockBorderWrapper"] {
    border: 2px solid rgba(91, 149, 203, 0.50) !important;
    border-radius: 12px !important;
    background: #FFFFFF !important;
    padding: 16px;
}


</style>
""", unsafe_allow_html=True)

# ==========================
# CARGAR DATOS
# ==========================

df = pd.read_csv(PROCESSED_DATA_PATH)
metrics = pd.read_csv(METRICS_PATH)
model = load_model()
best_mae = metrics.iloc[0]['MAE']

# ==========================
# SECCIÓN 1 · HERO
# ==========================

logo = Image.open(LOGO_PATH)
col_logo, col_title = st.columns([1, 5])
with col_logo:
    st.image(logo, width=150)
with col_title:
    st.markdown("<h1 style='margin-bottom:0;'>Simulador económico<br>del alquiler residencial en España</h1>", unsafe_allow_html=True)

st.markdown("<p style='color:#666666;margin-bottom:2rem;'>Explora cómo variables económicas afectan al acceso a la vivienda.</p>", unsafe_allow_html=True)

avg_ratio = (df['rent_1br_city_center_eur'] / df['net_salary_eur_monthly']).mean()

k1, k2, k3, k4 = st.columns(4)

with k1:
    st.metric("🏙 Ciudades", df["city"].nunique())

with k2:
    st.metric("📅 Años analizados", f"{df['year'].min()}–{df['year'].max()}")

with k3:
    st.metric("🏠 Precisión media", f"±{best_mae:.0f} €")

with k4:
    st.metric("💶 Ratio alquiler/salario", f"{avg_ratio:.0%}")

# ==========================
# SECCIÓN 2 · CONTEXTO
# ==========================

st.markdown("<h2 style='font-weight:700;'>Contexto</h2>", unsafe_allow_html=True)

with st.container():
    st.markdown("<p style='color:#666666;margin-bottom:1.5rem;'>Evolución del alquiler medio en España (2010–2024)</p>", unsafe_allow_html=True)

    rent_year = df.groupby("year")["rent_1br_city_center_eur"].mean().reset_index()
    fig = px.line(rent_year, x="year", y="rent_1br_city_center_eur")
    fig.update_traces(line=dict(color='#4EA1FF', width=2.5))
    fig.update_layout(
        yaxis_title="Alquiler medio (€/mes)",
        xaxis_title="Año",
        height=320,
        margin=dict(t=10, b=30, l=50, r=20),
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#222222', family="-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif"),
        xaxis=dict(
            showgrid=False,
            tickfont=dict(color='#222222', size=12),
            title_font=dict(color='#222222', size=13),
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor='#E0E0E0',
            tickfont=dict(color='#222222', size=12),
            title_font=dict(color='#222222', size=13),
        ),
        hovermode='x unified',
    )
    st.plotly_chart(fig, use_container_width=True, theme=None)

# ==========================
# SECCIÓN 3 · SIMULADOR
# ==========================

st.markdown("<h2>Simulador</h2>", unsafe_allow_html=True)
st.markdown("<p style='color:#555555;font-size:0.9rem;margin-top:-0.3rem;margin-bottom:1.5rem;'>💡 Ajusta los parámetros para simular diferentes escenarios económicos y observa cómo afectan al precio estimado del alquiler.</p>", unsafe_allow_html=True)

current_year = datetime.now().year

default_city = sorted(df['city'].unique())[0]
default_city_row = df[df['city'] == default_city].sort_values('year').iloc[-1]
default_salary = int(default_city_row["avg_salary_gross_eur_monthly"])

city_tier_labels = {
    "city_small": "Pequeña", "city_medium": "Mediana",
    "city_large": "Grande", "capital": "Capital",
}

st.html('<div id="sim-outer-start" style="display:none"></div>')

with st.container():

    col1, col2, col3 = st.columns(3)

    with col1:
        with st.container(border=True):
            st.markdown("<p style='font-weight:700;margin-bottom:0.25rem;'>Ciudad</p>", unsafe_allow_html=True)
            city = st.selectbox("Ciudad", sorted(df['city'].unique()), label_visibility="collapsed")
            d_comunidad = st.empty()
            d_poblacion = st.empty()
            d_badge = st.empty()

    with col2:
        with st.container(border=True):
            st.markdown("<p style='font-weight:700;margin-bottom:0.25rem;'>Salario bruto (€/mes)</p>", unsafe_allow_html=True)
            avg_salary = st.number_input(
                "Salario bruto (€/mes)",
                min_value=500, max_value=10000,
                value=default_salary,
                step=50,
                label_visibility="collapsed",
            )
            d_neto = st.empty()
            d_inflacion = st.empty()

    with col3:
        with st.container(border=True):
            st.markdown("<p style='font-weight:700;margin-bottom:0.25rem;'>Año</p>", unsafe_allow_html=True)
            year = st.slider("Año", min_value=2010, max_value=current_year + 2, value=current_year, label_visibility="collapsed")
            d_escenario = st.empty()

    city_history = df[df["city"] == city].sort_values("year")
    city_row = city_history.iloc[-1]
    future_gap = max(0, year - city_history["year"].max())

    salary_growth = city_history["avg_salary_gross_eur_monthly"].pct_change().mean()
    inflation_growth = city_history["cpi_annual_pct"].diff().mean()
    population_growth = city_history["population_approx"].pct_change().mean()

    median_ratio = city_row['median_salary_gross_eur_monthly'] / city_row['avg_salary_gross_eur_monthly']
    net_ratio = city_row['net_salary_eur_monthly'] / city_row['avg_salary_gross_eur_monthly']

    city_tier = city_row['city_tier']
    region = city_row['region_comunidad']
    population = int(city_row['population_approx'] * (1 + population_growth) ** future_gap)

    median_salary = int(avg_salary * median_ratio)
    net_salary = int(avg_salary * net_ratio)
    cpi = round(city_row["cpi_annual_pct"] + (inflation_growth * future_gap), 2)
    cpi = max(0, cpi)

    d_comunidad.markdown(f"<div class='label-sm'>Comunidad autónoma</div><div class='value-lg'>{region}</div>", unsafe_allow_html=True)
    d_poblacion.markdown(f"<div class='label-sm'>Población proyectada</div><div class='value-lg'>{population:,} hab.</div>", unsafe_allow_html=True)
    d_badge.markdown(f"<span class='city-badge'>{city_tier_labels.get(city_tier, city_tier)}</span>", unsafe_allow_html=True)

    d_neto.markdown(f"<div class='label-sm'>Salario neto</div><div class='value-lg'>{net_salary:,.0f} €</div>", unsafe_allow_html=True)
    d_inflacion.markdown(f"<div class='label-sm'>Inflación</div><div class='value-lg'>{cpi:.1f}%</div>", unsafe_allow_html=True)

    d_escenario.markdown(f"<div class='label-sm'>Escenario de predicción</div><div style='font-size:2rem;font-weight:700;color:#111;'>{year}</div>", unsafe_allow_html=True)

# ==========================
# VARIABLES EXTRA
# ==========================

national_avg = int(city_row['national_avg_gross_eur_monthly'])
smi = int(city_row['national_smi_monthly_eur'])
salary_ratio = round(avg_salary / national_avg, 3) if national_avg else 0

# ==========================
# CREAR ENTRADA MODELO
# ==========================

input_data = pd.DataFrame([{
    'year': year,
    'city': city,
    'region_comunidad': region,
    'city_tier': city_tier,
    'population_approx': population,
    'avg_salary_gross_eur_monthly': avg_salary,
    'median_salary_gross_eur_monthly': median_salary,
    'net_salary_eur_monthly': net_salary,
    'national_avg_gross_eur_monthly': national_avg,
    'national_smi_monthly_eur': smi,
    'salary_to_national_ratio': salary_ratio,
    'cpi_annual_pct': cpi,
}])[FEATURES]

# ==========================
# SECCIÓN 4 · RESULTADO
# ==========================

st.markdown("<h2>Resultado</h2>", unsafe_allow_html=True)

with st.container():

    prediction = model.predict(input_data)[0]
    ratio = prediction / net_salary
    lower = prediction - best_mae
    upper = prediction + best_mae

    col_r1, col_r2 = st.columns([1.2, 1])

    with col_r1:
        st.markdown("<div class='label-sm'>Alquiler estimado</div>", unsafe_allow_html=True)
        st.markdown(
            f"<div class='value-xl'>{prediction:,.0f} "
            f"<span style='font-size:1.2rem;font-weight:400;color:#666666;'>€/mes</span></div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"<div style='color:#333333;margin-top:0.5rem;'>"
            f"Rango esperado: <strong>{lower:,.0f} €</strong> – <strong>{upper:,.0f} €</strong></div>",
            unsafe_allow_html=True,
        )

    with col_r2:
        st.markdown("<div class='label-sm'>Peso alquiler / salario</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='font-size:2.2rem;font-weight:700;'>{ratio:.0%}</div>", unsafe_allow_html=True)

        if ratio < 0.30:
            bg, fg, label = "#E6F7E6", "#2E7D32", "Accesible"
        elif ratio < 0.45:
            bg, fg, label = "#FFF8E1", "#F57F17", "Exigente"
        else:
            bg, fg, label = "#FFEBEE", "#C62828", "Esfuerzo elevado"

        st.markdown(
            f"<div style='background:{bg};border-radius:12px;padding:14px 20px;"
            f"text-align:center;margin-top:0.5rem;'>"
            f"<span style='font-size:1.3rem;font-weight:600;color:{fg};'>{label}</span></div>",
            unsafe_allow_html=True,
        )

# ==========================
# SECCIÓN 5 · PRODUCTO (Comparador)
# ==========================

st.markdown("<h2>Comparador</h2>", unsafe_allow_html=True)

with st.container():

    col_c1, col_c2 = st.columns(2)

    # --- Ciudad principal ---
    with col_c1:
        st.markdown(f"<h3 style='margin-top:0;'>{city}</h3>", unsafe_allow_html=True)
        st.markdown(f"<div class='value-xl' style='font-size:2rem;'>{prediction:,.0f} €</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='color:#333333;'>Rango: {lower:,.0f} – {upper:,.0f} €</div>", unsafe_allow_html=True)
        if ratio < 0.30:
            lbl, clr = "Accesible", "#2E7D32"
        elif ratio < 0.45:
            lbl, clr = "Exigente", "#F57F17"
        else:
            lbl, clr = "Esfuerzo elevado", "#C62828"
        st.markdown(f"<div style='color:{clr};font-weight:600;margin-top:0.5rem;'>Peso: {ratio:.0%} · {lbl}</div>", unsafe_allow_html=True)

    # --- Ciudad comparada ---
    with col_c2:
        other_cities = [c for c in sorted(df['city'].unique()) if c != city]
        st.markdown("<p style='font-weight:700;margin-bottom:0.25rem;'>Comparar con</p>", unsafe_allow_html=True)
        city2 = st.selectbox("Comparar con", other_cities, label_visibility="collapsed")

        city_row2 = df[df['city'] == city2].sort_values('year').iloc[-1]
        city_history2 = df[df["city"] == city2].sort_values("year")
        future_gap2 = max(0, year - city_history2["year"].max())

        salary_growth2 = city_history2["avg_salary_gross_eur_monthly"].pct_change().mean()
        inflation_growth2 = city_history2["cpi_annual_pct"].diff().mean()
        population_growth2 = city_history2["population_approx"].pct_change().mean()

        avg_salary2 = int(city_row2["avg_salary_gross_eur_monthly"] * (1 + salary_growth2) ** future_gap2)
        net_ratio2 = city_row2['net_salary_eur_monthly'] / city_row2['avg_salary_gross_eur_monthly']
        net_salary2 = int(avg_salary2 * net_ratio2)
        cpi2 = round(city_row2["cpi_annual_pct"] + (inflation_growth2 * future_gap2), 2)
        cpi2 = max(0, cpi2)
        population2 = int(city_row2['population_approx'] * (1 + population_growth2) ** future_gap2)

        median_salary2 = int(avg_salary2 * (city_row2['median_salary_gross_eur_monthly'] / city_row2['avg_salary_gross_eur_monthly']))
        national_avg2 = int(city_row2['national_avg_gross_eur_monthly'])
        smi2 = int(city_row2['national_smi_monthly_eur'])
        salary_ratio2 = round(avg_salary2 / national_avg2, 3) if national_avg2 else 0

        input_data2 = pd.DataFrame([{
            'year': year, 'city': city2,
            'region_comunidad': city_row2['region_comunidad'],
            'city_tier': city_row2['city_tier'],
            'population_approx': population2,
            'avg_salary_gross_eur_monthly': avg_salary2,
            'median_salary_gross_eur_monthly': median_salary2,
            'net_salary_eur_monthly': net_salary2,
            'national_avg_gross_eur_monthly': national_avg2,
            'national_smi_monthly_eur': smi2,
            'salary_to_national_ratio': salary_ratio2,
            'cpi_annual_pct': cpi2,
        }])[FEATURES]

        prediction2 = model.predict(input_data2)[0]
        ratio2 = prediction2 / net_salary2
        lower2 = prediction2 - best_mae
        upper2 = prediction2 + best_mae

        with st.container():
            st.markdown(f"<h3 style='margin-top:0;'>{city2}</h3>", unsafe_allow_html=True)
            st.markdown(f"<div class='value-xl' style='font-size:2rem;'>{prediction2:,.0f} €</div>", unsafe_allow_html=True)
            st.markdown(f"<div style='color:#333333;'>Rango: {lower2:,.0f} – {upper2:,.0f} €</div>", unsafe_allow_html=True)
            if ratio2 < 0.30:
                lbl2, clr2 = "Accesible", "#2E7D32"
            elif ratio2 < 0.45:
                lbl2, clr2 = "Exigente", "#F57F17"
            else:
                lbl2, clr2 = "Esfuerzo elevado", "#C62828"
            st.markdown(f"<div style='color:{clr2};font-weight:600;margin-top:0.5rem;'>Peso: {ratio2:.0%} · {lbl2}</div>", unsafe_allow_html=True)

# ==========================
# SECCIÓN 6 · MODELO
# ==========================

st.markdown("## Modelo")

with st.expander("Ver detalles del modelo predictivo", expanded=True):

    best_model = metrics.iloc[0]

    c1, c2 = st.columns([1.5, 1])

    with c1:
        st.markdown("### Comparativa")

        st.dataframe(
            metrics.round(2),
            hide_index=True,
            use_container_width=True
        )

    with c2:
        st.markdown("### ⚠️ Limitaciones")

        st.info("""
• No incorpora presión turística  
• No incluye oferta inmobiliaria  
• No contempla tipos de interés  
• No considera regulación local
""")
# ==========================
# SECCIÓN 7 · FOOTER
# ==========================

st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#999999;font-size:0.8rem;'>"
    "Habita · Proyecto final Data Analytics & Machine Learning</p>",
    unsafe_allow_html=True,
)

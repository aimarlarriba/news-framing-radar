"""
src/dashboard/app.py
Plataforma Editorial y de Inteligencia Periodística: News Framing Radar.

Arquitectura Multi-página Real con st.Page y st.navigation:
- /             : 🏠 Inicio (Portada con 2 noticias más polarizantes y 2 puntos ciegos antagónicos).
- /radar        : 📡 Radar de Encuadre (Plano 2D, temas centrales por bloque, batalla del lenguaje).
- /blindspots   : 👁️ Blindspots (Observatorio de silencios mediáticos de la izquierda y la derecha).
- /medio        : 📰 Perfil de Medio (Dossier de transparencia, métricas y archivo completo de noticias).

Diseño y UX:
- Expansión sutil de recuadros en hover (scale + elevation) sin cambio de color en titulares.
- Navegación nativa con historial del navegador (atrás/adelante) mediante rutas URL reales.
- Cabeceras clicables que dirigen a la ficha completa y noticias del medio.
"""

from collections import Counter
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional
import urllib.parse
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Permitir ejecución modular y directa
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import (
    NOTICIAS_PARQUET,
    clasificar_bloque_editorial,
    clasificar_punto_ciego,
    obtener_transparencia_medio,
    obtener_prior_editorial,
    obtener_logo_medio,
    obtener_logo_base64,
    descargar_logos_si_faltan,
    LOGOS_MEDIOS,
    TRANSPARENCIA_MEDIOS,
    GEMINI_API_KEY,
    GEMINI_MODEL_NAME,
)
from src.data.rss_collector import ColectorRSS
from src.features.story_clusterer import AgrupadorSucesos
from src.features.lexical_framing import AnalizadorLexico
from src.models.framing_analyzer import AnalizadorEncuadre
from src.models.llm_explainer import ExplicadorLLM

# ==========================================
# CONFIGURACIÓN DE PÁGINA
# ==========================================
st.set_page_config(
    page_title="News Framing Radar",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Descargar logos en disco si faltasen
try:
    descargar_logos_si_faltan()
except Exception:
    pass

# Identidad visual de las 13 cabeceras
INFO_MEDIOS: Dict[str, Dict[str, str]] = {
    "El País":          {"siglas": "EP",  "bg": "#1D4ED8", "color": "#FFFFFF", "grupo": "Grupo PRISA"},
    "El Mundo":         {"siglas": "EM",  "bg": "#0284C7", "color": "#FFFFFF", "grupo": "Unidad Editorial"},
    "ABC":              {"siglas": "ABC", "bg": "#111827", "color": "#FFFFFF", "grupo": "Grupo Vocento"},
    "elDiario.es":      {"siglas": "eD",  "bg": "#047857", "color": "#FFFFFF", "grupo": "Prensa Digital S.L."},
    "El Correo":        {"siglas": "EC",  "bg": "#C2410C", "color": "#FFFFFF", "grupo": "Grupo Vocento"},
    "La Vanguardia":    {"siglas": "LV",  "bg": "#1E3A8A", "color": "#FFFFFF", "grupo": "Grupo Godó"},
    "El Confidencial":  {"siglas": "EC",  "bg": "#0F766E", "color": "#FFFFFF", "grupo": "Titania Editorial"},
    "El Español":       {"siglas": "EE",  "bg": "#BE123C", "color": "#FFFFFF", "grupo": "El León de El Español"},
    "20 Minutos":       {"siglas": "20m", "bg": "#B45309", "color": "#FFFFFF", "grupo": "Grupo Henneo"},
    "InfoLibre":        {"siglas": "iL",  "bg": "#7E22CE", "color": "#FFFFFF", "grupo": "Ediciones Prensa Libre"},
    "El Independiente": {"siglas": "EI",  "bg": "#334155", "color": "#FFFFFF", "grupo": "Park Row Digital"},
    "La Razón":         {"siglas": "LR",  "bg": "#1E3A8A", "color": "#FFFFFF", "grupo": "Grupo Planeta"},
    "Público":          {"siglas": "PB",  "bg": "#A21CAF", "color": "#FFFFFF", "grupo": "Display Connectors"},
}

COLORES_MEDIOS: Dict[str, str] = {m: d["bg"] for m, d in INFO_MEDIOS.items()}


# ==========================================
# ESTILOS CSS MINIMALISTAS CON MICRO-EXPANSIÓN
# ==========================================
st.html("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800;900&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
    }

    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 1.5rem !important;
    }

    /* BARRA SUPERIOR */
    .brand-title {
        font-size: 1.45rem;
        font-weight: 900;
        letter-spacing: -0.04em;
        color: #0F172A;
        text-transform: uppercase;
        margin: 0;
    }
    .brand-tag {
        font-size: 0.70rem;
        font-weight: 700;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-left: 0.4rem;
    }

    /* RECUADROS INTERACTIVOS: EXPANSIÓN SUTIL EN HOVER SIN CAMBIO DE COLOR DE TEXTO */
    .hero-story-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        box-shadow: 0 2px 5px rgba(15, 23, 42, 0.04);
        transition: transform 0.22s cubic-bezier(0.16, 1, 0.3, 1), box-shadow 0.22s ease, border-color 0.22s ease;
        box-sizing: border-box;
        cursor: pointer;
    }
    .hero-story-card:hover {
        transform: translateY(-4px) scale(1.014);
        border-color: #CBD5E1 !important;
        box-shadow: 0 16px 32px -4px rgba(15, 23, 42, 0.12), 0 6px 12px -4px rgba(15, 23, 42, 0.05) !important;
    }
    .hero-card-ciego-izq:hover {
        border-color: #FECACA !important;
        box-shadow: 0 16px 32px -4px rgba(220, 38, 38, 0.14), 0 6px 12px -4px rgba(220, 38, 38, 0.05) !important;
    }
    .hero-card-ciego-der:hover {
        border-color: #BFDBFE !important;
        box-shadow: 0 16px 32px -4px rgba(37, 99, 235, 0.14), 0 6px 12px -4px rgba(37, 99, 235, 0.05) !important;
    }

    /* TITULARES: COLOR CONSTANTE OSCURO Y SIN SUBRAYADO */
    .hero-title {
        color: #0F172A !important;
        text-decoration: none !important;
    }
    .hero-card-top-link {
        text-decoration: none !important;
        color: inherit !important;
        display: block !important;
        cursor: pointer !important;
        outline: none !important;
    }
    .hero-card-top-link:hover .hero-title,
    .hero-story-card:hover .hero-title,
    .hero-card-ciego-izq:hover .hero-title,
    .hero-card-ciego-der:hover .hero-title {
        color: #0F172A !important;
        text-decoration: none !important;
    }

    .hero-card-bottom-row {
        display: flex !important;
        justify-content: space-between !important;
        align-items: center !important;
        gap: 0.5rem !important;
        margin-top: auto !important;
    }

    /* FILA 1: ALTURA IDÉNTICA EXACTA GARANTIZADA (AMBAS COLUMNAS 285px) */
    .hero-card-row1 {
        height: 285px !important;
        min-height: 285px !important;
        max-height: 285px !important;
        display: flex !important;
        flex-direction: column !important;
        justify-content: space-between !important;
        box-sizing: border-box !important;
        overflow: hidden !important;
        padding: 1.25rem 1.45rem !important;
    }
    .hero-card-row1 .hero-title {
        font-size: 1.12rem !important;
        font-weight: 800 !important;
        line-height: 1.35 !important;
        margin-bottom: 0.45rem !important;
        height: 4.6rem !important;
        min-height: 4.6rem !important;
        max-height: 4.6rem !important;
        overflow: hidden !important;
        display: -webkit-box !important;
        -webkit-line-clamp: 3 !important;
        -webkit-box-orient: vertical !important;
    }
    .hero-meta {
        font-size: 0.78rem !important;
        color: #64748B !important;
        margin-bottom: 0.35rem !important;
        height: 1.3rem !important;
        min-height: 1.3rem !important;
        line-height: 1.3rem !important;
        white-space: nowrap !important;
        overflow: hidden !important;
        text-overflow: ellipsis !important;
    }

    /* FILA 2: ALTURA IDÉNTICA EXACTA GARANTIZADA (AMBAS COLUMNAS 345px) */
    .hero-card-row2 {
        height: 345px !important;
        min-height: 345px !important;
        max-height: 345px !important;
        display: flex !important;
        flex-direction: column !important;
        justify-content: space-between !important;
        box-sizing: border-box !important;
        overflow: hidden !important;
        padding: 1.25rem 1.45rem !important;
    }
    .hero-card-row2 .hero-title {
        font-size: 1.05rem !important;
        font-weight: 800 !important;
        line-height: 1.35 !important;
        margin-bottom: 0.45rem !important;
        height: 5.6rem !important;
        min-height: 5.6rem !important;
        max-height: 5.6rem !important;
        overflow: hidden !important;
        display: -webkit-box !important;
        -webkit-line-clamp: 4 !important;
        -webkit-box-orient: vertical !important;
    }
    .hero-desc-blind {
        font-size: 0.80rem !important;
        line-height: 1.38 !important;
        height: 2.8rem !important;
        min-height: 2.8rem !important;
        max-height: 2.8rem !important;
        overflow: hidden !important;
        margin-bottom: 0.4rem !important;
    }

    /* INSIGNIAS DE ESTADO */
    .hero-badge-pol {
        display: inline-block;
        background: #FEF2F2;
        color: #B91C1C;
        border: 1px solid #FECACA;
        padding: 0.2rem 0.55rem;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: 800;
        font-family: 'JetBrains Mono', monospace;
        letter-spacing: 0.03em;
        margin-bottom: 0.5rem;
    }
    .hero-badge-ciego-izq {
        display: inline-block;
        background: #FEF2F2;
        color: #B91C1C;
        border: 1px solid #FECACA;
        padding: 0.2rem 0.55rem;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: 800;
        font-family: 'JetBrains Mono', monospace;
        letter-spacing: 0.03em;
        margin-bottom: 0.5rem;
    }
    .hero-badge-ciego-der {
        display: inline-block;
        background: #EFF6FF;
        color: #1D4ED8;
        border: 1px solid #BFDBFE;
        padding: 0.2rem 0.55rem;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: 800;
        font-family: 'JetBrains Mono', monospace;
        letter-spacing: 0.03em;
        margin-bottom: 0.5rem;
    }
    .hero-cta-link {
        font-size: 0.76rem !important;
        font-weight: 800 !important;
        color: #1D4ED8 !important;
        font-family: 'JetBrains Mono', monospace !important;
        margin-top: 0.35rem !important;
        text-align: right !important;
        text-decoration: none !important;
        transition: transform 0.15s ease, color 0.15s ease;
    }
    .hero-cta-link:hover {
        transform: translateX(3px) !important;
    }

    /* BARRAS DE SESGO */
    .bias-bar-line {
        display: flex;
        height: 8px;
        border-radius: 4px;
        overflow: hidden;
        margin: 0.5rem 0;
        background-color: #E2E8F0;
    }

    /* PASTILLAS Y LOGOS DE CABECERAS CLICABLES CON EXPANSIÓN */
    .logos-row-wrap {
        display: flex !important;
        align-items: center !important;
        flex-wrap: wrap !important;
        gap: 0.45rem !important;
        height: 32px !important;
        min-height: 32px !important;
        max-height: 32px !important;
        overflow: hidden !important;
        margin: 0.35rem 0 !important;
    }
    .logo-badge-pill {
        display: flex;
        align-items: center;
        gap: 0.35rem;
        background: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 0.18rem 0.5rem 0.18rem 0.25rem;
        transition: transform 0.18s cubic-bezier(0.16, 1, 0.3, 1), box-shadow 0.18s ease, border-color 0.18s ease;
    }
    .logo-badge-pill-anchor {
        text-decoration: none !important;
        color: inherit !important;
        display: inline-block !important;
        cursor: pointer !important;
    }
    .logo-badge-pill-anchor:hover .logo-badge-pill {
        border-color: #3B82F6 !important;
        background: #EFF6FF !important;
        box-shadow: 0 4px 10px rgba(59, 130, 246, 0.25) !important;
        transform: scale(1.08) translateY(-2px) !important;
    }
    .logo-badge-img {
        width: 18px;
        height: 18px;
        object-fit: contain;
        border-radius: 50%;
    }
    .logo-badge-fallback {
        width: 18px;
        height: 18px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        color: #FFFFFF;
        font-size: 0.55rem;
        font-weight: 800;
        font-family: 'JetBrains Mono', monospace;
    }
    .logo-badge-text {
        font-size: 0.72rem;
        font-weight: 700;
        color: #1E293B;
    }

    /* CAJAS DEL RADAR */
    .themes-panel {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.25rem 1.45rem;
        margin-bottom: 1.15rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
    }
    .themes-headline {
        font-size: 1.30rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.3;
        margin-bottom: 0.35rem;
        letter-spacing: -0.02em;
    }
    .themes-subtitle {
        font-size: 0.75rem;
        font-weight: 800;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 0.85rem;
    }

    .editorial-bullets {
        margin: 0.85rem 0 0 0;
        padding-left: 1.35rem;
        list-style-type: disc;
    }
    .editorial-bullets li {
        font-size: 0.92rem;
        line-height: 1.6;
        color: #1E293B;
        margin-bottom: 0.65rem;
    }
    .editorial-bullets li strong {
        color: #0F172A;
    }
    .term-pill {
        display: inline-block;
        background: #F1F5F9;
        border: 1px solid #E2E8F0;
        border-radius: 4px;
        padding: 0.1rem 0.38rem;
        font-size: 0.76rem;
        font-family: 'JetBrains Mono', monospace;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0.15rem;
    }

    .radar-panel {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
    }

    .details-box {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.15rem 1.35rem;
        margin-bottom: 1.15rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
    }
    .details-heading {
        font-size: 0.82rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 0.85rem;
        border-bottom: 1px solid #F1F5F9;
        padding-bottom: 0.45rem;
    }
    .details-line {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.84rem;
        margin-bottom: 0.45rem;
        color: #334155;
    }
    .details-val {
        font-weight: 800;
        font-family: 'JetBrains Mono', monospace;
        color: #0F172A;
    }

    .coverage-box {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1.15rem 1.35rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
    }
    .coverage-heading {
        font-size: 0.82rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748B;
        margin-bottom: 0.85rem;
        border-bottom: 1px solid #F1F5F9;
        padding-bottom: 0.45rem;
    }
    .coverage-columns-grid {
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 0.75rem;
        text-align: center;
    }
    .cov-header-pill {
        font-size: 0.75rem;
        font-weight: 800;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        padding: 0.28rem 0.4rem;
        border-radius: 16px;
        margin-bottom: 0.75rem;
    }
    .pill-izq { background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE; }
    .pill-cen { background: #F8FAFC; color: #475569; border: 1px solid #CBD5E1; }
    .pill-der { background: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; }

    .outlet-card {
        display: flex;
        flex-direction: column;
        align-items: center;
        margin-bottom: 0.75rem;
        padding: 0.4rem;
        background: #FAFAFA;
        border: 1px solid #F1F5F9;
        border-radius: 8px;
        transition: transform 0.20s cubic-bezier(0.16, 1, 0.3, 1), box-shadow 0.20s ease, border-color 0.20s ease;
    }
    .outlet-card:hover {
        transform: translateY(-3px) scale(1.03);
        box-shadow: 0 6px 14px rgba(0,0,0,0.08);
        border-color: #3B82F6;
    }
    .outlet-circle {
        width: 38px;
        height: 38px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        margin-bottom: 0.35rem;
        overflow: hidden;
    }
    .outlet-img {
        width: 26px;
        height: 26px;
        object-fit: contain;
    }
    .outlet-fallback {
        color: #FFFFFF;
        font-weight: 800;
        font-size: 0.72rem;
        font-family: 'JetBrains Mono', monospace;
    }
    .outlet-title {
        font-size: 0.74rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.15;
    }
    .outlet-meta {
        font-size: 0.66rem;
        color: #64748B;
        font-family: 'JetBrains Mono', monospace;
        margin-top: 0.15rem;
    }
    .empty-outlet-notice {
        font-size: 0.75rem;
        color: #94A3B8;
        font-style: italic;
        padding: 1.5rem 0.2rem;
        border: 1px dashed #E2E8F0;
        border-radius: 8px;
    }
</style>
""")


# ==========================================
# CARGA DE DATOS Y PIPELINE
# ==========================================
@st.cache_resource(show_spinner=False)
def cargar_pipeline():
    agrupador = AgrupadorSucesos()
    analizador = AnalizadorEncuadre()
    analizador_lexico = AnalizadorLexico()
    explicador_llm = ExplicadorLLM()
    return agrupador, analizador, analizador_lexico, explicador_llm


@st.cache_data(show_spinner=False)
def procesar_corpus():
    if not NOTICIAS_PARQUET.exists():
        return None, None, None

    df = pd.read_parquet(NOTICIAS_PARQUET)
    df["medio"] = df["medio"].replace({"El Pais": "El País"})
    agrupador, analizador, _, _ = cargar_pipeline()
    resultado = agrupador.procesar(df)
    sucesos_analizados = analizador.analizar_todos(resultado.sucesos_contrastados)
    return df, resultado, sucesos_analizados


agrupador, analizador, analizador_lexico, explicador_llm = cargar_pipeline()
df_corpus, resultado_clustering, sucesos_analizados = procesar_corpus()

if df_corpus is None or len(df_corpus) == 0:
    st.warning("⚠️ No se ha encontrado la base de datos de noticias procesadas. Por favor, ejecuta una recolección en el panel superior de ingesta RSS.")
    st.stop()


# ==========================================
# ESTADO GLOBAL DE SESIÓN
# ==========================================
if "search_query" not in st.session_state:
    st.session_state["search_query"] = ""
if "active_cluster_idx" not in st.session_state:
    st.session_state["active_cluster_idx"] = 0
if "bloque_activo" not in st.session_state:
    st.session_state["bloque_activo"] = "Izquierda"
if "medio_seleccionado" not in st.session_state:
    st.session_state["medio_seleccionado"] = "El País"

# Filtrado de noticias
sucesos_lista = list(sucesos_analizados)

if st.session_state["search_query"].strip():
    q = st.session_state["search_query"].lower().strip()
    sucesos_lista = [
        s for s in sucesos_lista
        if q in s.titulo_representativo.lower()
        or any(q in ent.lower() for ent in s.entidades_nucleares)
        or any(q in n.titular.lower() for n in s.noticias_encuadre)
    ]

if not sucesos_lista:
    st.info("No se encontraron acontecimientos coincidentes con la búsqueda.")
    sucesos_lista = list(sucesos_analizados)

total_historias = len(sucesos_lista)
titulos_limpios = [f"{i+1}. {s.titulo_representativo}" for i, s in enumerate(sucesos_lista)]

curr_idx = min(st.session_state["active_cluster_idx"], total_historias - 1)
curr_idx = max(0, curr_idx)
st.session_state["active_cluster_idx"] = curr_idx


def render_badges_medios_html(medios_lista, max_items=5) -> str:
    """Genera pastillas horizontales con logos en Base64 descargados localmente, clicables al perfil del medio."""
    badges = []
    for m in medios_lista[:max_items]:
        info = INFO_MEDIOS.get(m, {"siglas": "MD", "bg": "#475569"})
        b64 = obtener_logo_base64(m)
        if b64:
            icon_part = f'<img src="{b64}" class="logo-badge-img" alt="{m}" />'
        else:
            icon_part = f'<div class="logo-badge-fallback" style="background-color:{info["bg"]};">{info["siglas"]}</div>'
        m_enc = urllib.parse.quote(m)
        badge_html = f'''
        <a href="/medio?m={m_enc}" target="_self" class="logo-badge-pill-anchor" title="Ver perfil y todas las noticias de {m}">
            <div class="logo-badge-pill">
                {icon_part}
                <span class="logo-badge-text">{m}</span>
            </div>
        </a>
        '''
        badges.append(badge_html)
    if len(medios_lista) > max_items:
        badges.append(f'<span style="font-size:0.70rem; color:#64748B; font-weight:700;">+{len(medios_lista) - max_items} más</span>')
    return f'<div class="logos-row-wrap">{"".join(badges)}</div>'


# ==============================================================================
# PÁGINA 1: 🏠 INICIO (PORTADA: 2 MÁS POLARIZANTES + 2 PUNTOS CIEGOS)
# ==============================================================================
def pagina_inicio():
    st.markdown("#### 🔥 Historias Críticas y Máxima Polarización Editorial")
    st.caption("Acontecimientos con mayor divergencia valorativa en la prensa digital española y silencios informativos sistemáticos.")

    # 1. Obtener las 2 historias más polarizantes
    pol_ordenados = sorted(sucesos_analizados, key=lambda s: s.indice_polarizacion, reverse=True)
    top_pol1 = pol_ordenados[0] if len(pol_ordenados) > 0 else None
    top_pol2 = pol_ordenados[1] if len(pol_ordenados) > 1 else None

    # FILA 1: LAS 2 NOTICIAS MÁS POLARIZANTES (AMBAS CON ALTURA IDÉNTICA EXACTA 285px)
    col_pol1, col_pol2 = st.columns(2, gap="medium")

    with col_pol1:
        if top_pol1:
            inf_p1 = clasificar_punto_ciego(top_pol1.medios_presentes)
            tag_sesgo_p1 = f"{inf_p1['pct_izq']}% izq · {inf_p1['pct_cen']}% cen · {inf_p1['pct_der']}% der"
            st.html(f"""
            <div class="hero-story-card hero-card-row1">
                <a href="/radar?story={top_pol1.cluster_id}" target="_self" class="hero-card-top-link" title="Pulsar para analizar en el Radar">
                    <span class="hero-badge-pol">🔥 POLARIZACIÓN #1 · {top_pol1.indice_polarizacion:.3f}</span>
                    <div class="hero-title">{top_pol1.titulo_representativo}</div>
                    <div class="hero-meta">
                        <strong>Cobertura:</strong> {top_pol1.num_noticias} artículos en {len(top_pol1.medios_presentes)} medios ({tag_sesgo_p1})
                    </div>
                    <div class="bias-bar-line">
                        <div style="background: #2563EB; width: {inf_p1['pct_izq']}%;"></div>
                        <div style="background: #64748B; width: {inf_p1['pct_cen']}%;"></div>
                        <div style="background: #DC2626; width: {inf_p1['pct_der']}%;"></div>
                    </div>
                </a>
                <div class="hero-card-bottom-row">
                    {render_badges_medios_html(top_pol1.medios_presentes)}
                    <a href="/radar?story={top_pol1.cluster_id}" target="_self" class="hero-cta-link">Analizar en el Radar ↗</a>
                </div>
            </div>
            """)

    with col_pol2:
        if top_pol2:
            inf_p2 = clasificar_punto_ciego(top_pol2.medios_presentes)
            tag_sesgo_p2 = f"{inf_p2['pct_izq']}% izq · {inf_p2['pct_cen']}% cen · {inf_p2['pct_der']}% der"
            st.html(f"""
            <div class="hero-story-card hero-card-row1">
                <a href="/radar?story={top_pol2.cluster_id}" target="_self" class="hero-card-top-link" title="Pulsar para analizar en el Radar">
                    <span class="hero-badge-pol">⚡ POLARIZACIÓN #2 · {top_pol2.indice_polarizacion:.3f}</span>
                    <div class="hero-title">{top_pol2.titulo_representativo}</div>
                    <div class="hero-meta">
                        <strong>Cobertura:</strong> {top_pol2.num_noticias} artículos en {len(top_pol2.medios_presentes)} medios ({tag_sesgo_p2})
                    </div>
                    <div class="bias-bar-line">
                        <div style="background: #2563EB; width: {inf_p2['pct_izq']}%;"></div>
                        <div style="background: #64748B; width: {inf_p2['pct_cen']}%;"></div>
                        <div style="background: #DC2626; width: {inf_p2['pct_der']}%;"></div>
                    </div>
                </a>
                <div class="hero-card-bottom-row">
                    {render_badges_medios_html(top_pol2.medios_presentes)}
                    <a href="/radar?story={top_pol2.cluster_id}" target="_self" class="hero-cta-link">Analizar en el Radar ↗</a>
                </div>
            </div>
            """)

    st.write("")
    st.markdown("#### 👁️ Puntos Ciegos Antagónicos (Asimetría Informativa Frente a Frente)")
    st.caption("Acontecimientos cubiertos activamente por un espectro ideológico que el bloque contrario omite por completo.")

    # 2. Obtener Punto Ciego #1 de la Izquierda (0 izq, max der) y de la Derecha (0 der, max izq)
    ciegos_izq_todos = [s for s in sucesos_analizados if clasificar_punto_ciego(s.medios_presentes)["tipo"] == "Punto Ciego de la Izquierda"]
    ciegos_izq_todos.sort(key=lambda s: len(clasificar_punto_ciego(s.medios_presentes)["medios_por_bloque"]["Derecha"]), reverse=True)
    top_ciego_izq = ciegos_izq_todos[0] if ciegos_izq_todos else None

    ciegos_der_todos = [s for s in sucesos_analizados if clasificar_punto_ciego(s.medios_presentes)["tipo"] == "Punto Ciego de la Derecha"]
    ciegos_der_todos.sort(key=lambda s: len(clasificar_punto_ciego(s.medios_presentes)["medios_por_bloque"]["Izquierda"]), reverse=True)
    top_ciego_der = ciegos_der_todos[0] if ciegos_der_todos else None

    # FILA 2: PUNTOS CIEGOS ANTAGÓNICOS
    # Columna Izquierda = Bloque Progresista (Exclusiva Izquierda, Silenciado por la Derecha)
    # Columna Derecha = Bloque Conservador (Exclusiva Derecha, Silenciado por la Izquierda)
    col_c_izq, col_c_der = st.columns(2, gap="medium")

    with col_c_izq:
        if top_ciego_der:
            inf_c2 = clasificar_punto_ciego(top_ciego_der.medios_presentes)
            medios_izq_cubren = inf_c2["medios_por_bloque"]["Izquierda"]
            st.html(f"""
            <div class="hero-story-card hero-card-row2 hero-card-ciego-der" style="border-left: 4px solid #2563EB;">
                <a href="/radar?story={top_ciego_der.cluster_id}" target="_self" class="hero-card-top-link" title="Pulsar para analizar en el Radar">
                    <span class="hero-badge-ciego-der">🔵 SILENCIADO POR LA DERECHA (Exclusiva Izquierda)</span>
                    <div class="hero-title">{top_ciego_der.titulo_representativo}</div>
                    <div class="hero-desc-blind" style="color: #1E3A8A;">
                        <strong>Silencio conservador:</strong> 0 medios de derecha cubrieron este hecho. Noticia impulsada por {len(medios_izq_cubren)} medios progresistas:
                    </div>
                </a>
                <div class="hero-card-bottom-row">
                    {render_badges_medios_html(medios_izq_cubren)}
                    <a href="/radar?story={top_ciego_der.cluster_id}" target="_self" class="hero-cta-link" style="color: #2563EB;">Analizar en el Radar ↗</a>
                </div>
            </div>
            """)

    with col_c_der:
        if top_ciego_izq:
            inf_c1 = clasificar_punto_ciego(top_ciego_izq.medios_presentes)
            medios_der_cubren = inf_c1["medios_por_bloque"]["Derecha"]
            st.html(f"""
            <div class="hero-story-card hero-card-row2 hero-card-ciego-izq" style="border-left: 4px solid #DC2626;">
                <a href="/radar?story={top_ciego_izq.cluster_id}" target="_self" class="hero-card-top-link" title="Pulsar para analizar en el Radar">
                    <span class="hero-badge-ciego-izq">🔴 SILENCIADO POR LA IZQUIERDA (Exclusiva Derecha)</span>
                    <div class="hero-title">{top_ciego_izq.titulo_representativo}</div>
                    <div class="hero-desc-blind" style="color: #7F1D1D;">
                        <strong>Silencio progresista:</strong> 0 medios de izquierda cubrieron este hecho. Noticia impulsada por {len(medios_der_cubren)} medios conservadores:
                    </div>
                </a>
                <div class="hero-card-bottom-row">
                    {render_badges_medios_html(medios_der_cubren)}
                    <a href="/radar?story={top_ciego_izq.cluster_id}" target="_self" class="hero-cta-link" style="color: #DC2626;">Analizar en el Radar ↗</a>
                </div>
            </div>
            """)

    st.write("")
    st.markdown("---")
    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    with col_m1:
        st.metric("Total Noticias en Corpus", f"{len(df_corpus):,}")
    with col_m2:
        st.metric("Sucesos Contrastados (≥ 2 medios)", f"{len(sucesos_analizados)}")
    with col_m3:
        st.metric("Puntos Ciegos Totales", f"{len(ciegos_izq_todos) + len(ciegos_der_todos)}")
    with col_m4:
        st.metric("Cabeceras Monitorizadas", f"{len(INFO_MEDIOS)}")


# ==============================================================================
# PÁGINA 2: 📡 RADAR DE ENCUADRE (ESTRUCTURA DEL BOCETO)
# ==============================================================================
def pagina_radar():
    # Sincronizar noticia desde query params (?story=...) si viene de un enlace
    qp_story = st.query_params.get("story")
    if qp_story:
        try:
            target_cid = int(qp_story)
            for i, s in enumerate(sucesos_lista):
                if int(s.cluster_id) == target_cid:
                    st.session_state["active_cluster_idx"] = i
                    st.session_state["sel_story_clean"] = titulos_limpios[i]
                    break
        except Exception:
            pass

    idx_activo = min(st.session_state["active_cluster_idx"], total_historias - 1)
    idx_activo = max(0, idx_activo)
    st.session_state["active_cluster_idx"] = idx_activo

    if "sel_story_clean" not in st.session_state or st.session_state["sel_story_clean"] not in titulos_limpios:
        st.session_state["sel_story_clean"] = titulos_limpios[idx_activo]

    suceso_activo = sucesos_lista[idx_activo]

    def cb_ir_anterior():
        if st.session_state["active_cluster_idx"] > 0:
            st.session_state["active_cluster_idx"] -= 1
            idx = st.session_state["active_cluster_idx"]
            st.session_state["sel_story_clean"] = titulos_limpios[idx]
            st.query_params["story"] = str(sucesos_lista[idx].cluster_id)

    def cb_ir_siguiente():
        if st.session_state["active_cluster_idx"] < total_historias - 1:
            st.session_state["active_cluster_idx"] += 1
            idx = st.session_state["active_cluster_idx"]
            st.session_state["sel_story_clean"] = titulos_limpios[idx]
            st.query_params["story"] = str(sucesos_lista[idx].cluster_id)

    def cb_al_cambiar_desplegable():
        sel = st.session_state.get("sel_story_clean")
        if sel in titulos_limpios:
            idx = titulos_limpios.index(sel)
            st.session_state["active_cluster_idx"] = idx
            st.query_params["story"] = str(sucesos_lista[idx].cluster_id)

    col_back_r, col_p, col_d, col_n, col_inf = st.columns([1.3, 0.5, 5.2, 0.5, 2.5], gap="small")

    with col_back_r:
        if st.button("← Portada", help="Volver a la portada de noticias", key="btn_back_radar_top"):
            st.switch_page(p_inicio)

    with col_p:
        st.button("◀", disabled=(idx_activo <= 0), on_click=cb_ir_anterior, help="Acontecimiento anterior", key="btn_prev_nav")

    with col_d:
        st.selectbox(
            "Acontecimiento:",
            options=titulos_limpios,
            key="sel_story_clean",
            on_change=cb_al_cambiar_desplegable,
            label_visibility="collapsed"
        )

    with col_n:
        st.button("▶", disabled=(idx_activo >= total_historias - 1), on_click=cb_ir_siguiente, help="Siguiente acontecimiento", key="btn_next_nav")

    info_ciego = clasificar_punto_ciego(suceso_activo.medios_presentes)

    with col_inf:
        st.html(f"""
        <div style="font-size: 0.82rem; color: #64748B; padding-top: 0.35rem; font-family: 'JetBrains Mono', monospace; text-align: right;">
            <strong>{idx_activo + 1}</strong> de {total_historias} · {suceso_activo.num_noticias} arts.
        </div>
        """)

    # Análisis léxico
    suceso_cluster_obj = next(
        (s for s in resultado_clustering.sucesos_contrastados if s.cluster_id == suceso_activo.cluster_id),
        None
    )
    analisis_lex = None
    if suceso_cluster_obj:
        analisis_lex = analizador_lexico.analizar_suceso(
            suceso_cluster_obj,
            analizador_framing=analizador,
            descubrir_automaticos=True
        )

    enfoques = getattr(analisis_lex, "enfoques_por_bloque", {}) if analisis_lex else {}
    pares_detectados = getattr(analisis_lex, "pares_detectados", []) if analisis_lex else []
    dilemas_directos = [p for p in pares_detectados if p.es_conflicto_directo]

    noticias_por_bloque = {"Izquierda": [], "Centro": [], "Derecha": []}
    for n in suceso_activo.noticias_encuadre:
        b = clasificar_bloque_editorial(n.medio)
        noticias_por_bloque[b].append(n)

    medios_por_bloque = info_ciego["medios_por_bloque"]
    num_izq = len(noticias_por_bloque["Izquierda"])
    num_cen = len(noticias_por_bloque["Centro"])
    num_der = len(noticias_por_bloque["Derecha"])
    total_arts = suceso_activo.num_noticias
    pct_izq = info_ciego["pct_izq"]
    pct_cen = info_ciego["pct_cen"]
    pct_der = info_ciego["pct_der"]

    col_izq, col_der = st.columns([1.85, 1.0], gap="large")

    with col_izq:
        # 1. TEMAS CENTRALES POR BLOQUE
        st.html(f"""
        <div class="themes-panel">
            <div class="themes-headline">{suceso_activo.titulo_representativo}</div>
            <div class="themes-subtitle">TEMAS CENTRALES POR BLOQUE</div>
        </div>
        """)

        bloque_sel = st.segmented_control(
            "Bloque:",
            options=["Izquierda", "Centro", "Derecha"],
            default=st.session_state["bloque_activo"],
            label_visibility="collapsed",
            key="seg_bloque_radar_tab"
        )
        if bloque_sel:
            st.session_state["bloque_activo"] = bloque_sel

        b_activo = st.session_state["bloque_activo"]
        enf_actual = enfoques.get(b_activo)
        noticias_b_act = noticias_por_bloque.get(b_activo, [])
        medios_b_act = medios_por_bloque.get(b_activo, [])

        items_viñetas = []
        if noticias_b_act:
            if enf_actual and getattr(enf_actual, "dimension_dominante", None):
                dim_nom = enf_actual.dimension_dominante
                if dim_nom == "Justicia y Derechos":
                    exp_dim = "enmarca los hechos en torno a las garantías procesales, los derechos civiles y la legalidad institucional."
                elif dim_nom == "Seguridad y Orden":
                    exp_dim = "prioriza la seguridad del Estado, el orden público y la exigencia de responsabilidades formales."
                elif dim_nom == "Conflicto y Poder Político":
                    exp_dim = "pone el acento en la confrontación partidista, el pulso entre bloques y las consecuencias electorales."
                elif dim_nom == "Economía y Recursos":
                    exp_dim = "centra la atención en el impacto sobre los recursos públicos, la fiscalidad y el coste económico."
                elif dim_nom == "Cuidado y Humanidad":
                    exp_dim = "orienta la perspectiva hacia el impacto social y la protección de los colectivos afectados."
                else:
                    exp_dim = f"adopta un enfoque centrado en la dimensión de {dim_nom}."
                items_viñetas.append(f"<strong>Enfoque dominante:</strong> La cobertura de este sector {exp_dim}")
            else:
                items_viñetas.append(f"<strong>Cobertura activa:</strong> El bloque presenta un seguimiento estructurado del hecho con {len(noticias_b_act)} artículos.")

            if enf_actual and getattr(enf_actual, "terminos_clave", None):
                chips_str = "".join([f'<span class="term-pill">«{t}»</span>' for t in enf_actual.terminos_clave[:4]])
                items_viñetas.append(f"<strong>Conceptos destacados:</strong> Uso reiterado de términos como {chips_str} para articular el relato.")

            tit_muestra = getattr(enf_actual, "titular_destacado", None) or noticias_b_act[0].titular
            medio_muestra = getattr(enf_actual, "medios", [noticias_b_act[0].medio])[0]
            items_viñetas.append(f"<strong>Titular de portada:</strong> <em>«{tit_muestra}»</em> ({medio_muestra}).")

            scores_t = [n.score_tono for n in noticias_b_act]
            avg_t = sum(scores_t) / len(scores_t)
            tono_txt = "Tono crítico / de denuncia" if avg_t < -0.15 else ("Tono favorable / de respaldo" if avg_t > 0.15 else "Tono neutro / descriptivo")
            items_viñetas.append(f"<strong>Postura editorial:</strong> {tono_txt} (Score: <code>{avg_t:+.2f}</code>). Cubierto por: {', '.join(medios_b_act)}.")
        else:
            items_viñetas.append(f"<strong style='color: #B91C1C;'>⚠️ Silencio editorial (Punto ciego):</strong> Ninguna cabecera del bloque de {b_activo.lower()} ha publicado noticias sobre este hecho en su portada digital.")
            items_viñetas.append("La cobertura ha sido impulsada exclusivamente por las otras cabeceras, reflejando una discrepancia de agenda informativa (Agenda Setting).")
            items_viñetas.append("Consulta las otras opciones para revisar los ángulos de los medios que sí informaron sobre este acontecimiento.")

        html_bullets = "".join([f"<li>{it}</li>" for it in items_viñetas])

        st.html(f"""
        <div style="background: #FFFFFF; border: 1px solid #E2E8F0; border-top: none; border-radius: 0 0 12px 12px; padding: 0.85rem 1.45rem 1.15rem 1.45rem; margin-top: -0.9rem; margin-bottom: 1.15rem;">
            <ul class="editorial-bullets">{html_bullets}</ul>
        </div>
        """)

        # 2. RADAR 2D DE ENCUADRE EDITORIAL (PLOTLY)
        fig = go.Figure()
        fig.add_hline(y=0, line_dash="dash", line_color="#E2E8F0", line_width=1.5)
        fig.add_vline(x=0, line_dash="dash", line_color="#E2E8F0", line_width=1.5)

        for n in suceso_activo.noticias_encuadre:
            c_m = COLORES_MEDIOS.get(n.medio, "#64748B")
            fig.add_trace(go.Scatter(
                x=[n.score_ideologico],
                y=[n.score_tono],
                mode="markers",
                marker=dict(size=11, color=c_m, opacity=0.35),
                name=f"{n.medio}",
                text=f"<b>[{n.medio}]</b><br>{n.titular}<br>X (Ideología): {n.score_ideologico:+.2f}<br>Y (Postura): {n.score_tono:+.2f}",
                hoverinfo="text",
                showlegend=False
            ))

        for medio, (x_m, y_m) in suceso_activo.coordenadas_por_medio.items():
            c_m = COLORES_MEDIOS.get(medio, "#0F172A")
            fig.add_trace(go.Scatter(
                x=[x_m],
                y=[y_m],
                mode="markers+text",
                marker=dict(size=18, color=c_m, line=dict(width=2, color="#FFFFFF")),
                name=medio,
                text=[f" <b>{medio}</b>"],
                textposition="middle right",
                textfont=dict(size=11, color="#0F172A", family="Plus Jakarta Sans"),
                hovertext=f"<b>Centroide: {medio}</b><br>Ideología (X): {x_m:+.3f}<br>Postura (Y): {y_m:+.3f}",
                hoverinfo="text"
            ))

        all_x = [n.score_ideologico for n in suceso_activo.noticias_encuadre] + [x for x, _ in suceso_activo.coordenadas_por_medio.values()]
        all_y = [n.score_tono for n in suceso_activo.noticias_encuadre] + [y for _, y in suceso_activo.coordenadas_por_medio.values()]
        min_x, max_x = (min(min(all_x), -0.2), max(max(all_x), 0.2)) if all_x else (-0.5, 0.5)
        min_y, max_y = (min(min(all_y), -0.2), max(max(all_y), 0.2)) if all_y else (-0.5, 0.5)

        pad_x = max(0.15, (max_x - min_x) * 0.18)
        pad_y = max(0.15, (max_y - min_y) * 0.18)
        lim_x_min = max(-1.10, min_x - pad_x)
        lim_x_max = min(1.10, max_x + pad_x + 0.10)
        lim_y_min = max(-1.10, min_y - pad_y)
        lim_y_max = min(1.10, max_y + pad_y)

        anotaciones_cuadrantes = [
            dict(x=lim_x_min * 0.70, y=lim_y_max * 0.88, text="<b>APOYO / IZQUIERDA</b>", showarrow=False, font=dict(color="#059669", size=10)),
            dict(x=lim_x_max * 0.70, y=lim_y_max * 0.88, text="<b>APOYO / DERECHA</b>", showarrow=False, font=dict(color="#2563EB", size=10)),
            dict(x=lim_x_min * 0.70, y=lim_y_min * 0.88, text="<b>CONDENA / IZQUIERDA</b>", showarrow=False, font=dict(color="#D97706", size=10)),
            dict(x=lim_x_max * 0.70, y=lim_y_min * 0.88, text="<b>CONDENA / DERECHA</b>", showarrow=False, font=dict(color="#DC2626", size=10)),
        ]

        fig.update_layout(
            xaxis_title="◀ Izquierda (Eje X - Ideología) Derecha ▶",
            yaxis_title="◀ Condena (Eje Y - Postura) Apoyo ▶",
            xaxis=dict(range=[lim_x_min, lim_x_max], zeroline=False, gridcolor="#F8FAFC"),
            yaxis=dict(range=[lim_y_min, lim_y_max], zeroline=False, gridcolor="#F8FAFC"),
            annotations=anotaciones_cuadrantes,
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            font=dict(color="#0F172A", family="Plus Jakarta Sans"),
            height=460,
            margin=dict(l=15, r=15, t=15, b=25),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )

        st.html('<div class="radar-panel">')
        st.plotly_chart(fig, width="stretch")
        st.html('</div>')

    with col_der:
        # DETALLES DEL SUCESO
        tag_sesgo = f"{pct_izq}% izq" if pct_izq >= max(pct_cen, pct_der) else (f"{pct_der}% der" if pct_der >= pct_cen else f"{pct_cen}% centro")

        st.html(f"""
        <div class="details-box">
            <div class="details-heading">Detalles</div>
            <div class="details-line">
                <span>Total noticias</span>
                <span class="details-val">{total_arts}</span>
            </div>
            <div class="details-line">
                <span><span style="color: #2563EB;">●</span> Izquierda</span>
                <span class="details-val">{num_izq}</span>
            </div>
            <div class="details-line">
                <span><span style="color: #64748B;">●</span> Centro</span>
                <span class="details-val">{num_cen}</span>
            </div>
            <div class="details-line">
                <span><span style="color: #DC2626;">●</span> Derecha</span>
                <span class="details-val">{num_der}</span>
            </div>
            <div class="details-line">
                <span>Distribución de sesgo</span>
                <span class="details-val">{tag_sesgo}</span>
            </div>
            <div class="bias-bar-line">
                <div style="background: #2563EB; width: {pct_izq}%;"></div>
                <div style="background: #64748B; width: {pct_cen}%;"></div>
                <div style="background: #DC2626; width: {pct_der}%;"></div>
            </div>
            <div class="details-line" style="margin-top: 0.5rem; padding-top: 0.5rem; border-top: 1px solid #F1F5F9;">
                <span>Polarización euclídea</span>
                <span class="details-val" style="color: #1D4ED8;">{suceso_activo.indice_polarizacion:.3f}</span>
            </div>
        </div>
        """)

        # MEDIOS CON COBERTURA (CLICABLES A /medio?m=...)
        def render_columna_medios_html(lista_medios):
            if not lista_medios:
                return '<div class="empty-outlet-notice">Sin cobertura</div>'

            items_html = []
            for m in lista_medios:
                info = INFO_MEDIOS.get(m, {"siglas": "MD", "bg": "#475569", "color": "#FFFFFF", "grupo": "General"})
                art_count = len([n for n in suceso_activo.noticias_encuadre if n.medio == m])
                b64 = obtener_logo_base64(m)
                if b64:
                    icon_markup = f'<img src="{b64}" class="outlet-img" alt="{m}" />'
                    circle_style = 'background-color: #FFFFFF; border: 1.5px solid #E2E8F0;'
                else:
                    icon_markup = f'<span class="outlet-fallback">{info["siglas"]}</span>'
                    circle_style = f'background-color: {info["bg"]};'

                m_enc = urllib.parse.quote(m)
                card = f"""
                <a href="/medio?m={m_enc}" target="_self" style="text-decoration: none; color: inherit; display: block;" title="Ver perfil y todas las noticias de {m}">
                    <div class="outlet-card">
                        <div class="outlet-circle" style="{circle_style}">
                            {icon_markup}
                        </div>
                        <div class="outlet-title">{m}</div>
                        <div class="outlet-meta">{art_count} art.</div>
                    </div>
                </a>
                """
                items_html.append(card)
            return "".join(items_html)

        html_col_izq = render_columna_medios_html(medios_por_bloque["Izquierda"])
        html_col_cen = render_columna_medios_html(medios_por_bloque["Centro"])
        html_col_der = render_columna_medios_html(medios_por_bloque["Derecha"])

        st.html(f"""
        <div class="coverage-box">
            <div class="coverage-heading">Medios con cobertura</div>
            <div class="coverage-columns-grid">
                <div>
                    <div class="cov-header-pill pill-izq">izquierda</div>
                    <div>{html_col_izq}</div>
                </div>
                <div>
                    <div class="cov-header-pill pill-cen">centro</div>
                    <div>{html_col_cen}</div>
                </div>
                <div>
                    <div class="cov-header-pill pill-der">derecha</div>
                    <div>{html_col_der}</div>
                </div>
            </div>
        </div>
        """)

    st.write("")
    st.markdown("---")

    with st.expander(f"📰 Comparativa de Titulares Frente a Frente ({total_arts} artículos)", expanded=False):
        col_arts_izq, col_arts_cen, col_arts_der = st.columns(3)

        def render_articulos_panel(articulos, col_accent):
            if not articulos:
                st.info("Sin artículos en este bloque.")
                return
            for art in articulos:
                c_m = COLORES_MEDIOS.get(art.medio, col_accent)
                es_ag = getattr(art, "es_agencia", False)
                tag_ag = "TELETIPO" if es_ag else "PROPIA"
                enlace = getattr(art, "enlace", "")
                st.markdown(f"""
                <div style="background: #FFFFFF; border: 1px solid #E2E8F0; border-left: 3px solid {c_m}; border-radius: 8px; padding: 0.75rem 0.95rem; margin-bottom: 0.6rem;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.3rem;">
                        <span style="font-weight: 800; font-size: 0.76rem; color: {c_m};">{art.medio}</span>
                        <span style="font-size: 0.65rem; color: #64748B; font-family: 'JetBrains Mono', monospace;">{tag_ag} · X: {art.score_ideologico:+.2f}</span>
                    </div>
                    <div style="font-weight: 600; font-size: 0.86rem; color: #0F172A; line-height: 1.35; margin-bottom: 0.25rem;">
                        {art.titular}
                    </div>
                    {f'<div style="text-align: right;"><a href="{enlace}" target="_blank" style="font-size: 0.72rem; color: #1D4ED8; text-decoration: none; font-weight: 600;">Leer original ↗</a></div>' if enlace else ''}
                </div>
                """, unsafe_allow_html=True)

        with col_arts_izq:
            st.markdown(f"**Izquierda ({num_izq})**")
            render_articulos_panel(noticias_por_bloque["Izquierda"], "#2563EB")
        with col_arts_cen:
            st.markdown(f"**Centro ({num_cen})**")
            render_articulos_panel(noticias_por_bloque["Centro"], "#64748B")
        with col_arts_der:
            st.markdown(f"**Derecha ({num_der})**")
            render_articulos_panel(noticias_por_bloque["Derecha"], "#DC2626")

    with st.expander(f"⚔️ Batalla del Lenguaje y Choque Léxico ({len(dilemas_directos)} dilemas)", expanded=False):
        if dilemas_directos:
            for dil in dilemas_directos:
                med_a = ", ".join(dil.usos_a.keys())
                med_b = ", ".join(dil.usos_b.keys())
                st.markdown(f"""
                <div style="background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 8px; padding: 0.85rem 1.15rem; margin-bottom: 0.6rem;">
                    <div style="display: flex; justify-content: space-between; align-items: center;">
                        <div>
                            <span style="font-size: 0.72rem; color: #1D4ED8; font-weight: 700;">{med_a}:</span><br>
                            <span style="font-size: 1.1rem; font-weight: 800; color: #1D4ED8;">« {dil.termino_a} »</span>
                        </div>
                        <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.85rem; font-weight: 800; color: #94A3B8;">VS</div>
                        <div style="text-align: right;">
                            <span style="font-size: 0.72rem; color: #B91C1C; font-weight: 700;">{med_b}:</span><br>
                            <span style="font-size: 1.1rem; font-weight: 800; color: #B91C1C;">« {dil.termino_b} »</span>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.info("Sin dilemas léxicos contrapuestos explícitos en este acontecimiento.")


# ==============================================================================
# PÁGINA 3: 👁️ BLINDSPOTS (OBSERVATORIO DE PUNTOS CIEGOS Y SILENCIOS MEDIÁTICOS)
# ==============================================================================
def pagina_blindspots():
    col_back_b, col_b_head = st.columns([1.3, 8.7], gap="small")
    with col_back_b:
        if st.button("← Portada", help="Volver al inicio", key="btn_back_blind_top"):
            st.switch_page(p_inicio)

    with col_b_head:
        st.markdown("#### 👁️ Observatorio de Puntos Ciegos y Silencios Mediáticos")
        st.caption("Acontecimientos publicados activamente por un sector político que el sector contrario decide no llevar a sus portadas digitales (*Agenda Setting*).")

    ciegos_izq = [s for s in sucesos_analizados if clasificar_punto_ciego(s.medios_presentes)["tipo"] == "Punto Ciego de la Izquierda"]
    ciegos_der = [s for s in sucesos_analizados if clasificar_punto_ciego(s.medios_presentes)["tipo"] == "Punto Ciego de la Derecha"]
    bipartidistas = [s for s in sucesos_analizados if clasificar_punto_ciego(s.medios_presentes)["tipo"] == "Cobertura Bipartidista"]
    exclusivas_unilaterales = resultado_clustering.puntos_ciegos

    col_bp1, col_bp2, col_bp3 = st.columns(3)
    with col_bp1:
        st.metric("Silenciados por la Derecha", len(ciegos_der), help="Cubiertos por medios progresistas y omitidos en cabeceras conservadoras")
    with col_bp2:
        st.metric("Silenciados por la Izquierda", len(ciegos_izq), help="Cubiertos por medios conservadores y omitidos en cabeceras de izquierda")
    with col_bp3:
        st.metric("Cobertura Plural Bipartidista", len(bipartidistas), help="Presentes en cabeceras de ambos lados del espectro")

    st.write("")
    filtro_blind_tipo = st.radio(
        "Filtrar noticias por tipo de asimetría:",
        options=[
            f"Silenciados por la Derecha ({len(ciegos_der)})",
            f"Silenciados por la Izquierda ({len(ciegos_izq)})",
            f"Exclusivas de 1 Medio ({len(exclusivas_unilaterales)})",
        ],
        horizontal=True,
        key="radio_filter_blindspots"
    )

    if "Silenciados por la Derecha" in filtro_blind_tipo:
        historias_blind = ciegos_der
        color_borde = "#2563EB"
        badge_txt = "🔵 SILENCIADO POR LA DERECHA (Exclusiva Izquierda)"
    elif "Silenciados por la Izquierda" in filtro_blind_tipo:
        historias_blind = ciegos_izq
        color_borde = "#DC2626"
        badge_txt = "🔴 SILENCIADO POR LA IZQUIERDA (Exclusiva Derecha)"
    else:
        historias_blind = exclusivas_unilaterales
        color_borde = "#64748B"
        badge_txt = "⚪ COBERTURA EXCLUSIVA (1 MEDIO)"

    if historias_blind:
        for idx_b, s_b in enumerate(historias_blind):
            medios_b = s_b.medios_presentes
            with st.container():
                st.html(f"""
                <div class="hero-story-card" style="border-left: 4px solid {color_borde}; padding: 1.15rem 1.45rem; margin-bottom: 0.95rem;">
                    <a href="/radar?story={s_b.cluster_id}" target="_self" class="hero-card-top-link" title="Pulsar para analizar en el Radar">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.35rem;">
                            <span style="font-size: 0.72rem; font-weight: 800; font-family: 'JetBrains Mono', monospace; color: {color_borde};">{badge_txt}</span>
                            <span style="font-size: 0.72rem; color: #64748B;">{s_b.num_noticias} artículos en {len(medios_b)} medios</span>
                        </div>
                        <div class="hero-title" style="font-size: 1.05rem; font-weight: 800; margin-bottom: 0.5rem; line-height: 1.35;">
                            {s_b.titulo_representativo}
                        </div>
                    </a>
                    <div class="hero-card-bottom-row">
                        {render_badges_medios_html(medios_b)}
                        <a href="/radar?story={s_b.cluster_id}" target="_self" class="hero-cta-link" style="color: {color_borde};">Analizar en el Radar ↗</a>
                    </div>
                </div>
                """)
    else:
        st.info("No hay historias en esta categoría de puntos ciegos.")


# ==============================================================================
# PÁGINA 4: 📰 PERFIL DE MEDIO (OBSERVATORIO Y COBERTURA POR CABECERA)
# ==============================================================================
def pagina_medio():
    # Sincronizar medio desde query params (?m=...) si viene de un enlace
    qp_m = st.query_params.get("m")
    if qp_m:
        m_val = str(qp_m).strip()
        for can in INFO_MEDIOS.keys():
            if m_val.lower() == can.lower():
                st.session_state["medio_seleccionado"] = can
                break
        else:
            st.session_state["medio_seleccionado"] = m_val

    medio_actual = st.session_state.get("medio_seleccionado", "El País")

    # Fila superior: botones volver / radar y selector de medio
    col_v, col_r, col_sel, col_cnt = st.columns([1.2, 1.4, 5.4, 2.0], gap="small")
    with col_v:
        if st.button("← Portada", help="Volver a la portada de inicio", key="btn_back_from_media"):
            st.switch_page(p_inicio)

    with col_r:
        if st.button("📡 Ir al Radar", help="Ir al Radar de Encuadre", key="btn_radar_from_media"):
            st.switch_page(p_radar)

    def cb_cambio_medio_perfil():
        st.session_state["medio_seleccionado"] = st.session_state["sel_perfil_medio_widget"]
        st.query_params["m"] = st.session_state["medio_seleccionado"]

    lista_medios_disp = list(INFO_MEDIOS.keys())
    idx_m_sel = lista_medios_disp.index(medio_actual) if medio_actual in lista_medios_disp else 0

    with col_sel:
        st.selectbox(
            "Seleccionar Cabecera:",
            options=lista_medios_disp,
            index=idx_m_sel,
            key="sel_perfil_medio_widget",
            on_change=cb_cambio_medio_perfil,
            label_visibility="collapsed"
        )

    # Filtrar noticias del medio en el corpus
    df_medio = df_corpus[df_corpus["medio"] == medio_actual]
    total_arts_m = len(df_medio)

    with col_cnt:
        st.html(f"""
        <div style="font-size: 0.85rem; color: #64748B; padding-top: 0.35rem; font-family: 'JetBrains Mono', monospace; text-align: right;">
            <strong>{total_arts_m}</strong> noticias registradas
        </div>
        """)

    # Ficha técnica y editorial del medio
    info_m = INFO_MEDIOS.get(medio_actual, {"siglas": "MD", "bg": "#475569", "color": "#FFFFFF", "grupo": "General"})
    info_transp = obtener_transparencia_medio(medio_actual)
    bloque_m = clasificar_bloque_editorial(medio_actual)
    prior_m = obtener_prior_editorial(medio_actual)
    logo_b64 = obtener_logo_base64(medio_actual)
    dominio_m = LOGOS_MEDIOS.get(medio_actual, {}).get("dominio", "")

    if bloque_m == "Izquierda":
        badge_bloque_html = f'<span style="background:#FEF2F2; color:#B91C1C; border:1px solid #FECACA; padding:0.25rem 0.6rem; border-radius:4px; font-weight:800; font-size:0.75rem; font-family:\'JetBrains Mono\', monospace;">🔴 ESPECTRO IZQUIERDA · PRIOR: {prior_m:+.2f}</span>'
    elif bloque_m == "Derecha":
        badge_bloque_html = f'<span style="background:#EFF6FF; color:#1D4ED8; border:1px solid #BFDBFE; padding:0.25rem 0.6rem; border-radius:4px; font-weight:800; font-size:0.75rem; font-family:\'JetBrains Mono\', monospace;">🔵 ESPECTRO DERECHA · PRIOR: {prior_m:+.2f}</span>'
    else:
        badge_bloque_html = f'<span style="background:#F8FAFC; color:#475569; border:1px solid #CBD5E1; padding:0.25rem 0.6rem; border-radius:4px; font-weight:800; font-size:0.75rem; font-family:\'JetBrains Mono\', monospace;">⚪ ESPECTRO CENTRO / REGIONAL · PRIOR: {prior_m:+.2f}</span>'

    if logo_b64:
        logo_header_img = f'<img src="{logo_b64}" style="width:48px; height:48px; object-fit:contain; border-radius:8px; border:1px solid #E2E8F0; padding:4px; background:#FFFFFF;" />'
    else:
        logo_header_img = f'<div style="width:48px; height:48px; border-radius:8px; background:{info_m["bg"]}; color:#FFFFFF; display:flex; align-items:center; justify-content:center; font-weight:800; font-size:1.1rem; font-family:\'JetBrains Mono\', monospace;">{info_m["siglas"]}</div>'

    dom_link_html = f'<a href="https://{dominio_m}" target="_blank" style="font-size:0.78rem; color:#64748B; text-decoration:none; margin-left:0.5rem; font-family:\'JetBrains Mono\', monospace;">🌐 {dominio_m} ↗</a>' if dominio_m else ""

    st.html(f"""
    <div style="background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px; padding: 1.5rem; margin-top: 0.5rem; margin-bottom: 1.25rem; box-shadow: 0 2px 4px rgba(15,23,42,0.03);">
        <div style="display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 1rem; margin-bottom: 1.25rem;">
            <div style="display: flex; align-items: center; gap: 1rem;">
                {logo_header_img}
                <div>
                    <div style="display: flex; align-items: center; gap: 0.5rem;">
                        <h2 style="font-size: 1.45rem; font-weight: 800; color: #0F172A; margin: 0;">{medio_actual}</h2>
                        {dom_link_html}
                    </div>
                    <div style="margin-top: 0.35rem;">
                        {badge_bloque_html}
                    </div>
                </div>
            </div>
            <div style="display: flex; gap: 1.2rem; flex-wrap: wrap;">
                <div style="background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 0.6rem 1rem; min-width: 140px;">
                    <div style="font-size: 0.68rem; font-weight: 700; color: #64748B; text-transform: uppercase;">Grupo Editorial</div>
                    <div style="font-size: 0.92rem; font-weight: 800; color: #0F172A; margin-top: 0.15rem;">{info_transp['grupo']}</div>
                </div>
                <div style="background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 0.6rem 1rem; min-width: 140px;">
                    <div style="font-size: 0.68rem; font-weight: 700; color: #64748B; text-transform: uppercase;">Propiedad / Control</div>
                    <div style="font-size: 0.92rem; font-weight: 800; color: #0F172A; margin-top: 0.15rem;">{info_transp['propiedad']}</div>
                </div>
                <div style="background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 8px; padding: 0.6rem 1rem; min-width: 120px;">
                    <div style="font-size: 0.68rem; font-weight: 700; color: #64748B; text-transform: uppercase;">Sede Central</div>
                    <div style="font-size: 0.92rem; font-weight: 800; color: #0F172A; margin-top: 0.15rem;">{info_transp['sede']}</div>
                </div>
            </div>
        </div>
        <div style="background: #F8FAFC; border-left: 3px solid #3B82F6; padding: 0.85rem 1.15rem; border-radius: 0 8px 8px 0; font-size: 0.88rem; color: #334155; line-height: 1.5;">
            <strong>Línea Editorial & Observación Analítica:</strong> {info_transp['perfil']}
        </div>
    </div>
    """)

    # Análisis de cobertura y presencia en acontecimientos
    sucesos_con_medio = [s for s in sucesos_analizados if medio_actual in s.medios_presentes]
    ciegos_izq_m = [s for s in sucesos_analizados if clasificar_punto_ciego(s.medios_presentes)["tipo"] == "Punto Ciego de la Izquierda" and medio_actual in s.medios_presentes]
    ciegos_der_m = [s for s in sucesos_analizados if clasificar_punto_ciego(s.medios_presentes)["tipo"] == "Punto Ciego de la Derecha" and medio_actual in s.medios_presentes]

    col_k1, col_k2, col_k3, col_k4 = st.columns(4)
    with col_k1:
        st.metric("Total Artículos en Corpus", total_arts_m)
    with col_k2:
        st.metric("Sucesos Cubiertos", f"{len(sucesos_con_medio)} de {len(sucesos_analizados)}")
    with col_k3:
        pct_presencia = int(round((len(sucesos_con_medio) / len(sucesos_analizados) * 100))) if sucesos_analizados else 0
        st.metric("Tasa de Presencia Editorial", f"{pct_presencia}%")
    with col_k4:
        st.metric("Presencia en Puntos Ciegos", f"{len(ciegos_izq_m) + len(ciegos_der_m)}")

    st.write("")
    st.markdown(f"#### 📰 Todas las Noticias de {medio_actual} ({total_arts_m})")

    # Buscador interno de artículos de este medio
    q_medio = st.text_input("Filtrar titulares de este medio:", placeholder="Buscar por palabra clave...", key="filtro_noticias_medio")

    df_filtrado_m = df_medio
    if q_medio.strip():
        q_m_clean = q_medio.lower().strip()
        df_filtrado_m = df_medio[
            df_medio["titular"].str.lower().str.contains(q_m_clean, na=False) |
            df_medio["entradilla"].str.lower().str.contains(q_m_clean, na=False)
        ]

    # Mapeo de noticia id a suceso para saber si está en el radar
    art_to_suceso = {}
    for s in sucesos_analizados:
        for n in s.noticias_encuadre:
            if n.medio == medio_actual:
                art_to_suceso[n.id] = s
                art_to_suceso[n.titular.strip().lower()] = s

    if len(df_filtrado_m) == 0:
        st.info(f"No se encontraron noticias de {medio_actual} coincidentes con el filtro.")
    else:
        for idx, row in df_filtrado_m.iterrows():
            tit = row.get("titular", "Sin titular")
            enl = row.get("enlace", "")
            fecha = row.get("fecha_publicacion", "")
            seccion = row.get("seccion", "Nacional")
            es_ag = row.get("es_agencia", False)

            suceso_asoc = art_to_suceso.get(str(row.get("id")), None) or art_to_suceso.get(tit.strip().lower(), None)
            radar_btn_html = ""
            if suceso_asoc:
                radar_btn_html = f'''
                <a href="/radar?story={suceso_asoc.cluster_id}" target="_self" style="background: #EFF6FF; color: #1D4ED8; border: 1px solid #BFDBFE; border-radius: 6px; padding: 0.25rem 0.65rem; font-size: 0.74rem; font-weight: 700; text-decoration: none; font-family: 'JetBrains Mono', monospace; display: inline-flex; align-items: center; gap: 0.3rem;">
                    📡 Analizar acontecimiento en el Radar ↗
                </a>
                '''

            ext_btn_html = ""
            if enl and isinstance(enl, str) and enl.startswith("http"):
                ext_btn_html = f'''
                <a href="{enl}" target="_blank" style="background: #F8FAFC; color: #475569; border: 1px solid #E2E8F0; border-radius: 6px; padding: 0.25rem 0.65rem; font-size: 0.74rem; font-weight: 600; text-decoration: none; display: inline-flex; align-items: center; gap: 0.3rem;">
                    🌐 Leer en {medio_actual} ↗
                </a>
                '''

            ag_badge = '<span style="background:#FEF3C7; color:#92400E; font-size:0.68rem; font-weight:700; padding:0.15rem 0.4rem; border-radius:4px; margin-left:0.5rem;">Teletipo / Agencia</span>' if es_ag else ''

            st.html(f"""
            <div class="hero-story-card" style="padding: 1rem 1.25rem; margin-bottom: 0.65rem;">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.35rem; font-size: 0.74rem; color: #64748B;">
                    <div>
                        <span style="font-weight: 700; color: #334155;">{seccion}</span> · {fecha} {ag_badge}
                    </div>
                </div>
                <div class="hero-title" style="font-size: 1.02rem; font-weight: 800; line-height: 1.35; margin-bottom: 0.65rem;">
                    {tit}
                </div>
                <div style="display: flex; gap: 0.6rem; align-items: center; flex-wrap: wrap;">
                    {radar_btn_html}
                    {ext_btn_html}
                </div>
            </div>
            """)


# ==============================================================================
# DEFINICIÓN DEL ENRUTADOR MULTI-PÁGINA (st.navigation)
# ==============================================================================
p_inicio = st.Page(pagina_inicio, title="Inicio", icon="🏠", url_path="", default=True)
p_radar = st.Page(pagina_radar, title="Radar de Encuadre", icon="📡", url_path="radar")
p_blindspots = st.Page(pagina_blindspots, title="Blindspots", icon="👁️", url_path="blindspots")
p_medio = st.Page(pagina_medio, title="Perfil de Medio", icon="📰", url_path="medio")

pg = st.navigation(
    [p_inicio, p_radar, p_blindspots, p_medio],
    position="hidden"
)


# ==============================================================================
# CABECERA SUPERIOR COMPARTIDA Y NAVEGACIÓN PRINCIPAL
# ==============================================================================
col_brand, col_nav, col_search, col_api, col_sync = st.columns([2.3, 4.7, 1.8, 0.6, 0.6], gap="small")

with col_brand:
    st.html("""
    <div style="padding-top: 0.35rem;">
        <span class="brand-title">NEWS FRAMING RADAR</span>
        <span class="brand-tag">Auditoría Editorial</span>
    </div>
    """)

MAPA_TITULOS = {
    "Inicio": "🏠 Inicio",
    "Radar de Encuadre": "📡 Radar de Encuadre",
    "Blindspots": "👁️ Blindspots",
    "Perfil de Medio": "📰 Perfil de Medio"
}
MAPA_PAGINAS = {
    "🏠 Inicio": p_inicio,
    "📡 Radar de Encuadre": p_radar,
    "👁️ Blindspots": p_blindspots,
    "📰 Perfil de Medio": p_medio
}

opt_act = MAPA_TITULOS.get(pg.title, "🏠 Inicio")

with col_nav:
    sel_sec = st.segmented_control(
        "Sección:",
        options=["🏠 Inicio", "📡 Radar de Encuadre", "👁️ Blindspots", "📰 Perfil de Medio"],
        default=opt_act,
        label_visibility="collapsed",
        key="top_segmented_nav_bar"
    )
    if sel_sec and sel_sec != opt_act:
        st.switch_page(MAPA_PAGINAS[sel_sec])

with col_search:
    search_val = st.text_input(
        "Buscar noticia:",
        value=st.session_state["search_query"],
        placeholder="🔍 Buscar por titular o tema...",
        label_visibility="collapsed",
        key="top_search_box"
    )
    if search_val != st.session_state["search_query"]:
        st.session_state["search_query"] = search_val
        st.session_state["active_cluster_idx"] = 0

with col_api:
    clave_act = st.session_state.get(
        "gemini_api_key",
        os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or GEMINI_API_KEY or ""
    )
    badge_key = "🟢 API" if (clave_act and len(clave_act) > 10) else "🔑 API"
    with st.popover(badge_key, help="Configurar Google Gemini API Key"):
        st.markdown("##### Configuración Gemini API")
        nueva_k = st.text_input("API Key:", value=clave_act, type="password", key="pop_gem_key")
        mod_k = st.selectbox("Modelo:", ["gemini-2.5-flash", "gemini-1.5-flash", "gemini-2.5-pro"], key="pop_gem_mod")
        if st.button("Guardar", type="primary", key="btn_save_key"):
            st.session_state["gemini_api_key"] = nueva_k.strip()
            explicador_llm.api_key = nueva_k.strip()
            explicador_llm.modelo = mod_k
            st.success("Guardada.")
            st.rerun()

with col_sync:
    if st.button("🔄", help="Descargar feeds RSS y logos en disco"):
        with st.spinner("Actualizando feeds y logos..."):
            colector = ColectorRSS()
            nuevas = colector.recolectar_todas()
            if nuevas:
                colector.guardar_incremental(nuevas)
            descargar_logos_si_faltan()
            st.cache_data.clear()
            st.success("Actualizado.")
            st.rerun()

# EJECUCIÓN DE LA PÁGINA ACTIVA DEL ENRUTADOR
pg.run()

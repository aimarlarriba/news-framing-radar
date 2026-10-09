"""
src/dashboard/app.py
Plataforma Editorial y de Inteligencia Periodística: News Framing Radar.

Funcionalidades:
- Cartografía Cartesiana 2D de Encuadre Mediático (Ideología vs Postura)
- Desglose de Espectro Político (Bias Breakdown) y Detección de Puntos Ciegos
- Divergencia Léxica y Batalla del Lenguaje (Vocabulario Exclusivo y Marcos Contrapuestos)
- Síntesis Analítica de Dualidad Editorial mediante Google Gemini API
- Titulares Frente a Frente clasificados por Bloque con Trazabilidad de Agencias
- Transparencia de Grupos de Comunicación y Estructura de Propiedad en España
- Ingestión RSS incremental en tiempo real con deduplicación criptográfica
- Documentación metodológica matemáticamente rigurosa
"""

from collections import Counter
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Permitir ejecucion modular y directa
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import (
    NOTICIAS_PARQUET,
    clasificar_bloque_editorial,
    clasificar_punto_ciego,
    obtener_transparencia_medio,
    TRANSPARENCIA_MEDIOS,
    GEMINI_API_KEY,
)
from src.data.rss_collector import ColectorRSS
from src.features.story_clusterer import AgrupadorSucesos
from src.features.lexical_framing import AnalizadorLexico
from src.models.framing_analyzer import AnalizadorEncuadre
from src.models.llm_explainer import ExplicadorLLM

# ==========================================
# CONFIGURACION DE LA PAGINA Y TEMA
# ==========================================
st.set_page_config(
    page_title="News Framing Radar",
    page_icon="N",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Paleta editorial de alto contraste para las 13 cabeceras espanolas
COLORES_MEDIOS: Dict[str, str] = {
    "El País": "#2563EB",          # Azul Real
    "El Mundo": "#0284C7",         # Azul Cielo
    "ABC": "#B91C1C",              # Rojo Granate
    "elDiario.es": "#059669",      # Verde Esmeralda
    "El Correo": "#EA580C",        # Naranja Teja (País Vasco)
    "La Vanguardia": "#4F46E5",    # Índigo / Azul Profundo
    "El Confidencial": "#0D9488",  # Teal / Verde Azulado
    "El Español": "#E11D48",       # Rosa Carmesí
    "20 Minutos": "#D97706",       # Ámbar
    "InfoLibre": "#9333EA",        # Violeta / Púrpura
    "El Independiente": "#475569", # Pizarra / Gris Oscuro
    "La Razón":         "#1E3A8A", # Azul Marino
    "Público":          "#BE185D", # Magenta Oscuro
}

# ==========================================
# ESTILO EDITORIAL PROFESIONAL (DARK INTELLIGENCE)
# Sin fondos blancos y sin saturacion de emojis
# ==========================================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
    }

    /* Fondo general oscuro de la aplicacion */
    .stApp {
        background-color: #0B0F19;
        color: #F1F5F9;
    }

    /* Cabecera de marca estilo publicacion de analisis */
    .brand-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-end;
        border-bottom: 1px solid #1E293B;
        padding-bottom: 0.85rem;
        margin-bottom: 1.25rem;
    }
    .brand-title {
        font-size: 1.75rem;
        font-weight: 800;
        letter-spacing: -0.03em;
        color: #F8FAFC;
        margin: 0;
        line-height: 1.15;
    }
    .brand-subtitle {
        font-size: 0.85rem;
        color: #94A3B8;
        margin-top: 0.25rem;
    }
    .brand-tag {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.70rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        background: #131C2E;
        color: #38BDF8;
        padding: 0.25rem 0.6rem;
        border-radius: 4px;
        border: 1px solid #1E293B;
    }

    /* Tarjetas KPI ejecutivas */
    .kpi-card {
        background-color: #111C2E;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.75rem;
    }
    .kpi-title {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #64748B;
        margin-bottom: 0.2rem;
    }
    .kpi-number {
        font-size: 1.55rem;
        font-weight: 800;
        color: #F8FAFC;
        line-height: 1.2;
    }
    .kpi-subtext {
        font-size: 0.72rem;
        color: #94A3B8;
        margin-top: 0.25rem;
    }

    /* Barra de Distribucion de Sesgo (Bias Breakdown) */
    .bias-bar-track {
        display: flex;
        height: 14px;
        border-radius: 7px;
        overflow: hidden;
        margin: 0.45rem 0;
        background-color: #1E293B;
        border: 1px solid #334155;
    }
    .bias-bar-izq {
        background: #2563EB;
        color: #FFFFFF;
        font-size: 0.68rem;
        font-weight: 700;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .bias-bar-cen {
        background: #64748B;
        color: #F8FAFC;
        font-size: 0.68rem;
        font-weight: 700;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .bias-bar-der {
        background: #DC2626;
        color: #FFFFFF;
        font-size: 0.68rem;
        font-weight: 700;
        display: flex;
        align-items: center;
        justify-content: center;
    }

    /* Insignias de Punto Ciego */
    .badge-ciego-izq {
        display: inline-block;
        background-color: rgba(220, 38, 38, 0.15);
        border: 1px solid #DC2626;
        color: #FCA5A5;
        padding: 0.2rem 0.55rem;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: 700;
        font-family: 'JetBrains Mono', monospace;
    }
    .badge-ciego-der {
        display: inline-block;
        background-color: rgba(37, 99, 235, 0.15);
        border: 1px solid #2563EB;
        color: #93C5FD;
        padding: 0.2rem 0.55rem;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: 700;
        font-family: 'JetBrains Mono', monospace;
    }
    .badge-bipartidista {
        display: inline-block;
        background-color: rgba(16, 185, 129, 0.15);
        border: 1px solid #10B981;
        color: #6EE7B7;
        padding: 0.2rem 0.55rem;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: 700;
        font-family: 'JetBrains Mono', monospace;
    }
    .badge-neutral {
        display: inline-block;
        background-color: #1E293B;
        border: 1px solid #334155;
        color: #94A3B8;
        padding: 0.2rem 0.55rem;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: 700;
        font-family: 'JetBrains Mono', monospace;
    }

    /* Tarjeta principal del Acontecimiento seleccionado */
    .story-hero-card {
        background-color: #111C2E;
        border: 1px solid #1E293B;
        border-radius: 8px;
        padding: 1rem 1.25rem;
        margin-bottom: 1rem;
    }
    .story-hero-title {
        font-size: 1.18rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.35;
        margin-bottom: 0.4rem;
    }
    .story-hero-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 0.75rem;
        align-items: center;
        font-size: 0.76rem;
        color: #94A3B8;
    }

    /* Tarjetas de espectro editorial */
    .spectrum-card {
        background-color: #111C2E;
        border-radius: 8px;
        padding: 0.95rem;
        border: 1px solid #1E293B;
        min-height: 220px;
    }
    .spectrum-header-izq { border-left: 4px solid #2563EB; }
    .spectrum-header-cen { border-left: 4px solid #64748B; }
    .spectrum-header-der { border-left: 4px solid #DC2626; }

    /* Chips de vocabulario distintivo */
    .term-chip {
        display: inline-block;
        background-color: #0B0F19;
        border: 1px solid #334155;
        border-radius: 4px;
        padding: 0.15rem 0.45rem;
        margin: 0.15rem;
        font-size: 0.75rem;
        font-family: 'JetBrains Mono', monospace;
        color: #E2E8F0;
    }

    /* Item individual de noticia */
    .headline-card {
        background-color: #0F172A;
        border: 1px solid #1E293B;
        border-radius: 6px;
        padding: 0.8rem;
        margin-bottom: 0.65rem;
        transition: border-color 0.15s ease;
    }
    .headline-card:hover {
        border-color: #334155;
    }

    /* Etiquetas de cabecera y origen */
    .outlet-pill {
        display: inline-block;
        padding: 0.15rem 0.5rem;
        border-radius: 4px;
        font-size: 0.72rem;
        font-weight: 700;
        color: #FFFFFF;
    }
    .agency-tag {
        display: inline-block;
        padding: 0.12rem 0.4rem;
        border-radius: 3px;
        font-size: 0.65rem;
        font-weight: 700;
        font-family: 'JetBrains Mono', monospace;
        background-color: #1E293B;
        color: #94A3B8;
        border: 1px solid #334155;
    }
    .editorial-tag {
        display: inline-block;
        padding: 0.12rem 0.4rem;
        border-radius: 3px;
        font-size: 0.65rem;
        font-weight: 700;
        font-family: 'JetBrains Mono', monospace;
        background-color: #1E1B4B;
        color: #A5B4FC;
        border: 1px solid #3730A3;
    }

    /* Tarjeta de Sintesis Gemini AI */
    .gemini-analysis-panel {
        background: #111C2E;
        border: 1px solid #3B82F6;
        border-radius: 8px;
        padding: 1.1rem 1.3rem;
        margin-top: 0.75rem;
        margin-bottom: 1rem;
    }
    .gemini-panel-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 0.5rem;
        border-bottom: 1px solid #1E293B;
        padding-bottom: 0.4rem;
    }
    .gemini-panel-title {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        font-weight: 700;
        color: #60A5FA;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }
    .gemini-panel-badge {
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.68rem;
        background: #1E293B;
        color: #94A3B8;
        border: 1px solid #334155;
        padding: 0.15rem 0.5rem;
        border-radius: 4px;
    }
    .gemini-panel-body {
        font-size: 0.92rem;
        line-height: 1.6;
        color: #E2E8F0;
    }

    /* Contenedor de Choque Linguistico */
    .clash-panel {
        background: #111C2E;
        border: 1px solid #475569;
        border-radius: 8px;
        padding: 0.85rem 1.1rem;
        margin-bottom: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# CARGA Y CACHE DE DATOS
# ==========================================
@st.cache_resource(show_spinner=False)
def cargar_pipeline():
    """Instancia los modelos de NLP en memoria y el conector LLM."""
    agrupador = AgrupadorSucesos()
    analizador = AnalizadorEncuadre()
    analizador_lexico = AnalizadorLexico()
    explicador_llm = ExplicadorLLM()
    return agrupador, analizador, analizador_lexico, explicador_llm


@st.cache_data(show_spinner=False)
def procesar_corpus():
    """Lee el parquet y genera los sucesos analizados."""
    if not NOTICIAS_PARQUET.exists():
        return None, None, None

    df = pd.read_parquet(NOTICIAS_PARQUET)
    df["medio"] = df["medio"].replace({"El Pais": "El País"})
    agrupador, analizador, _, _ = cargar_pipeline()
    resultado = agrupador.procesar(df)
    sucesos_analizados = analizador.analizar_todos(resultado.sucesos_contrastados)
    return df, resultado, sucesos_analizados


# ==========================================
# BARRA LATERAL: AJUSTES Y MODELO
# ==========================================
agrupador, analizador, analizador_lexico, explicador_llm = cargar_pipeline()

with st.sidebar:
    st.markdown("### Configuración")
    st.caption("Plataforma de auditoría algorítmica de encuadre en prensa digital española.")

    with st.expander("Clave API de Google Gemini (Opcional)", expanded=False):
        st.caption("Introduce tu clave gratuita de Google AI Studio (`aistudio.google.com`) para habilitar la síntesis discursiva automática de dualidad editorial:")
        clave_guardada = st.session_state.get(
            "gemini_api_key",
            os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or GEMINI_API_KEY or ""
        )
        key_side = st.text_input("Gemini API Key:", value=clave_guardada, type="password", key="side_gem_key")
        if key_side:
            st.session_state["gemini_api_key"] = key_side
            explicador_llm.api_key = key_side
            st.success("Clave API vinculada.")
        elif clave_guardada:
            st.session_state["gemini_api_key"] = clave_guardada
            explicador_llm.api_key = clave_guardada

    st.markdown("---")
    st.markdown("##### Cabeceras Monitorizadas (13)")
    for medio, col in COLORES_MEDIOS.items():
        st.markdown(
            f'<div style="display: flex; align-items: center; justify-content: space-between; margin-bottom: 0.3rem;">'
            f'<span style="font-size: 0.82rem; color: #E2E8F0;">{medio}</span>'
            f'<span style="width: 10px; height: 10px; border-radius: 2px; background-color: {col};"></span>'
            f'</div>',
            unsafe_allow_html=True
        )


# ==========================================
# CABECERA PRINCIPAL Y METRICAS EJECUTIVAS
# ==========================================
st.markdown("""
<div class="brand-header">
    <div>
        <div class="brand-title">NEWS FRAMING RADAR</div>
        <div class="brand-subtitle">Auditoría Algorítmica de Sesgo Editorial, Ideología, Postura y Encuadre Léxico</div>
    </div>
    <div>
        <span class="brand-tag">Inteligencia Periodística</span>
    </div>
</div>
""", unsafe_allow_html=True)

df_corpus, resultado_clustering, sucesos_analizados = procesar_corpus()

if df_corpus is None or len(df_corpus) == 0:
    st.warning("No se ha encontrado la base de datos de noticias procesadas. Por favor, ejecuta una recolección en la pestaña 'Ingesta RSS en Tiempo Real'.")
    st.stop()

# Fila superior de KPIs ejecutivos
col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns(4)

with col_kpi1:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Noticias Analizadas</div>
        <div class="kpi-number">{len(df_corpus):,}</div>
        <div class="kpi-subtext">{len(df_corpus[df_corpus['es_agencia']])} teletipos de agencia</div>
    </div>
    """, unsafe_allow_html=True)

with col_kpi2:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Acontecimientos Contrastados</div>
        <div class="kpi-number">{len(sucesos_analizados)}</div>
        <div class="kpi-subtext">Cubiertos por ≥ 2 medios independientes</div>
    </div>
    """, unsafe_allow_html=True)

with col_kpi3:
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Puntos Ciegos / Exclusivas</div>
        <div class="kpi-number">{len(resultado_clustering.puntos_ciegos)}</div>
        <div class="kpi-subtext">Historias de cobertura unilateral</div>
    </div>
    """, unsafe_allow_html=True)

with col_kpi4:
    max_pol = sucesos_analizados[0].indice_polarizacion if sucesos_analizados else 0.0
    st.markdown(f"""
    <div class="kpi-card">
        <div class="kpi-title">Máxima Polarización Registrada</div>
        <div class="kpi-number">{max_pol:.3f}</div>
        <div class="kpi-subtext">Índice euclídeo de divergencia [0 a 1]</div>
    </div>
    """, unsafe_allow_html=True)

st.write("")

# ==========================================
# PESTANAS PRINCIPALES DEL SISTEMA
# ==========================================
tab_radar, tab_ciegos, tab_ingesta, tab_metodologia = st.tabs([
    "Radar de Encuadre Editorial",
    "Puntos Ciegos y Cobertura Unilateral",
    "Ingesta RSS en Tiempo Real",
    "Metodología y Modelo"
])

# --------------------------------------------------------------------------
# PESTANA 1: RADAR DE ENCUADRE EDITORIAL (SIN SCROLL INFINITO)
# --------------------------------------------------------------------------
with tab_radar:
    # 1. BARRA DE HERRAMIENTAS Y SELECCION DE HISTORIA
    col_tb1, col_tb2 = st.columns([3, 2])
    with col_tb1:
        filtro_txt = st.text_input(
            "Buscar acontecimiento por término o protagonista:",
            value="",
            placeholder="Ejemplo: Supremo, Mazón, Huelga, Amnistía, Vivienda...",
            key="tb_filtro_txt"
        )
    with col_tb2:
        col_med, col_ord = st.columns(2)
        with col_med:
            filtro_medio = st.selectbox(
                "Filtrar por medio:",
                options=["(Todos)"] + list(COLORES_MEDIOS.keys()),
                key="tb_filtro_medio"
            )
        with col_ord:
            orden_portada = st.selectbox(
                "Criterio de ordenación:",
                ["Mayor Polarización", "Puntos Ciegos", "Mayor Relevancia (Fuentes)"],
                key="tb_orden_portada"
            )

    # Filtrar sucesos segun parametros
    sucesos_filtrados = list(sucesos_analizados)
    if filtro_txt.strip():
        q_norm = filtro_txt.lower().strip()
        sucesos_filtrados = [
            s for s in sucesos_filtrados
            if q_norm in s.titulo_representativo.lower()
            or any(q_norm in ent.lower() for ent in s.entidades_nucleares)
            or any(q_norm in n.titular.lower() for n in s.noticias_encuadre)
        ]

    if filtro_medio != "(Todos)":
        sucesos_filtrados = [s for s in sucesos_filtrados if filtro_medio in s.medios_presentes]

    if not sucesos_filtrados:
        st.info("No se encontraron temas con esos criterios. Mostrando todos los sucesos disponibles.")
        sucesos_filtrados = list(sucesos_analizados)

    if orden_portada == "Mayor Polarización":
        sucesos_filtrados.sort(key=lambda s: s.indice_polarizacion, reverse=True)
    elif orden_portada == "Puntos Ciegos":
        sucesos_filtrados.sort(key=lambda s: clasificar_punto_ciego(s.medios_presentes)["es_ciego"], reverse=True)
    elif orden_portada == "Mayor Relevancia (Fuentes)":
        sucesos_filtrados.sort(key=lambda s: s.num_noticias, reverse=True)

    opciones_sucesos = {
        f"[{i+1:02d}] Pol: {s.indice_polarizacion:.3f} | {s.titulo_representativo[:78]}...": s
        for i, s in enumerate(sucesos_filtrados)
    }
    opciones_keys = list(opciones_sucesos.keys())

    # Feed opcional en tarjetas de portada (colapsable para no alargar la pagina)
    with st.expander("Explorar Portadas en Tarjetas de Resumen (Ground News Style)", expanded=False):
        st.caption("Haz clic en cualquier acontecimiento para fijarlo como historia activa:")
        cols_cards = st.columns(2)
        for idx_c, s_item in enumerate(sucesos_filtrados[:6]):
            info_b = clasificar_punto_ciego(s_item.medios_presentes)
            badge_ciego = ""
            if info_b["tipo"] == "Punto Ciego de la Izquierda":
                badge_ciego = '<span class="badge-ciego-izq">PUNTO CIEGO: IZQUIERDA</span>'
            elif info_b["tipo"] == "Punto Ciego de la Derecha":
                badge_ciego = '<span class="badge-ciego-der">PUNTO CIEGO: DERECHA</span>'

            card_preview_html = (
                f'<div style="background-color: #111C2E; border: 1px solid #1E293B; border-radius: 8px; padding: 0.85rem; margin-bottom: 0.75rem;">\n'
                f'<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.35rem; flex-wrap: wrap; gap: 0.3rem;">\n'
                f'<span style="font-size: 0.72rem; color: #94A3B8;">{s_item.num_noticias} fuentes · Pol: {s_item.indice_polarizacion:.3f}</span>\n'
                f'{badge_ciego}\n'
                f'</div>\n'
                f'<div style="font-weight: 700; font-size: 0.88rem; color: #F1F5F9; line-height: 1.3; margin-bottom: 0.4rem;">\n'
                f'{s_item.titulo_representativo}\n'
                f'</div>\n'
                f'<div class="bias-bar-track" style="height: 8px;">\n'
                f'<div class="bias-bar-izq" style="width: {info_b["pct_izq"]}%;"></div>\n'
                f'<div class="bias-bar-cen" style="width: {info_b["pct_cen"]}%;"></div>\n'
                f'<div class="bias-bar-der" style="width: {info_b["pct_der"]}%;"></div>\n'
                f'</div>\n'
                f'</div>'
            )
            with cols_cards[idx_c % 2]:
                st.markdown(card_preview_html, unsafe_allow_html=True)
                if st.button(f"Fijar #{idx_c+1}", key=f"btn_c_{s_item.cluster_id}"):
                    clave_sel = next((k for k, v in opciones_sucesos.items() if v.cluster_id == s_item.cluster_id), None)
                    if clave_sel:
                        st.session_state["sel_suceso_radar"] = clave_sel
                        st.session_state["suceso_activo_id"] = s_item.cluster_id
                    st.rerun()

    # Sincronizacion de seleccion limpia sin warning de Streamlit
    id_activo = st.session_state.get("suceso_activo_id")
    if id_activo:
        for k, v in opciones_sucesos.items():
            if v.cluster_id == id_activo:
                st.session_state["sel_suceso_radar"] = k
                break
    elif "sel_suceso_radar" not in st.session_state or st.session_state["sel_suceso_radar"] not in opciones_keys:
        st.session_state["sel_suceso_radar"] = opciones_keys[0]

    seleccion_str = st.selectbox(
        "Acontecimiento seleccionado:",
        options=opciones_keys,
        key="sel_suceso_radar"
    )
    suceso = opciones_sucesos[seleccion_str]
    st.session_state["suceso_activo_id"] = suceso.cluster_id

    # 2. PANEL EJECUTIVO DEL ACONTECIMIENTO (HERO CARD COMPACTO)
    medios_suceso = suceso.medios_presentes
    total_medios = len(medios_suceso)
    info_ciego = clasificar_punto_ciego(medios_suceso)

    pct_izq = info_ciego["pct_izq"]
    pct_cen = info_ciego["pct_cen"]
    pct_der = info_ciego["pct_der"]

    medios_por_bloque = {"Izquierda": [], "Centro": [], "Derecha": []}
    for m in medios_suceso:
        b = clasificar_bloque_editorial(m)
        medios_por_bloque[b].append(m)

    if info_ciego["tipo"] == "Punto Ciego de la Izquierda":
        pill_status = '<span class="badge-ciego-izq">PUNTO CIEGO: IZQUIERDA (Exclusiva Bloque Conservador)</span>'
    elif info_ciego["tipo"] == "Punto Ciego de la Derecha":
        pill_status = '<span class="badge-ciego-der">PUNTO CIEGO: DERECHA (Exclusiva Bloque Progresista)</span>'
    elif info_ciego["tipo"] == "Cobertura Bipartidista":
        pill_status = '<span class="badge-bipartidista">COBERTURA PLURAL BIPARTIDISTA</span>'
    else:
        pill_status = '<span class="badge-neutral">COBERTURA MODERADA / REGIONAL</span>'

    protagonistas_str = " · ".join(suceso.entidades_nucleares) if suceso.entidades_nucleares else "No especificados"
    pol_tag = "Alta Divergencia" if suceso.indice_polarizacion > 0.20 else ("Divergencia Media" if suceso.indice_polarizacion > 0.08 else "Consenso Editorial")

    st.markdown(f"""
    <div class="story-hero-card">
        <div style="display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 0.5rem; margin-bottom: 0.35rem;">
            <div class="story-hero-title">{suceso.titulo_representativo}</div>
            <div>{pill_status}</div>
        </div>
        <div class="story-hero-meta">
            <span><strong>Fuentes:</strong> {suceso.num_noticias} noticias de {total_medios} medios</span>
            <span>·</span>
            <span><strong>Polarización:</strong> {suceso.indice_polarizacion:.4f} ({pol_tag})</span>
            <span>·</span>
            <span><strong>Protagonistas:</strong> {protagonistas_str}</span>
        </div>
        <div class="bias-bar-track">
            <div class="bias-bar-izq" style="width: {pct_izq}%;">{f'{pct_izq}%' if pct_izq >= 12 else ''}</div>
            <div class="bias-bar-cen" style="width: {pct_cen}%;">{f'{pct_cen}%' if pct_cen >= 12 else ''}</div>
            <div class="bias-bar-der" style="width: {pct_der}%;">{f'{pct_der}%' if pct_der >= 12 else ''}</div>
        </div>
        <div style="display: flex; justify-content: space-between; font-size: 0.76rem; color: #94A3B8; flex-wrap: wrap; gap: 0.4rem;">
            <span style="color: #93C5FD;">Izquierda ({pct_izq}%): {', '.join(medios_por_bloque['Izquierda']) or 'Ninguno'}</span>
            <span style="color: #CBD5E1;">Centro ({pct_cen}%): {', '.join(medios_por_bloque['Centro']) or 'Ninguno'}</span>
            <span style="color: #FCA5A5;">Derecha ({pct_der}%): {', '.join(medios_por_bloque['Derecha']) or 'Ninguno'}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # 3. SUB-PESTAÑAS ERGONÓMICAS (RESUELVE EL PROBLEMA DE LA PÁGINA INFINITA)
    subtab_mapa, subtab_encuadre, subtab_titulares, subtab_transparencia = st.tabs([
        "Cartografía 2D (Radar)",
        "Encuadre & Síntesis Analítica",
        "Titulares Frente a Frente",
        "Transparencia Editorial"
    ])

    # ----------------------------------------------------------------------
    # SUB-PESTANA A: CARTOGRAFIA 2D
    # ----------------------------------------------------------------------
    with subtab_mapa:
        fig = go.Figure()

        # Ejes de cruce en el origen
        fig.add_hline(y=0, line_dash="dash", line_color="#334155", line_width=1.5)
        fig.add_vline(x=0, line_dash="dash", line_color="#334155", line_width=1.5)

        # 1. Puntos individuales de cada noticia
        for n in suceso.noticias_encuadre:
            color_medio = COLORES_MEDIOS.get(n.medio, "#94A3B8")
            fig.add_trace(go.Scatter(
                x=[n.score_ideologico],
                y=[n.score_tono],
                mode="markers",
                marker=dict(size=12, color=color_medio, opacity=0.45),
                name=f"{n.medio} (Noticia)",
                text=f"<b>[{n.medio}]</b><br>{n.titular}<br>X (Ideología): {n.score_ideologico:+.3f}<br>Y (Postura): {n.score_tono:+.3f}",
                hoverinfo="text",
                showlegend=False
            ))

        # 2. Centroides promedio de cada cabecera
        for medio, (x_m, y_m) in suceso.coordenadas_por_medio.items():
            color_medio = COLORES_MEDIOS.get(medio, "#94A3B8")
            fig.add_trace(go.Scatter(
                x=[x_m],
                y=[y_m],
                mode="markers+text",
                marker=dict(size=22, color=color_medio, line=dict(width=2, color="#FFFFFF")),
                name=medio,
                text=[f"  <b>{medio}</b>"],
                textposition="middle right",
                textfont=dict(size=12, color="#F8FAFC", family="Plus Jakarta Sans"),
                hovertext=f"<b>Centroide Editorial: {medio}</b><br>Ideología (X): {x_m:+.3f}<br>Postura (Y): {y_m:+.3f}",
                hoverinfo="text"
            ))

        # 3. Calculo adaptativo de rangos de ejes
        puntos_x = [n.score_ideologico for n in suceso.noticias_encuadre] + [x for x, _ in suceso.coordenadas_por_medio.values()]
        puntos_y = [n.score_tono for n in suceso.noticias_encuadre] + [y for _, y in suceso.coordenadas_por_medio.values()]

        if puntos_x and puntos_y:
            min_x, max_x = min(min(puntos_x), -0.15), max(max(puntos_x), 0.15)
            min_y, max_y = min(min(puntos_y), -0.15), max(max(puntos_y), 0.15)
            span_x, span_y = max_x - min_x, max_y - min_y
            pad_x, pad_y = max(0.10, span_x * 0.16), max(0.10, span_y * 0.16)

            lim_x_min = max(-1.10, min_x - pad_x)
            lim_x_max = min(1.10, max_x + pad_x + 0.10)
            lim_y_min = max(-1.10, min_y - pad_y)
            lim_y_max = min(1.10, max_y + pad_y)
        else:
            lim_x_min, lim_x_max = -0.55, 0.55
            lim_y_min, lim_y_max = -0.45, 0.45

        anotaciones_cuadrantes = [
            dict(x=lim_x_max * 0.72, y=lim_y_max * 0.82, text="<b>APOYO / DERECHA</b><br>(Orden, defensa, seguridad)", showarrow=False, font=dict(color="#60A5FA", size=10)),
            dict(x=lim_x_min * 0.72, y=lim_y_max * 0.82, text="<b>APOYO / IZQUIERDA</b><br>(Aval a reformas, causas sociales)", showarrow=False, font=dict(color="#34D399", size=10)),
            dict(x=lim_x_min * 0.72, y=lim_y_min * 0.82, text="<b>CONDENA / IZQUIERDA</b><br>(Denuncia de abusos, desahucios)", showarrow=False, font=dict(color="#FBBF24", size=10)),
            dict(x=lim_x_max * 0.72, y=lim_y_min * 0.82, text="<b>CONDENA / DERECHA</b><br>(Crítica a cesiones, ilegalidad)", showarrow=False, font=dict(color="#F87171", size=10)),
        ]

        fig.update_layout(
            title=dict(
                text=f"Dispersión Editorial 2D: {suceso.titulo_representativo[:55]}...",
                font=dict(size=14, color="#F8FAFC")
            ),
            xaxis_title="◀ Izquierda / Progresismo  (Eje X - Ideología)  Derecha / Conservadurismo ▶",
            yaxis_title="◀ Condena / Rechazo  (Eje Y - Postura)  Apoyo / Legitimación ▶",
            xaxis=dict(range=[lim_x_min, lim_x_max], zeroline=False, gridcolor="#1E293B"),
            yaxis=dict(range=[lim_y_min, lim_y_max], zeroline=False, gridcolor="#1E293B"),
            annotations=anotaciones_cuadrantes,
            plot_bgcolor="#0B0F19",
            paper_bgcolor="#0B0F19",
            font=dict(color="#F8FAFC", family="Plus Jakarta Sans"),
            height=540,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
        )

        st.plotly_chart(fig, width="stretch")

        # Tabla resumen compacta de centroides
        df_coords = pd.DataFrame([
            {
                "Medio": m,
                "Bloque": clasificar_bloque_editorial(m),
                "Score Ideológico (X)": f"{coords[0]:+.3f}",
                "Score Postura (Y)": f"{coords[1]:+.3f}",
            }
            for m, coords in sorted(suceso.coordenadas_por_medio.items(), key=lambda item: item[1][0])
        ])
        with st.expander("Ver tabla cuantitativa de coordenadas editoriales", expanded=False):
            st.dataframe(df_coords, width="stretch", hide_index=True)

    # ----------------------------------------------------------------------
    # SUB-PESTANA B: ENCUADRE & SINTESIS ANALITICA
    # ----------------------------------------------------------------------
    with subtab_encuadre:
        suceso_cluster_sel = next(
            (s for s in resultado_clustering.sucesos_contrastados if s.cluster_id == suceso.cluster_id),
            None
        )
        analisis_lex = None
        if suceso_cluster_sel:
            analisis_lex = analizador_lexico.analizar_suceso(
                suceso_cluster_sel,
                analizador_framing=analizador,
                descubrir_automaticos=True
            )

        enfoques = getattr(analisis_lex, "enfoques_por_bloque", {}) if analisis_lex else {}
        pares_detectados_suceso = getattr(analisis_lex, "pares_detectados", []) if analisis_lex else []
        dilemas_directos = [p for p in pares_detectados_suceso if p.es_conflicto_directo]

        # 1. Batalla del lenguaje y dilemas directos
        if dilemas_directos:
            st.markdown("##### Batalla del Lenguaje Detectada (Dilemas Léxicos Contrapuestos)")
            for dil in dilemas_directos:
                medios_a_str = ", ".join(dil.usos_a.keys())
                medios_b_str = ", ".join(dil.usos_b.keys())
                st.markdown(f"""
                <div class="clash-panel">
                    <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.6rem;">
                        <div>
                            <span style="font-size: 0.76rem; color: #93C5FD;">{medios_a_str}:</span><br>
                            <span style="font-size: 1.15rem; font-weight: 800; color: #60A5FA;">« {dil.termino_a} »</span>
                        </div>
                        <div style="font-family: 'JetBrains Mono', monospace; font-size: 0.85rem; font-weight: 700; color: #94A3B8;">VS</div>
                        <div style="text-align: right;">
                            <span style="font-size: 0.76rem; color: #FCA5A5;">{medios_b_str}:</span><br>
                            <span style="font-size: 1.15rem; font-weight: 800; color: #F87171;">« {dil.termino_b} »</span>
                        </div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        # 2. Tarjetas de espectro editorial por bloque
        if enfoques:
            st.markdown("##### Ángulo Editorial y Términos Distintivos por Espectro")

            config_bloques = {
                "Izquierda": {"clase": "spectrum-header-izq", "color": "#2563EB", "titulo": "Bloque Progresista"},
                "Centro": {"clase": "spectrum-header-cen", "color": "#64748B", "titulo": "Bloque Moderado / Regional"},
                "Derecha": {"clase": "spectrum-header-der", "color": "#DC2626", "titulo": "Bloque Conservador"}
            }

            cols_enfoque = st.columns(len(enfoques))
            for idx, (b_nom, enf) in enumerate(enfoques.items()):
                cfg = config_bloques.get(b_nom, {"clase": "spectrum-header-cen", "color": "#64748B", "titulo": b_nom})
                with cols_enfoque[idx]:
                    chips_html = "".join([f'<span class="term-chip">«{tk}»</span>' for tk in enf.terminos_clave])
                    st.markdown(f"""
                    <div class="spectrum-card {cfg['clase']}">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.4rem;">
                            <span style="font-weight: 800; font-size: 0.92rem; color: {cfg['color']}; text-transform: uppercase;">{cfg['titulo']}</span>
                            <span style="font-size: 0.74rem; color: #94A3B8;">{', '.join(enf.medios)}</span>
                        </div>
                        <div style="margin-bottom: 0.5rem;">
                            <span style="font-size: 0.76rem; color: #94A3B8;">Dimensión dominante:</span><br>
                            <span style="font-size: 0.92rem; font-weight: 700; color: #F1F5F9;">{enf.dimension_dominante}</span>
                        </div>
                        <div style="margin-bottom: 0.5rem;">
                            <span style="font-size: 0.76rem; color: #94A3B8;">Términos distintivos:</span><br>
                            <div style="margin-top: 0.2rem;">{chips_html or '<span style="font-size: 0.75rem; color: #64748B;">Léxico transversal</span>'}</div>
                        </div>
                        <div style="border-top: 1px dashed #1E293B; padding-top: 0.45rem; font-size: 0.80rem; color: #CBD5E1; font-style: italic;">
                            "{enf.titular_destacado}"
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

            st.write("")

            # 3. Síntesis analítica con Google Gemini (Resiliente, sin 404 de modelos obsoletos)
            key_actual = (
                st.session_state.get("gemini_api_key")
                or os.getenv("GEMINI_API_KEY")
                or os.getenv("GOOGLE_API_KEY")
                or GEMINI_API_KEY
                or ""
            ).strip()
            if key_actual:
                explicador_llm.api_key = key_actual

            sintesis_llm = None
            if explicador_llm.esta_disponible:
                with st.spinner("Sintetizando divergencia discursiva con Gemini..."):
                    sintesis_llm = explicador_llm.sintetizar_dualidad(
                        cluster_id=suceso.cluster_id,
                        titulo_suceso=suceso.titulo_representativo,
                        enfoques_por_bloque=enfoques,
                        noticias=[{"medio": n.medio, "titular": n.titular} for n in suceso.noticias_encuadre]
                    )

            if sintesis_llm:
                st.markdown(f"""
                <div class="gemini-analysis-panel">
                    <div class="gemini-panel-header">
                        <span class="gemini-panel-title">SÍNTESIS EDITORIAL DISCURSIVA</span>
                        <span class="gemini-panel-badge">{explicador_llm.modelo}</span>
                    </div>
                    <div class="gemini-panel-body">
                        {sintesis_llm}
                    </div>
                </div>
                """, unsafe_allow_html=True)
            elif explicador_llm.esta_disponible and not sintesis_llm:
                err_msg = getattr(explicador_llm, "ultimo_error", None) or "No se pudo obtener síntesis de Gemini."
                st.warning(f"Aviso de Gemini API: {err_msg}")
                if st.button("Reintentar llamada", key=f"btn_retry_gem_{suceso.cluster_id}"):
                    explicador_llm._cache_sintesis.pop(suceso.cluster_id, None)
                    st.rerun()
            else:
                with st.expander("Activar Síntesis Narrativa con Gemini AI (Opcional)", expanded=False):
                    st.caption("Introduce una clave gratuita de Google AI Studio (`aistudio.google.com`) para habilitar la explicación discursiva:")
                    col_k1, col_k2 = st.columns([4, 1])
                    with col_k1:
                        nueva_key = st.text_input(
                            "Gemini API Key:",
                            type="password",
                            key=f"gem_inline_{suceso.cluster_id}",
                            label_visibility="collapsed",
                            placeholder="Pega tu API Key de AI Studio (AIza...)"
                        )
                    with col_k2:
                        if st.button("Activar", key=f"btn_act_{suceso.cluster_id}"):
                            if nueva_key:
                                st.session_state["gemini_api_key"] = nueva_key.strip()
                                explicador_llm.api_key = nueva_key.strip()
                                st.rerun()

    # ----------------------------------------------------------------------
    # SUB-PESTANA C: TITULARES FRENTE A FRENTE
    # ----------------------------------------------------------------------
    with subtab_titulares:
        st.caption("Comparativa directa de cómo titula cada bloque político y qué términos prioriza:")
        col_izq, col_cen, col_der = st.columns(3)

        noticias_por_bloque = {"Izquierda": [], "Centro": [], "Derecha": []}
        for n in suceso.noticias_encuadre:
            b = clasificar_bloque_editorial(n.medio)
            noticias_por_bloque[b].append(n)

        def renderizar_columna_titulares(col, titulo_col, color_cabecera, lista_noticias):
            with col:
                st.markdown(f"""
                <div style="border-bottom: 2px solid {color_cabecera}; padding-bottom: 0.35rem; margin-bottom: 0.75rem;">
                    <span style="font-size: 0.95rem; font-weight: 800; color: {color_cabecera}; text-transform: uppercase;">{titulo_col}</span>
                    <span style="font-size: 0.75rem; color: #94A3B8; margin-left: 0.4rem;">({len(lista_noticias)})</span>
                </div>
                """, unsafe_allow_html=True)

                if lista_noticias:
                    for notic in lista_noticias:
                        col_m = COLORES_MEDIOS.get(notic.medio, "#64748B")
                        tfs_medio = []
                        if analisis_lex and notic.medio in analisis_lex.terminos_por_medio:
                            tfs_medio = [tf for tf in analisis_lex.terminos_por_medio[notic.medio] if tf.carga_total >= 0.22][:3]

                        chips_html = ""
                        for tf in tfs_medio:
                            chips_html += f'<span class="term-chip" title="{tf.dimension_framing}">«{tf.termino}»</span>'

                        transp = obtener_transparencia_medio(notic.medio)
                        es_ag = getattr(notic, "es_agencia", False)
                        badge_formato = '<span class="agency-tag">TELETIPO AGENCIA</span>' if es_ag else '<span class="editorial-tag">REDACCIÓN PROPIA</span>'
                        enlace_html = f'<a href="{notic.enlace}" target="_blank" style="color: #38BDF8; font-size: 0.72rem; text-decoration: none;">Leer original ↗</a>' if getattr(notic, "enlace", "") else ''

                        st.markdown(f"""
                        <div class="headline-card" style="border-left: 3px solid {col_m};">
                            <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.35rem; flex-wrap: wrap; gap: 0.35rem;">
                                <div>
                                    <span class="outlet-pill" style="background-color: {col_m};">{notic.medio}</span>
                                    <span style="font-size: 0.72rem; color: #94A3B8;"> · {transp['grupo']}</span>
                                </div>
                                <div>
                                    {badge_formato}
                                    <span style="font-size: 0.70rem; color: #94A3B8; margin-left: 0.3rem;">X: {notic.score_ideologico:+.2f}</span>
                                </div>
                            </div>
                            <div style="font-weight: 600; font-size: 0.90rem; color: #F1F5F9; line-height: 1.35; margin-bottom: 0.35rem;">
                                {notic.titular}
                            </div>
                            {f'<div style="margin-top: 0.3rem;">{chips_html}</div>' if chips_html else ''}
                            {f'<div style="margin-top: 0.35rem; text-align: right;">{enlace_html}</div>' if enlace_html else ''}
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div style="background-color: #0F172A; border: 1px dashed #1E293B; border-radius: 6px; padding: 1.25rem 0.8rem; text-align: center; color: #64748B; font-size: 0.82rem;">
                        Punto Ciego: Ningún medio de este bloque cubrió esta historia.
                    </div>
                    """, unsafe_allow_html=True)

        renderizar_columna_titulares(col_izq, "Bloque Izquierda", "#2563EB", noticias_por_bloque["Izquierda"])
        renderizar_columna_titulares(col_cen, "Bloque Centro", "#64748B", noticias_por_bloque["Centro"])
        renderizar_columna_titulares(col_der, "Bloque Derecha", "#DC2626", noticias_por_bloque["Derecha"])

    # ----------------------------------------------------------------------
    # SUB-PESTANA D: TRANSPARENCIA EDITORIAL & PROPIEDAD
    # ----------------------------------------------------------------------
    with subtab_transparencia:
        st.markdown("##### Estructura de Propiedad de los Medios en Cobertura")
        st.caption("Grupos editoriales, accionistas significativos y sede corporativa:")
        df_transp = pd.DataFrame([
            {
                "Medio": m,
                "Bloque": clasificar_bloque_editorial(m),
                "Grupo Editorial": d["grupo"],
                "Estructura Accionarial / Propiedad": d["propiedad"],
                "Sede": d["sede"],
                "Perfil Editorial": d["perfil"]
            }
            for m, d in TRANSPARENCIA_MEDIOS.items()
        ])
        st.dataframe(df_transp, width="stretch", hide_index=True)


# --------------------------------------------------------------------------
# PESTANA 2: PUNTOS CIEGOS Y COBERTURA UNILATERAL
# --------------------------------------------------------------------------
with tab_ciegos:
    st.markdown("### Puntos Ciegos y Asimetría Informativa")
    st.caption("Identificación de acontecimientos cubiertos intensamente por un extremo del espectro político que el bloque contrario ignora o mantiene fuera de su portada.")

    ciegos_izq = []
    ciegos_der = []
    exclusivas_unilaterales = []
    bipartidistas = 0

    for s in sucesos_analizados:
        info_c = clasificar_punto_ciego(s.medios_presentes)
        if info_c["tipo"] == "Punto Ciego de la Izquierda":
            ciegos_izq.append((s, info_c, False))
        elif info_c["tipo"] == "Punto Ciego de la Derecha":
            ciegos_der.append((s, info_c, False))
        elif info_c["tipo"] == "Cobertura Bipartidista":
            bipartidistas += 1

    for s in resultado_clustering.puntos_ciegos:
        info_c = clasificar_punto_ciego(s.medios_presentes)
        if info_c["tipo"] == "Punto Ciego de la Izquierda":
            ciegos_izq.append((s, info_c, True))
        elif info_c["tipo"] == "Punto Ciego de la Derecha":
            ciegos_der.append((s, info_c, True))
        else:
            exclusivas_unilaterales.append((s, info_c, True))

    col_b1, col_b2, col_b3 = st.columns(3)
    with col_b1:
        st.markdown(f"""
        <div class="kpi-card" style="border-top: 3px solid #DC2626;">
            <div class="kpi-title">Puntos Ciegos de la Izquierda</div>
            <div class="kpi-number">{len(ciegos_izq)}</div>
            <div class="kpi-subtext">La derecha cubre, la izquierda omite</div>
        </div>
        """, unsafe_allow_html=True)
    with col_b2:
        st.markdown(f"""
        <div class="kpi-card" style="border-top: 3px solid #2563EB;">
            <div class="kpi-title">Puntos Ciegos de la Derecha</div>
            <div class="kpi-number">{len(ciegos_der)}</div>
            <div class="kpi-subtext">La izquierda cubre, la derecha omite</div>
        </div>
        """, unsafe_allow_html=True)
    with col_b3:
        st.markdown(f"""
        <div class="kpi-card" style="border-top: 3px solid #10B981;">
            <div class="kpi-title">Cobertura Plural Bipartidista</div>
            <div class="kpi-number">{bipartidistas}</div>
            <div class="kpi-subtext">Reportado activamente por ambos bloques</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")

    filtro_vista_ciegos = st.radio(
        "Segmento de análisis:",
        [
            f"Silenciados por la Izquierda ({len(ciegos_izq)})",
            f"Silenciados por la Derecha ({len(ciegos_der)})",
            f"Coberturas Exclusivas de 1 Medio ({len(exclusivas_unilaterales)})",
            "Estadísticas de Cobertura Unilateral por Cabecera"
        ],
        horizontal=True,
        key="rad_filtro_ciegos"
    )

    if "Silenciados por la Izquierda" in filtro_vista_ciegos:
        historias_a_mostrar = ciegos_izq
        texto_alerta = "Historias cubiertas por medios de centro-derecha que no aparecen en la portada de cabeceras progresistas:"
    elif "Silenciados por la Derecha" in filtro_vista_ciegos:
        historias_a_mostrar = ciegos_der
        texto_alerta = "Historias cubiertas por medios progresistas que no aparecen en la portada de cabeceras de centro-derecha:"
    elif "Coberturas Exclusivas" in filtro_vista_ciegos:
        historias_a_mostrar = exclusivas_unilaterales
        texto_alerta = "Historias que una sola cabecera publicó sin eco en otros periódicos:"
    else:
        historias_a_mostrar = None

    if historias_a_mostrar is not None:
        st.caption(texto_alerta)
        if not historias_a_mostrar:
            st.info("No se detectaron historias en este segmento con el corpus actual.")
        else:
            for idx_b, (s_b, info_b, es_excl) in enumerate(historias_a_mostrar, 1):
                tipo_badge = "badge-ciego-izq" if "Izquierda" in info_b["tipo"] else "badge-ciego-der"
                tipo_txt = "PUNTO CIEGO: IZQUIERDA" if "Izquierda" in info_b["tipo"] else "PUNTO CIEGO: DERECHA"

                chips_medios = ""
                for m_b in s_b.medios_presentes:
                    col_mb = COLORES_MEDIOS.get(m_b, "#64748B")
                    tr_mb = obtener_transparencia_medio(m_b)
                    chips_medios += f'<span class="outlet-pill" style="background-color: {col_mb}; font-size: 0.70rem; margin-right: 0.3rem;">{m_b}</span><span style="font-size: 0.70rem; color: #94A3B8; margin-right: 0.5rem;">({tr_mb["grupo"]})</span>'

                with st.expander(f"[{idx_b:02d}] {s_b.titulo_representativo}", expanded=(idx_b <= 2)):
                    st.markdown(f"""
                    <div style="background-color: #111C2E; border-radius: 6px; padding: 0.85rem; border: 1px solid #1E293B; margin-bottom: 0.6rem;">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.35rem; flex-wrap: wrap; gap: 0.35rem;">
                            <span class="{tipo_badge}">{tipo_txt}</span>
                            <span style="font-size: 0.74rem; color: #94A3B8;">{s_b.num_noticias} noticias</span>
                        </div>
                        <div style="margin: 0.4rem 0;">
                            <span style="font-size: 0.74rem; color: #94A3B8;">Medios presentes:</span>
                            <div style="margin-top: 0.2rem;">{chips_medios}</div>
                        </div>
                        <div class="bias-bar-track" style="height: 10px; margin: 0.4rem 0;">
                            <div class="bias-bar-izq" style="width: {info_b["pct_izq"]}%;"></div>
                            <div class="bias-bar-cen" style="width: {info_b["pct_cen"]}%;"></div>
                            <div class="bias-bar-der" style="width: {info_b["pct_der"]}%;"></div>
                        </div>
                        <div style="display: flex; justify-content: space-between; font-size: 0.72rem; color: #94A3B8;">
                            <span>Izq: {info_b["pct_izq"]}%</span>
                            <span>Cen: {info_b["pct_cen"]}%</span>
                            <span>Der: {info_b["pct_der"]}%</span>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    lista_noticias_b = []
                    if hasattr(s_b, "noticias_encuadre"):
                        for n in s_b.noticias_encuadre:
                            lista_noticias_b.append({
                                "medio": n.medio,
                                "titular": n.titular,
                                "entradilla": "",
                                "es_agencia": getattr(n, "es_agencia", False),
                                "enlace": getattr(n, "enlace", "")
                            })
                    elif hasattr(s_b, "noticias"):
                        for n in s_b.noticias:
                            lista_noticias_b.append({
                                "medio": n.get("medio", ""),
                                "titular": n.get("titular", ""),
                                "entradilla": n.get("entradilla", ""),
                                "es_agencia": n.get("es_agencia", False),
                                "enlace": n.get("enlace", "")
                            })

                    for notic_b in lista_noticias_b:
                        m_n = notic_b.get("medio", "")
                        col_mn = COLORES_MEDIOS.get(m_n, "#64748B")
                        es_ag = notic_b.get("es_agencia", False)
                        b_ag = '<span class="agency-tag">TELETIPO</span>' if es_ag else '<span class="editorial-tag">REDACCIÓN</span>'
                        st.markdown(f"""
                        <div style="border-left: 3px solid {col_mn}; padding-left: 0.6rem; margin-bottom: 0.45rem;">
                            <div style="display: flex; justify-content: space-between; align-items: center;">
                                <span style="font-size: 0.76rem; font-weight: 700; color: {col_mn};">{m_n}</span>
                                {b_ag}
                            </div>
                            <div style="font-size: 0.86rem; color: #F1F5F9; font-weight: 600;">{notic_b.get('titular')}</div>
                            {f'<div style="text-align: right;"><a href="{notic_b["enlace"]}" target="_blank" style="color: #38BDF8; font-size: 0.72rem;">Leer original en {m_n} ↗</a></div>' if notic_b.get('enlace') else ''}
                        </div>
                        """, unsafe_allow_html=True)

                    if not es_excl:
                        if st.button("Fijar como suceso activo en el Radar 2D", key=f"btn_nav_ciego_{s_b.cluster_id}"):
                            st.session_state["suceso_activo_id"] = s_b.cluster_id
                            st.info("Acontecimiento seleccionado. Pasa a la pestaña 'Radar de Encuadre Editorial' para ver su análisis 360°.")
    else:
        puntos_ciegos = resultado_clustering.puntos_ciegos
        resumen_ciegos = Counter([s.medios_presentes[0] for s in puntos_ciegos])

        df_ciegos_chart = pd.DataFrame([
            {"Medio": medio, "Historias Exclusivas": count}
            for medio, count in resumen_ciegos.most_common()
        ])

        fig_bar = px.bar(
            df_ciegos_chart,
            x="Medio",
            y="Historias Exclusivas",
            color="Medio",
            color_discrete_map=COLORES_MEDIOS,
            text="Historias Exclusivas",
            title="Volumen de Cobertura Unilateral por Cabecera"
        )
        fig_bar.update_layout(
            plot_bgcolor="#0B0F19",
            paper_bgcolor="#0B0F19",
            font=dict(color="#F8FAFC", family="Plus Jakarta Sans"),
            showlegend=False,
            height=360
        )
        st.plotly_chart(fig_bar, width="stretch")


# --------------------------------------------------------------------------
# PESTANA 3: INGESTA RSS EN TIEMPO REAL
# --------------------------------------------------------------------------
with tab_ingesta:
    st.markdown("### Ingesta RSS en Vivo")
    st.caption("Descarga directa de los canales RSS de las 13 cabeceras monitorizadas con deduplicación criptográfica SHA-256.")

    if st.button("Lanzar Recolección RSS Ahora", type="primary"):
        with st.spinner("Conectando con los canales RSS de los medios digitales..."):
            colector = ColectorRSS()
            nuevas = colector.recolectar_todas()
            if nuevas:
                df_actualizado = colector.guardar_incremental(nuevas)
                st.success(f"Recolección completada. Base de datos actualizada con {len(df_actualizado)} noticias totales.")
                st.cache_data.clear()
                st.rerun()
            else:
                st.warning("No se pudieron descargar nuevas noticias en este momento.")


# --------------------------------------------------------------------------
# PESTANA 4: METODOLOGÍA Y MODELO
# --------------------------------------------------------------------------
with tab_metodologia:
    st.markdown("### Metodología de Auditoría Algorítmica")
    st.caption("Arquitectura transparente y reproducible de Procesamiento de Lenguaje Natural:")

    st.markdown(r"""
    1. **Representación Densa Multilingüe (Sentence-BERT):**  
       Cada noticia se codifica como un vector unitario $\vec{v} \in \mathbb{R}^{384}$ mediante `paraphrase-multilingual-MiniLM-L12-v2`.
    
    2. **Story Clustering con Veto de Entidades (Constrained Hierarchical Clustering):**  
       Agrupamiento jerárquico aglomerativo con enlace promedio y umbral de corte por distancia coseno ($D \le 0.30$).  
       Si dos noticias tienen similitud superficial pero **no comparten protagonistas del titular**, se impone un veto matemático ($D = 1.0$).

    3. **Proyección en Ejes Semánticos Universales:**  
       - **Eje X (Ideológico):** $-1.0$ (Izquierda / Progresismo) $\leftrightarrow$ $+1.0$ (Derecha / Conservadurismo).  
       - **Eje Y (Postura):** $-1.0$ (Condena / Rechazo) $\leftrightarrow$ $+1.0$ (Apoyo / Legitimación).  
       La posición de cada noticia es el producto escalar: $\text{score} = \langle \vec{e}_{\text{noticia}}, \vec{v}_{\text{eje}} \rangle$.

    4. **Batalla del Lenguaje & Encuadre Léxico:**  
       - **Vocabulario Exclusivo:** Palabras significativas que una cabecera elige y que ningún otro medio utiliza al relatar el mismo acontecimiento.  
       - **Dilemas de Encuadre:** Detección de pares antagónicos contrapuestos.

    5. **Índice de Polarización del Acontecimiento:**  
       Calculado como la distancia euclídea media entre los centroides editoriales de las cabeceras que cubren el mismo acontecimiento.
    """)

"""
src/dashboard/app.py
Dashboard Interactivo para News Framing Radar construido con Streamlit y Plotly.

Visualiza:
- Radar 2D de Encuadre Mediático:
    * Eje X (Ideología): Izquierda / Progresismo <---> Derecha / Conservadurismo
    * Eje Y (Postura):   Condena / Rechazo <---> Apoyo / Respaldo
- Índice de Polarización cuantitativo para cada suceso
- Puntos Ciegos y Cobertura Unilateral de cada cabecera
- Ingestión RSS incremental en tiempo real
"""

from collections import Counter
from pathlib import Path
import sys
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Permitir ejecucion modular y directa
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import NOTICIAS_PARQUET
from src.data.rss_collector import ColectorRSS
from src.features.story_clusterer import AgrupadorSucesos
from src.models.framing_analyzer import AnalizadorEncuadre

# ==========================================
# CONFIGURACION DE LA PAGINA Y ESTILO
# ==========================================
st.set_page_config(
    page_title="News Framing Radar",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Paleta editorial personalizada de alta distincion
COLORES_MEDIOS = {
    "El País": "#2563EB",      # Azul Real
    "El Mundo": "#059669",     # Verde Esmeralda
    "ABC": "#D97706",          # Ambar / Naranja
    "elDiario.es": "#DC2626",   # Carmesi
}

# Inyeccion de CSS para un look profesional moderno
st.markdown("""
<style>
    .main-title {
        font-size: 2.3rem;
        font-weight: 800;
        background: linear-gradient(90deg, #3B82F6, #8B5CF6);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
    }
    .subtitle {
        color: #94A3B8;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .outlet-badge {
        display: inline-block;
        padding: 0.25rem 0.6rem;
        border-radius: 9999px;
        font-weight: 600;
        font-size: 0.8rem;
        color: white;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# CARGA Y CACHÉ DE DATOS
# ==========================================
@st.cache_resource(show_spinner=False)
def cargar_pipeline():
    """Instancia los modelos de NLP en memoria."""
    agrupador = AgrupadorSucesos()
    analizador = AnalizadorEncuadre()
    return agrupador, analizador


@st.cache_data(show_spinner=False)
def procesar_corpus():
    """Lee el parquet y genera los sucesos analizados."""
    if not NOTICIAS_PARQUET.exists():
        return None, None, None

    df = pd.read_parquet(NOTICIAS_PARQUET)
    df["medio"] = df["medio"].replace({"El Pais": "El País"})
    agrupador, analizador = cargar_pipeline()
    resultado = agrupador.procesar(df)
    sucesos_analizados = analizador.analizar_todos(resultado.sucesos_contrastados)
    return df, resultado, sucesos_analizados


# ==========================================
# INTERFAZ PRINCIPAL
# ==========================================
st.markdown('<div class="main-title">📡 News Framing Radar</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Auditoría Algorítmica de Sesgo Editorial, Ideología (Izquierda/Derecha) y Postura (Condena/Apoyo) en Prensa Digital</div>', unsafe_allow_html=True)

df_corpus, resultado_clustering, sucesos_analizados = procesar_corpus()

if df_corpus is None or len(df_corpus) == 0:
    st.warning("⚠️ No se ha encontrado la base de datos de noticias procesadas. Por favor, realiza una recolección en la pestaña 'Ingesta en Directo'.")
    st.stop()

# ==========================================
# BARRA SUPERIOR DE METRICAS (KPIs)
# ==========================================
col_kpi1, col_kpi2, col_kpi3, col_kpi4 = st.columns(4)

with col_kpi1:
    st.metric(
        label="Noticias Analizadas",
        value=f"{len(df_corpus):,}",
        delta=f"{len(df_corpus[df_corpus['es_agencia']])} teletipos"
    )

with col_kpi2:
    st.metric(
        label="Sucesos Contrastados",
        value=len(sucesos_analizados),
        delta="≥ 2 medios distintos"
    )

with col_kpi3:
    st.metric(
        label="Puntos Ciegos / Exclusivas",
        value=len(resultado_clustering.puntos_ciegos),
        delta="Cobertura unilateral"
    )

with col_kpi4:
    max_polarizado = sucesos_analizados[0] if sucesos_analizados else None
    st.metric(
        label="Máxima Polarización Hoy",
        value=f"{max_polarizado.indice_polarizacion:.3f}" if max_polarizado else "0.000",
        delta="Escala 0 (Consenso) a 1"
    )

st.write("")

# ==========================================
# PESTANAS DE LA APLICACION
# ==========================================
tab_radar, tab_ciegos, tab_ingesta, tab_metodologia = st.tabs([
    "🎯 Radar 2D de Ideología & Postura",
    "👁️ Puntos Ciegos & Agenda Unilateral",
    "🔄 Ingesta RSS en Directo",
    "🧠 Metodología & Cero Cajas Negras"
])

# --------------------------------------------------------------------------
# TAB 1: RADAR 2D DE POLARIZACION
# --------------------------------------------------------------------------
with tab_radar:
    st.subheader("1. Mapa Cartesiano de Encuadre Editorial")
    st.markdown("Selecciona un suceso del debate nacional o internacional (ej. Guerra de Gaza, Vivienda, Causas Judiciales) para observar la posición editorial en el plano cartesiano.")

    # Selector de suceso ordenado por polarizacion
    opciones_sucesos = {
        f"#{i+1:02d} | [Polarización: {s.indice_polarizacion:.3f}] - {s.titulo_representativo[:75]}...": i
        for i, s in enumerate(sucesos_analizados)
    }

    seleccion_str = st.selectbox(
        "Seleccionar Acontecimiento Informativo:",
        options=list(opciones_sucesos.keys()),
        index=0
    )

    idx_seleccionado = opciones_sucesos[seleccion_str]
    suceso = sucesos_analizados[idx_seleccionado]

    # Metadatos del suceso
    col_meta1, col_meta2 = st.columns([3, 1])
    with col_meta1:
        st.markdown(f"**Titular Referencia:** *{suceso.titulo_representativo}*")
        if suceso.entidades_nucleares:
            st.markdown(f"**Protagonistas Clave Detectados:** `{'`, `'.join(suceso.entidades_nucleares)}`")
    with col_meta2:
        nivel_pol = "Alta 🔥" if suceso.indice_polarizacion > 0.20 else ("Media ⚖️" if suceso.indice_polarizacion > 0.08 else "Baja 🤝")
        st.info(f"**Polarización:** `{suceso.indice_polarizacion:.4f}` ({nivel_pol})")

    # Construir el grafico interactivo 2D con Plotly
    fig = go.Figure()

    # 1. Lineas de cruce en el origen (0, 0)
    fig.add_hline(y=0, line_dash="dash", line_color="#475569", line_width=1.5)
    fig.add_vline(x=0, line_dash="dash", line_color="#475569", line_width=1.5)

    # 2. Puntos individuales de cada noticia (semitransparentes)
    for n in suceso.noticias_encuadre:
        color_medio = COLORES_MEDIOS.get(n.medio, "#94A3B8")
        fig.add_trace(go.Scatter(
            x=[n.score_ideologico],
            y=[n.score_tono],
            mode="markers",
            marker=dict(size=12, color=color_medio, opacity=0.4),
            name=f"{n.medio} (Noticia)",
            text=f"<b>[{n.medio}]</b><br>{n.titular}<br>X (Ideología): {n.score_ideologico:+.3f}<br>Y (Postura): {n.score_tono:+.3f}",
            hoverinfo="text",
            showlegend=False
        ))

    # 3. Centroides promedio de cada periodico (Puntos grandes destacados)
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
            textfont=dict(size=13, color="#E2E8F0"),
            hovertext=f"<b>Centroide Editorial: {medio}</b><br>Ideología (X): {x_m:+.3f}<br>Postura (Y): {y_m:+.3f}",
            hoverinfo="text"
        ))

    # Anotaciones en los 4 cuadrantes del radar
    anotaciones_cuadrantes = [
        dict(x=0.40, y=0.30, text="<b>APOYO / DERECHA</b><br>(Orden, defensa, seguridad)", showarrow=False, font=dict(color="#3B82F6", size=10)),
        dict(x=-0.40, y=0.30, text="<b>APOYO / IZQUIERDA</b><br>(Aval a reformas, causas sociales/Gaza)", showarrow=False, font=dict(color="#10B981", size=10)),
        dict(x=-0.40, y=-0.30, text="<b>CONDENA / IZQUIERDA</b><br>(Denuncia de abusos, desahucios, masacres)", showarrow=False, font=dict(color="#F59E0B", size=10)),
        dict(x=0.40, y=-0.30, text="<b>CONDENA / DERECHA</b><br>(Crítica a cesiones, corrupción, ilegalidad)", showarrow=False, font=dict(color="#EF4444", size=10)),
    ]

    fig.update_layout(
        title=f"Dispersión Editorial 2D: {suceso.titulo_representativo[:55]}...",
        xaxis_title="◀ Izquierda / Progresismo  (Eje X - Ideología)  Derecha / Conservadurismo ▶",
        yaxis_title="◀ Condena / Rechazo / Censura  (Eje Y - Postura)  Apoyo / Respaldo / Legitimación ▶",
        xaxis=dict(range=[-0.55, 0.55], zeroline=False, gridcolor="#1E293B"),
        yaxis=dict(range=[-0.45, 0.45], zeroline=False, gridcolor="#1E293B"),
        annotations=anotaciones_cuadrantes,
        plot_bgcolor="#0F172A",
        paper_bgcolor="#0F172A",
        font=dict(color="#F8FAFC"),
        height=580,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )

    st.plotly_chart(fig, use_container_width=True)

    # Coberturas frente a frente
    st.markdown("#### Cobertura Editorial Comparada:")
    for n in suceso.noticias_encuadre:
        color_medio = COLORES_MEDIOS.get(n.medio, "#64748B")
        col_badge, col_tit, col_scores = st.columns([1.5, 6, 2.5])
        with col_badge:
            st.markdown(f'<span class="outlet-badge" style="background-color: {color_medio};">{n.medio}</span>', unsafe_allow_html=True)
        with col_tit:
            st.write(n.titular)
        with col_scores:
            st.caption(f"Ideología (Izq/Der): **{n.score_ideologico:+.3f}** | Postura (Condena/Apoyo): **{n.score_tono:+.3f}**")

# --------------------------------------------------------------------------
# TAB 2: PUNTOS CIEGOS & AGENDA UNILATERAL
# --------------------------------------------------------------------------
with tab_ciegos:
    st.subheader("2. Puntos Ciegos y Exclusivas (Agenda Setting)")
    st.markdown("¿De qué temas habla cada medio en solitario que sus rivales eligen ignorar?")

    puntos_ciegos = resultado_clustering.puntos_ciegos
    resumen_ciegos = Counter([s.medios_presentes[0] for s in puntos_ciegos])

    # Grafico de barras de historias exclusivas
    df_ciegos_chart = pd.DataFrame([
        {"Medio": medio, "Historias Exclusivas": count, "Color": COLORES_MEDIOS.get(medio, "#94A3B8")}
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
        plot_bgcolor="#0F172A",
        paper_bgcolor="#0F172A",
        font=dict(color="#F8FAFC"),
        showlegend=False,
        height=380
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    # Explorador por medio
    medio_filtro = st.selectbox("Filtrar por periódico:", options=list(COLORES_MEDIOS.keys()))
    historias_medio = [s for s in puntos_ciegos if s.medios_presentes[0] == medio_filtro]

    st.write(f"Mostrando **{len(historias_medio)}** temas cubiertos exclusivamente por **{medio_filtro}**:")
    for i, s in enumerate(historias_medio[:12], 1):
        with st.expander(f"#{i:02d} | {s.titulo_representativo}"):
            for notic in s.noticias:
                st.write(f"**Titular:** {notic['titular']}")
                if notic.get('entradilla'):
                    st.caption(f"**Resumen:** {notic['entradilla']}")
                if notic.get('enlace'):
                    st.markdown(f"[Leer en {medio_filtro}]({notic['enlace']})")

# --------------------------------------------------------------------------
# TAB 3: INGESTA RSS EN DIRECTO
# --------------------------------------------------------------------------
with tab_ingesta:
    st.subheader("3. Actualización de Feeds RSS en Directo")
    st.markdown("Descarga las últimas portadas en tiempo real y agrégalas incrementalmente al corpus con deduplicación criptográfica SHA-256.")

    if st.button("🚀 Lanzar Recolección RSS Ahora", type="primary"):
        with st.spinner("Conectando con El País, El Mundo, ABC y elDiario.es..."):
            colector = ColectorRSS()
            nuevas = colector.recolectar_todas()
            if nuevas:
                df_actualizado = colector.guardar_incremental(nuevas)
                st.success(f"¡Recolección completada! Base de datos actualizada con {len(df_actualizado)} noticias totales.")
                st.cache_data.clear()
                st.rerun()
            else:
                st.warning("No se pudieron descargar nuevas noticias en este momento.")

# --------------------------------------------------------------------------
# TAB 4: METODOLOGÍA & TRANSPARENCIA
# --------------------------------------------------------------------------
with tab_metodologia:
    st.subheader("4. Metodología de Ciencia de Datos (Cero Cajas Negras)")
    st.markdown(r"""
    Esta plataforma aplica procesamiento de lenguaje natural y álgebra lineal transparente sin sesgos de modelo opaco:

    1. **Representación Densa (Sentence-BERT):**  
       Cada noticia se codifica como un vector unitario $ec{v} \in \mathbb{R}^{384}$ mediante `paraphrase-multilingual-MiniLM-L12-v2`.
    
    2. **Story Clustering con Veto de Entidades (Constrained Clustering):**  
       Agrupamiento jerárquico aglomerativo con enlace promedio y umbral de corte por distancia coseno ($D \le 0.30$).  
       Si dos noticias tienen similitud superficial pero **no comparten protagonistas del titular**, se impone un veto matemático ($D = 1.0$).

    3. **Proyección en Ejes Semánticos Universales:**  
       - **Eje X (Ideológico):** $-1.0$ (Izquierda / Progresismo / Derechos humanos) $\leftrightarrow$ $+1.0$ (Derecha / Conservadurismo / Seguridad y orden).  
       - **Eje Y (Postura):** $-1.0$ (Condena / Rechazo / Indignación) $\leftrightarrow$ $+1.0$ (Apoyo / Respaldo / Legitimación).  
       La posición de cada noticia es el producto escalar: $	ext{score} = \langle ec{e}_{	ext{noticia}}, ec{v}_{	ext{eje}} angle$.  
       Este diseño es universal y permite analizar tanto **temas nacionales** (amnistía, vivienda, corrupción) como **conflictos internacionales** (Guerra de Gaza, OTAN, geopolítica).

    4. **Índice de Polarización del Suceso:**  
       Calculado como la distancia euclídea media entre los centroides editoriales de las cabeceras que cubren el mismo acontecimiento.
    """)

"""
src/dashboard/app.py
Dashboard Interactivo para News Framing Radar construido con Streamlit y Plotly.

Visualiza:
- Radar 2D de Encuadre Mediático (Ideología Izq/Der vs Postura Condena/Apoyo)
- Batalla del Lenguaje & Encuadre Léxico (Word Choice, Vocabulario Exclusivo y Pares Contrapuestos)
- Índice de Polarización cuantitativo para cada suceso
- Puntos Ciegos y Cobertura Unilateral de cada cabecera
- Ingestión RSS incremental en tiempo real
"""

from collections import Counter
from pathlib import Path
import sys
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Permitir ejecucion modular y directa
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import NOTICIAS_PARQUET, PARES_LEXICOS_ENCUADRE
from src.data.rss_collector import ColectorRSS
from src.features.story_clusterer import AgrupadorSucesos
from src.features.lexical_framing import AnalizadorLexico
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
    "El País": "#2563EB",          # Azul Real
    "El Mundo": "#0284C7",         # Azul Cielo
    "ABC": "#B91C1C",              # Rojo Granate
    "elDiario.es": "#059669",      # Verde Esmeralda
    "El Correo": "#EA580C",        # Naranja Teja (País Vasco)
    "La Vanguardia": "#4F46E5",    # Índigo / Azul Profundo
    "El Confidencial": "#0D9488",  # Teal / Verde Azulado
    "El Español": "#E11D48",       # Rosa Carmesí
    "20 Minutos": "#F59E0B",       # Ámbar
    "InfoLibre": "#9333EA",        # Violeta / Púrpura
    "El Independiente": "#475569", # Pizarra / Gris Oscuro
    "La Razón":         "#1E3A8A", # Azul Marino
    "Público":          "#BE185D", # Magenta Oscuro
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
    .lexical-chip {
        display: inline-block;
        background-color: #1E293B;
        border: 1px solid #475569;
        border-radius: 6px;
        padding: 0.2rem 0.5rem;
        margin: 0.2rem;
        font-size: 0.85rem;
        color: #E2E8F0;
    }
    .framing-tag {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        background-color: #1E293B;
        border: 1px solid #475569;
        border-radius: 6px;
        padding: 0.25rem 0.55rem;
        margin: 0.25rem;
        font-size: 0.85rem;
        color: #F8FAFC;
    }
    .framing-tag-excl {
        border-color: #A855F7;
        background: linear-gradient(135deg, rgba(168, 85, 247, 0.15), rgba(30, 41, 59, 0.9));
    }
    .tag-badge {
        font-size: 0.70rem;
        padding: 0.1rem 0.3rem;
        border-radius: 4px;
        font-weight: 700;
    }
    .tag-izq { background-color: #065F46; color: #A7F3D0; }
    .tag-der { background-color: #1E40AF; color: #BFDBFE; }
    .tag-condena { background-color: #991B1B; color: #FECACA; }
    .tag-apoyo { background-color: #166534; color: #BBF7D0; }
    .battle-card {
        background: linear-gradient(135deg, #1E293B, #0F172A);
        border: 1px solid #3B82F6;
        border-radius: 12px;
        padding: 1.2rem;
        margin-bottom: 1rem;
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
    analizador_lexico = AnalizadorLexico()
    return agrupador, analizador, analizador_lexico


@st.cache_data(show_spinner=False)
def procesar_corpus():
    """Lee el parquet y genera los sucesos analizados."""
    if not NOTICIAS_PARQUET.exists():
        return None, None, None

    df = pd.read_parquet(NOTICIAS_PARQUET)
    df["medio"] = df["medio"].replace({"El Pais": "El País"})
    agrupador, analizador, _ = cargar_pipeline()
    resultado = agrupador.procesar(df)
    sucesos_analizados = analizador.analizar_todos(resultado.sucesos_contrastados)
    return df, resultado, sucesos_analizados


# ==========================================
# INTERFAZ PRINCIPAL
# ==========================================
st.markdown('<div class="main-title">📡 News Framing Radar</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Auditoría Algorítmica de Sesgo Editorial, Ideología (Izquierda/Derecha), Postura y Batalla del Lenguaje</div>', unsafe_allow_html=True)

df_corpus, resultado_clustering, sucesos_analizados = procesar_corpus()
_, _, analizador_lexico = cargar_pipeline()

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
tab_radar, tab_lexico, tab_ciegos, tab_ingesta, tab_metodologia = st.tabs([
    "🎯 Radar 2D de Ideología & Postura",
    "⚔️ Batalla del Lenguaje & Encuadre Léxico",
    "👁️ Puntos Ciegos & Agenda Unilateral",
    "🔄 Ingesta RSS en Directo",
    "🧠 Metodología & Cero Cajas Negras"
])

# --------------------------------------------------------------------------
# TAB 1: RADAR 2D DE POLARIZACION
# --------------------------------------------------------------------------
with tab_radar:
    st.subheader("1. Mapa Cartesiano de Encuadre Editorial")
    st.markdown("Selecciona un suceso de la agenda informativa para observar la posición editorial en el plano cartesiano.")

    # Selector de suceso ordenado por polarizacion
    opciones_sucesos = {
        f"#{i+1:02d} | [Polarización: {s.indice_polarizacion:.3f}] - {s.titulo_representativo[:75]}...": i
        for i, s in enumerate(sucesos_analizados)
    }

    seleccion_str = st.selectbox(
        "Seleccionar Acontecimiento Informativo:",
        options=list(opciones_sucesos.keys()),
        index=0,
        key="sel_suceso_radar"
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
# TAB 2: BATALLA DEL LENGUAJE & ENCUADRE LÉXICO
# --------------------------------------------------------------------------
with tab_lexico:
    st.subheader("2. Batalla del Lenguaje: Elección de Términos (Word Choice)")
    st.markdown("Comparativa algorítmica de qué términos con **carga política y valor de encuadre** utiliza cada medio para relatar el mismo acontecimiento, descartando automáticamente palabras fácticas o de trámite (como *suceso*, *acontecimiento*, *declaraciones* o fechas).")

    # PARTE A: Análisis léxico del suceso actualmente seleccionado
    st.markdown("### A. Comparativa de Términos de Encuadre por Periódico en este Suceso")
    
    # Encontrar el SucesoCluster correspondiente al suceso seleccionado
    suceso_cluster_sel = next(
        (s for s in resultado_clustering.sucesos_contrastados if s.cluster_id == suceso.cluster_id),
        None
    )

    if suceso_cluster_sel:
        analisis_lex = analizador_lexico.analizar_suceso(suceso_cluster_sel, analizador_framing=analizador, descubrir_automaticos=True)

        # 1. Comparativa de terminos con carga politica por cada cabecera
        st.markdown(f"**Acontecimiento:** *{suceso.titulo_representativo}*")
        
        cols_medios = st.columns(len(analisis_lex.medios_presentes))
        for idx_m, medio_m in enumerate(analisis_lex.medios_presentes):
            with cols_medios[idx_m]:
                color_m = COLORES_MEDIOS.get(medio_m, "#64748B")
                st.markdown(f'<div style="border-top: 3px solid {color_m}; padding-top: 0.5rem; margin-bottom: 0.5rem;">'
                            f'<span class="outlet-badge" style="background-color: {color_m}; font-size: 0.95rem;">{medio_m}</span>'
                            f'</div>', unsafe_allow_html=True)
                
                lista_tfs = analisis_lex.terminos_por_medio.get(medio_m, [])
                if lista_tfs:
                    st.caption("🔥 **Términos con carga política empleados:**")
                    for tf in lista_tfs[:6]:
                        clase_excl = "framing-tag-excl" if tf.es_exclusivo else "framing-tag"
                        excl_label = '<span style="color:#C084FC; font-size: 0.75rem; font-weight:700;">★ Exclusivo</span>' if tf.es_exclusivo else ''
                        
                        badge_ideo = ""
                        if tf.score_ideologico <= -0.10:
                            badge_ideo = f'<span class="tag-badge tag-izq">Izq {tf.score_ideologico:+.2f}</span>'
                        elif tf.score_ideologico >= 0.10:
                            badge_ideo = f'<span class="tag-badge tag-der">Der {tf.score_ideologico:+.2f}</span>'
                            
                        badge_tono = ""
                        if tf.score_postura <= -0.12:
                            badge_tono = '<span class="tag-badge tag-condena">Alarma/Crítica</span>'
                        elif tf.score_postura >= 0.12:
                            badge_tono = '<span class="tag-badge tag-apoyo">Apoyo</span>'

                        st.markdown(
                            f'<div class="{clase_excl}">'
                            f'<span><b>«{tf.termino}»</b></span> '
                            f'{badge_ideo} {badge_tono} {excl_label}'
                            f'</div>',
                            unsafe_allow_html=True
                        )
                else:
                    st.caption("*(Sin términos con sesgo político significativo en este suceso)*")

        st.divider()

        # 2. Choques de Encuadre Descubiertos Dinamicamente por la IA
        choques_activos = getattr(analisis_lex, "choques_encuadre", []) or analisis_lex.pares_automaticos
        if choques_activos:
            st.markdown("#### ⚡ Choques de Encuadre Dialécticos Descubiertos por IA:")
            st.caption("El modelo detecta términos de periódicos distintos que relatan el mismo hecho con afinidad temática pero con encuadres o ideologías antagónicas:")

            for p_auto in choques_activos[:4]:
                col_m_a = COLORES_MEDIOS.get(p_auto.medio_a, "#64748B")
                col_m_b = COLORES_MEDIOS.get(p_auto.medio_b, "#64748B")

                with st.container():
                    st.markdown(f"""
                    <div class="battle-card" style="border-left: 4px solid #A855F7;">
                        <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.8rem;">
                            <div style="flex: 1; min-width: 200px;">
                                <span class="outlet-badge" style="background-color: {col_m_a};">{p_auto.medio_a}</span>
                                <span style="font-size: 1.25rem; font-weight: 700; color: #F1F5F9; margin-left: 0.5rem;">« {p_auto.termino_a} »</span>
                            </div>
                            <div style="color: #A855F7; font-weight: 800; font-size: 1.3rem;">⚡ vs ⚡</div>
                            <div style="flex: 1; min-width: 200px; text-align: right;">
                                <span style="font-size: 1.25rem; font-weight: 700; color: #F1F5F9; margin-right: 0.5rem;">« {p_auto.termino_b} »</span>
                                <span class="outlet-badge" style="background-color: {col_m_b};">{p_auto.medio_b}</span>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)

                    c_m1, c_m2, c_m3, c_m4 = st.columns(4)
                    c_m1.metric("Afinidad Temática", f"{p_auto.afinidad_semantica*100:.1f}%")
                    c_m2.metric("Tensión de Encuadre", f"{p_auto.divergencia_encuadre:.2f}")
                    c_m3.metric("Divergencia Ideológica", f"{p_auto.divergencia_ideologica:.2f}")
                    c_m4.metric("Divergencia Postura", f"{p_auto.divergencia_postura:.2f}")
                    st.write("")
            st.divider()

        # 3. Dilemas preconfigurados tradicionales si coinciden
        if analisis_lex.pares_detectados:
            st.markdown("#### ⚔️ Pares de Encuadre Tradicionales que Coinciden:")
            for par in analisis_lex.pares_detectados:
                with st.container():
                    st.markdown(f"""
                    <div class="battle-card">
                        <h4 style="margin: 0; color: #60A5FA;">Par Contrapuesto: <code>{par.termino_a}</code> vs <code>{par.termino_b}</code></h4>
                        <p style="margin-top: 0.3rem; color: #94A3B8; font-size: 0.9rem;">
                            {'🔥 <b>Conflicto Directo:</b> Los medios eligen términos opuestos para relatar el mismo hecho.' if par.es_conflicto_directo else 'ℹ️ Uso asimétrico de encuadre en el suceso.'}
                        </p>
                    </div>
                    """, unsafe_allow_html=True)

                    col_pa, col_pb = st.columns(2)
                    with col_pa:
                        st.markdown(f"**Medios que usan *{par.termino_a}*:**")
                        if par.usos_a:
                            for m, tits in par.usos_a.items():
                                col_b = COLORES_MEDIOS.get(m, "#64748B")
                                st.markdown(f'<span class="outlet-badge" style="background-color: {col_b};">{m}</span>', unsafe_allow_html=True)
                                for t in tits:
                                    st.caption(f"• {t}")
                        else:
                            st.caption("*(Ningún medio usó este término en este suceso)*")

                    with col_pb:
                        st.markdown(f"**Medios que usan *{par.termino_b}*:**")
                        if par.usos_b:
                            for m, tits in par.usos_b.items():
                                col_b = COLORES_MEDIOS.get(m, "#64748B")
                                st.markdown(f'<span class="outlet-badge" style="background-color: {col_b};">{m}</span>', unsafe_allow_html=True)
                                for t in tits:
                                    st.caption(f"• {t}")
                        else:
                            st.caption("*(Ningún medio usó este término en este suceso)*")
                    st.divider()

    st.write("")

    # PARTE B: Explorador Universal de Pares Léxicos en todo el Corpus
    st.markdown("### B. Explorador Universal de Pares Contrapuestos en el Corpus")
    st.markdown("Comprueba cómo se reparten dos palabras antagónicas en las noticias de todas las cabeceras.")

    col_sel_p1, col_sel_p2 = st.columns([2, 1])

    with col_sel_p1:
        opciones_pares_str = [f"{p[0]}  ⟷  {p[1]}" for p in PARES_LEXICOS_ENCUADRE]
        par_elegido_str = st.selectbox(
            "Seleccionar un dilema léxico predeterminado:",
            options=opciones_pares_str,
            index=0
        )
        idx_par = opciones_pares_str.index(par_elegido_str)
        t_a_def, t_b_def = PARES_LEXICOS_ENCUADRE[idx_par]

    with col_sel_p2:
        usar_personalizado = st.checkbox("✍️ Escribir mi propio par de palabras")

    if usar_personalizado:
        col_in1, col_in2 = st.columns(2)
        with col_in1:
            termino_a_input = st.text_input("Término A (ej. 'Huelga'):", value=t_a_def)
        with col_in2:
            termino_b_input = st.text_input("Término B (ej. 'Disturbios'):", value=t_b_def)
    else:
        termino_a_input = t_a_def
        termino_b_input = t_b_def

    if termino_a_input and termino_b_input:
        resultado_par = analizador_lexico.buscar_par_en_corpus(
            df_corpus,
            termino_a=termino_a_input.strip(),
            termino_b=termino_b_input.strip()
        )

        col_tot1, col_tot2, col_tot3 = st.columns(3)
        with col_tot1:
            st.metric(f"Menciones de '{termino_a_input}'", resultado_par["total_a"])
        with col_tot2:
            st.metric(f"Menciones de '{termino_b_input}'", resultado_par["total_b"])
        with col_tot3:
            balance_str = f"Mayor uso de '{termino_a_input}'" if resultado_par["total_a"] > resultado_par["total_b"] else (f"Mayor uso de '{termino_b_input}'" if resultado_par["total_b"] > resultado_par["total_a"] else "Uso Equitativo")
            st.metric("Balance General", balance_str)

        # Grafico comparativo de barras
        df_chart_par = pd.DataFrame(resultado_par["tabla_comparativa"])
        
        # Reformatear para Plotly barchart agrupado
        df_melted = pd.melt(
            df_chart_par,
            id_vars=["Medio", "Preferencia"],
            value_vars=[f"Uso de '{termino_a_input}'", f"Uso de '{termino_b_input}'"],
            var_name="Término",
            value_name="Frecuencia"
        )

        fig_lex = px.bar(
            df_melted,
            x="Medio",
            y="Frecuencia",
            color="Término",
            barmode="group",
            title=f"Batalla del Lenguaje: '{termino_a_input}' vs '{termino_b_input}' por Periódico",
            color_discrete_sequence=["#3B82F6", "#EF4444"]
        )
        fig_lex.update_layout(
            plot_bgcolor="#0F172A",
            paper_bgcolor="#0F172A",
            font=dict(color="#F8FAFC"),
            height=380
        )
        st.plotly_chart(fig_lex, use_container_width=True)

        # Ejemplos reales de titulares
        col_ej1, col_ej2 = st.columns(2)
        with col_ej1:
            st.markdown(f"**Titulares con *'{termino_a_input}'*:**")
            if resultado_par["ejemplos_a"]:
                for ej in resultado_par["ejemplos_a"]:
                    c_badge = COLORES_MEDIOS.get(ej["medio"], "#64748B")
                    st.markdown(f'<span class="outlet-badge" style="background-color: {c_badge};">{ej["medio"]}</span> {ej["titular"]}', unsafe_allow_html=True)
            else:
                st.caption(f"*(No se encontraron titulares con '{termino_a_input}')*")

        with col_ej2:
            st.markdown(f"**Titulares con *'{termino_b_input}'*:**")
            if resultado_par["ejemplos_b"]:
                for ej in resultado_par["ejemplos_b"]:
                    c_badge = COLORES_MEDIOS.get(ej["medio"], "#64748B")
                    st.markdown(f'<span class="outlet-badge" style="background-color: {c_badge};">{ej["medio"]}</span> {ej["titular"]}', unsafe_allow_html=True)
            else:
                st.caption(f"*(No se encontraron titulares con '{termino_b_input}')*")

# --------------------------------------------------------------------------
# TAB 3: PUNTOS CIEGOS & AGENDA UNILATERAL
# --------------------------------------------------------------------------
with tab_ciegos:
    st.subheader("3. Puntos Ciegos y Exclusivas (Agenda Setting)")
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
    medio_filtro = st.selectbox("Filtrar por periódico:", options=list(COLORES_MEDIOS.keys()), key="sel_medio_ciegos")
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
# TAB 4: INGESTA RSS EN DIRECTO
# --------------------------------------------------------------------------
with tab_ingesta:
    st.subheader("4. Actualización de Feeds RSS en Directo")
    st.markdown("Descarga las últimas portadas en tiempo real y agrégalas incrementalmente al corpus con deduplicación criptográfica SHA-256.")

    if st.button("🚀 Lanzar Recolección RSS Ahora", type="primary"):
        with st.spinner("Conectando con las fuentes RSS de los medios monitorizados..."):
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
# TAB 5: METODOLOGÍA & TRANSPARENCIA
# --------------------------------------------------------------------------
with tab_metodologia:
    st.subheader("5. Metodología de Ciencia de Datos (Cero Cajas Negras)")
    st.markdown(r"""
    Esta plataforma aplica procesamiento de lenguaje natural y álgebra lineal transparente sin sesgos de modelo opaco:

    1. **Representación Densa (Sentence-BERT):**  
       Cada noticia se codifica como un vector unitario $\vec{v} \in \mathbb{R}^{384}$ mediante `paraphrase-multilingual-MiniLM-L12-v2`.
    
    2. **Story Clustering con Veto de Entidades (Constrained Clustering):**  
       Agrupamiento jerárquico aglomerativo con enlace promedio y umbral de corte por distancia coseno ($D \le 0.30$).  
       Si dos noticias tienen similitud superficial pero **no comparten protagonistas del titular**, se impone un veto matemático ($D = 1.0$).

    3. **Proyección en Ejes Semánticos Universales:**  
       - **Eje X (Ideológico):** $-1.0$ (Izquierda / Progresismo / Derechos humanos) $\leftrightarrow$ $+1.0$ (Derecha / Conservadurismo / Seguridad y orden).  
       - **Eje Y (Postura):** $-1.0$ (Condena / Rechazo / Indignación) $\leftrightarrow$ $+1.0$ (Apoyo / Respaldo / Legitimación).  
       La posición de cada noticia es el producto escalar: $\text{score} = \langle \vec{e}_{\text{noticia}}, \vec{v}_{\text{eje}} \rangle$.

    4. **Batalla del Lenguaje & Encuadre Léxico (Dueling Lexicons):**  
       - **Vocabulario Exclusivo:** Palabras significativas que una cabecera elige y que ningún otro medio utiliza al relatar el mismo acontecimiento.  
       - **Dilemas de Encuadre:** Detección de pares antagónicos (e.g., *Huelga* vs *Disturbios*, *Inmigrantes* vs *Invasión*, *Desahucio* vs *Lanzamiento*).

    5. **Índice de Polarización del Suceso:**  
       Calculado como la distancia euclídea media entre los centroides editoriales de las cabeceras que cubren el mismo acontecimiento.
    """)

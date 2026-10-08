"""
src/config.py
Configuracion centralizada del sistema News Framing Radar.

Define rutas del proyecto, hiperparametros de NLP y Clustering,
canales RSS de medios espanoles, entidades ubicuas para desambiguacion
y anclas semanticas para los ejes de encuadre.
"""

from pathlib import Path
from typing import Dict, Set

# ==========================================
# RUTAS DEL PROYECTO (Agnosticas al SO)
# ==========================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"

NOTICIAS_PARQUET = DATA_PROCESSED_DIR / "noticias.parquet"
NOTICIAS_CSV = DATA_PROCESSED_DIR / "noticias.csv"

# ==========================================
# FUENTES RSS Y CONFIGURACION DE INGESTA
# ==========================================
FEEDS_CONFIG: Dict[str, Dict[str, str]] = {
    "El Pais": {
        "url": "https://feeds.elpais.com/mrss-s/pages/ep/site/elpais.com/section/espana/portada",
        "seccion": "Espana / Politica",
    },
    "El Mundo": {
        "url": "https://e00-elmundo.uecdn.es/elmundo/rss/espana.xml",
        "seccion": "Espana",
    },
    "ABC": {
        "url": "https://www.abc.es/rss/2.0/espana/",
        "seccion": "Espana",
    },
    "elDiario.es": {
        "url": "https://www.eldiario.es/rss/politica/",
        "seccion": "Politica",
    },
}

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
)

# ==========================================
# HIPERPARAMETROS DE NLP Y CLUSTERING
# ==========================================
SBERT_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_CLUSTER_THRESHOLD = 0.30  # Distancia coseno maxima (1 - similitud coseno)
DEFAULT_MIN_OUTLETS = 2          # Minimo de medios distintos para validar un suceso
DEFAULT_LINKAGE = "average"       # Criterio de enlace jerarquico validado en benchmark
DEFAULT_METRIC = "precomputed"

# Entidades y terminos ubicuos en cronica politica y judicial espanola
# (Evitan falsos puentes en el clustering)
UBIQUITOUS_ENTITIES: Set[str] = {
    # Partidos y bloques
    "PP", "PSOE", "Vox", "Sumar", "Podemos",
    # Instituciones del Estado y tribunales
    "Gobierno", "Moncloa", "Espana", "Estado", "Nacional", "Congreso", "Senado",
    "Fiscalia", "Fiscal", "Juez", "Jueza", "Justicia", "Tribunal", "Audiencia",
    "Supremo", "Constitucional", "Ministerio", "Publico", "Anticorrupcion", "Penal",
    "Generalitat", "Autonomica", "Comunidad", "Policia", "Guardia", "Civil",
    # Palabras comunes con mayuscula en titulares
    "El", "La", "Los", "Las", "Un", "Una", "En", "De", "Del", "Por", "Para", "Con", 
    "Sin", "Sobre", "Tras", "Hacia", "Desde", "Hoy", "Ayer", "Manana", "Ultima", "Hora",
    "Directo", "Texto", "Integro", "Consulte", "Vea", "Video", "Presidente", "Lider",
    "Ministro", "Ministra"
}

# ==========================================
# EJES SEMANTICOS DE ENCUADRE (FRAMING AXES)
# ==========================================
POLO_GOBIERNISTA = (
    "justicia fiscal, derechos sociales, avances progresistas, estado del bienestar, "
    "acuerdo de legislatura, dialogo parlamentario, politicas publicas"
)
POLO_OPOSICION = (
    "cesiones a independentistas, asfixia fiscal, corrupcion, crisis institucional, "
    "gobierno debil, desgaste de Sanchez, ruptura constitucional"
)

POLO_ALARMA = (
    "caos, amenaza, colapso, escandalo, crisis grave, ruina, asfixia, "
    "conflicto, crispacion institucional, alarma social"
)
POLO_ESTABILIDAD = (
    "normalidad, estabilidad, tramite institucional, acuerdo pacifico, "
    "proteccion ciudadana, garantias juridicas, calma, gestion tecnica"
)

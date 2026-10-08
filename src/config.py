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
    "El País": {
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

# Entidades y terminos ubicuos en cronica politica, judicial e internacional
# (Evitan falsos puentes en el clustering)
UBIQUITOUS_ENTITIES: Set[str] = {
    # Partidos y bloques
    "PP", "PSOE", "Vox", "Sumar", "Podemos", "Junts", "ERC", "Bildu", "PNV",
    # Instituciones del Estado y tribunales (con y sin tildes)
    "Gobierno", "Moncloa", "Espana", "España", "Estado", "Nacional", "Congreso", "Senado",
    "Fiscalia", "Fiscalía", "Fiscal", "Juez", "Jueza", "Justicia", "Tribunal", "Audiencia",
    "Supremo", "Constitucional", "Ministerio", "Publico", "Público", "Anticorrupcion", "Anticorrupción", "Penal",
    "Generalitat", "Autonomica", "Autonómica", "Comunidad", "Policia", "Policía", "Guardia", "Civil",
    # Ciudades y regiones hiperfrecuentes
    "Madrid", "Barcelona", "Bruselas",
    # Palabras comunes con mayuscula en titulares de prensa
    "El", "La", "Los", "Las", "Un", "Una", "En", "De", "Del", "Por", "Para", "Con", 
    "Sin", "Sobre", "Tras", "Hacia", "Desde", "Hoy", "Ayer", "Manana", "Mañana", "Ultima", "Última", "Hora",
    "Directo", "Texto", "Integro", "Íntegro", "Consulte", "Vea", "Video", "Vídeo", "Presidente", "Lider", "Líder",
    "Ministro", "Ministra"
}

# ==========================================
# EJES SEMANTICOS DE ENCUADRE (FRAMING AXES)
# ==========================================
# EJE X: Ideologia (-1.0 = Izquierda / Progresismo <---> +1.0 = Derecha / Conservadurismo)
POLO_IZQUIERDA = (
    "izquierda, progresismo, derechos humanos, pacifismo, alto el fuego, victimas civiles, "
    "justicia social, servicios publicos, igualdad, ayuda humanitaria, derecho a la vivienda, "
    "no a la guerra, proteccion social, solidaridad, legalidad internacional"
)
POLO_DERECHA = (
    "derecha, conservadurismo, seguridad nacional, orden publico, legalidad, libre mercado, "
    "defensa y soberania, antiterrorismo, firmeza institucional, iniciativa privada, "
    "tradicion, propiedad privada, aliados occidentales, defensa militar"
)

# EJE Y: Postura / Tono Valorativo (-1.0 = Condena / Rechazo <---> +1.0 = Apoyo / Respaldo)
POLO_CONDENA = (
    "condena, rechazo, denuncia, critica severa, indignacion, censura, reproche, "
    "acusacion, delito, protesta, oposicion frontal, repulsa, abuso, escandalo"
)
POLO_APOYO = (
    "apoyo, respaldo, celebracion, aplauso, defensa publica, visto bueno, aprobacion, "
    "consenso, exito, acuerdo, legitimacion, reconocimiento, aval, colaboracion"
)

# Compatibilidad hacia atras
POLO_GOBIERNISTA = POLO_IZQUIERDA
POLO_OPOSICION = POLO_DERECHA
POLO_ALARMA = POLO_CONDENA
POLO_ESTABILIDAD = POLO_APOYO
# ==========================================
# PARES LEXICOS DE ENCUADRE (FRAMING PAIRS)
# ==========================================
# Pares contrapuestos para detectar la batalla del lenguaje entre medios
PARES_LEXICOS_ENCUADRE = [
    # Solicitados por el usuario
    ("Huelga", "Disturbios"),
    ("Inmigrantes", "Invasión"),
    ("Gasto público", "Inversión"),
    ("Daños colaterales", "Víctimas civiles"),
    ("Flexibilización laboral", "Recorte"),
    # Claves del debate político y social
    ("Desahucio", "Lanzamiento"),
    ("Amnistía", "Cesión"),
    ("Convivencia", "Impunidad"),
    ("Migrantes", "Inmigrantes"),
    ("Justicia fiscal", "Asfixia fiscal"),
    ("Vivienda digna", "Ocupación ilegal"),
    ("Bulos", "Mentiras"),
    ("Batalla", "Acuerdo"),
    ("Genocidio", "Defensa militar"),
]

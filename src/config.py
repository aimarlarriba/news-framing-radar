"""
src/config.py
Configuracion centralizada del sistema News Framing Radar.

Define rutas del proyecto, hiperparametros de NLP y Clustering,
canales RSS de medios espanoles, entidades ubicuas para desambiguacion
y anclas semanticas para los ejes de encuadre.
"""

from pathlib import Path
from typing import Dict, List, Set, Tuple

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
    "El Correo": {
        "url": "https://www.elcorreo.com/rss/2.0/?section=politica",
        "seccion": "Politica",
    },
    "La Vanguardia": {
        "url": "https://www.lavanguardia.com/rss/politica.xml",
        "seccion": "Politica",
    },
    "El Confidencial": {
        "url": "https://rss.elconfidencial.com/espana/",
        "seccion": "Espana",
    },
    "El Español": {
        "url": "https://www.elespanol.com/rss/espana/",
        "seccion": "Espana",
    },
    "20 Minutos": {
        "url": "https://www.20minutos.es/rss/nacional/",
        "seccion": "Nacional",
    },
    "InfoLibre": {
        "url": "https://www.infolibre.es/rss/politica/",
        "seccion": "Politica",
    },
    "El Independiente": {
        "url": "https://www.elindependiente.com/feed/",
        "seccion": "Espana",
    },
    "La Razón": {
        "url": "https://www.larazon.es/espana/?outputType=xml",
        "seccion": "Espana",
    },
    "Público": {
        "url": "https://www.publico.es/politica/",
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

# EJE Z / SALIENCE: Carga Politica y Framing vs Lenguaje Factico / Administrativo Neutro
POLO_CARGA_POLITICA = (
    "ideologia politica, encuadre partidista, conflicto social, derechos ciudadanos, "
    "poder, valores morales, soberania, justicia social, debate parlamentario, "
    "leyes, medidas de gobierno, corrupcion, opresion, libertades, alarma social"
)
POLO_FACTICO_NEUTRO = (
    "suceso, acontecimiento, fecha, calendario, hora, minuto, tramite ordinario, "
    "documento oficial, declaracion formal, hecho rutinario, cronica neutra, reunion, rueda de prensa"
)

# Ponderacion de priors editoriales (0.0 = 100% analisis puramente textual de embeddings; 1.0 = prior absoluto)
DEFAULT_PESO_PRIOR = 0.15

# ==========================================
# CALIBRACION EDITORIAL Y EJES DE ENCUADRE (SEMAXIS & BAYESIAN PRIORS)
# ==========================================
# Priors editoriales basados en estudios de comunicacion y consenso sociologico
PRIORS_EDITORIALES: Dict[str, float] = {
    "Público":          -0.70,  # Izquierda transformadora y social
    "InfoLibre":        -0.60,  # Izquierda progresista e investigacion
    "elDiario.es":      -0.55,  # Izquierda progresista independiente
    "El País":          -0.30,  # Centro-izquierda institucional
    "La Vanguardia":    -0.05,  # Centro-catalanista moderado
    "20 Minutos":        0.00,  # Generalista / neutro
    "El Correo":        +0.05,  # Centro / regional vasco moderado
    "El Independiente": +0.20,  # Centro-derecha liberal
    "El Confidencial":  +0.25,  # Centro-derecha liberal / economico
    "El Español":       +0.35,  # Centro-derecha liberal-constitucionalista
    "El Mundo":         +0.35,  # Centro-derecha conservador
    "La Razón":         +0.55,  # Derecha conservadora nacional
    "ABC":              +0.60,  # Derecha conservadora tradicional
}

# Pares de contraste SemAxis para proyeccion de encuadre ideologico
PARES_SEMAXIS_IDEOLOGIA: List[Tuple[str, str]] = [
    ("conservadurismo, derechas y tradicion", "progresismo, izquierdas e igualdad"),
    ("bajada de impuestos y alivio fiscal", "justicia fiscal y blindaje de servicios publicos"),
    ("unidad de Espana y soberania nacional", "dialogo plurinacional y amnistia"),
    ("critica al sanchismo y al gobierno de Pedro Sanchez", "defensa de la accion del gobierno progresista"),
    ("firmeza policial, seguridad y orden publico", "derecho a la vivienda, escudo social y derechos humanos"),
    ("denuncia de corrupcion y escandalo politico", "presuncion de inocencia y desmentido de bulos"),
]

# Pares de contraste SemAxis para proyeccion de postura / tono
PARES_SEMAXIS_POSTURA: List[Tuple[str, str]] = [
    ("apoyo, respaldo, celebracion, exito y acuerdo", "condena, rechazo, denuncia, escandalo y alarma"),
    ("satisfaccion, alivio, colaboracion y victoria", "indignacion, preocupacion, fracaso y crisis"),
    ("avance, estabilidad y aprobacion", "reproche, censura y quiebra"),
]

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

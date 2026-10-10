"""
src/config.py
Configuracion centralizada del sistema News Framing Radar.

Define rutas del proyecto, hiperparametros de NLP y Clustering,
canales RSS de medios espanoles, entidades ubicuas para desambiguacion
y anclas semanticas para los ejes de encuadre.
"""

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

# ==========================================
# CONFIGURACION LLM (GOOGLE GEMINI - OPCIONAL)
# ==========================================
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
GEMINI_MODEL_NAME: str = os.getenv("GEMINI_MODEL_NAME", "gemini-2.5-flash")

# ==========================================
# RUTAS DEL PROYECTO (Agnosticas al SO)
# ==========================================
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_RAW_DIR = DATA_DIR / "raw"
DATA_PROCESSED_DIR = DATA_DIR / "processed"

NOTICIAS_PARQUET = DATA_PROCESSED_DIR / "noticias.parquet"
NOTICIAS_CSV = DATA_PROCESSED_DIR / "noticias.csv"
NOTICIAS_DUCKDB = DATA_PROCESSED_DIR / "noticias.duckdb"
LOGOS_DIR = DATA_DIR / "logos"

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

# Bloques del espectro politico (Clasificacion Ground News)
BLOQUE_IZQUIERDA: Set[str] = {"Público", "InfoLibre", "elDiario.es", "El País", "El Salto Diario", "La Marea"}
BLOQUE_CENTRO: Set[str] = {"La Vanguardia", "20 Minutos", "El Correo", "El Periódico"}
BLOQUE_DERECHA: Set[str] = {"El Independiente", "El Confidencial", "El Español", "El Mundo", "La Razón", "ABC", "The Objective", "Vozpópuli"}


def _normalizar_nombre_medio(medio: str) -> str:
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFD", medio.lower()) if unicodedata.category(c) != "Mn")


_BLOQUE_IZQUIERDA_NORM: Set[str] = {_normalizar_nombre_medio(m) for m in BLOQUE_IZQUIERDA}
_BLOQUE_CENTRO_NORM: Set[str] = {_normalizar_nombre_medio(m) for m in BLOQUE_CENTRO}
_BLOQUE_DERECHA_NORM: Set[str] = {_normalizar_nombre_medio(m) for m in BLOQUE_DERECHA}


def clasificar_bloque_editorial(medio: str) -> str:
    """Clasifica un medio de comunicacion en: 'Izquierda', 'Centro' o 'Derecha' de forma robusta a tildes/encoding."""
    if medio in BLOQUE_IZQUIERDA:
        return "Izquierda"
    if medio in BLOQUE_DERECHA:
        return "Derecha"
    if medio in BLOQUE_CENTRO:
        return "Centro"
    
    m_norm = _normalizar_nombre_medio(medio)
    if m_norm in _BLOQUE_IZQUIERDA_NORM:
        return "Izquierda"
    if m_norm in _BLOQUE_DERECHA_NORM:
        return "Derecha"
    if m_norm in _BLOQUE_CENTRO_NORM:
        return "Centro"
    return "Centro"


def obtener_prior_editorial(medio: str) -> float:
    """Obtiene el sesgo previo de un medio de comunicacion de forma resiliente."""
    if medio in PRIORS_EDITORIALES:
        return PRIORS_EDITORIALES[medio]
    m_norm = _normalizar_nombre_medio(medio)
    for k, v in PRIORS_EDITORIALES.items():
        if _normalizar_nombre_medio(k) == m_norm:
            return v
    return 0.0


# ==========================================
# CLASIFICACION DE PUNTOS CIEGOS (GROUND NEWS BLINDSPOT LOGIC)
# ==========================================
def clasificar_punto_ciego(medios: List[str]) -> Dict[str, Any]:
    """
    Analiza la cobertura de una lista de medios y clasifica el sesgo o punto ciego ideológico:
    - Punto Ciego de la Izquierda (Left Blindspot): Cobertura conservadora con ausencia de medios progresistas.
    - Punto Ciego de la Derecha (Right Blindspot): Cobertura progresista con ausencia de medios conservadores.
    - Cobertura Bipartidista / Plural: Presencia simultánea de ambos bloques ideológicos.
    - Cobertura Moderada / Regional: Solo medios de centro o regionales.
    """
    conteo = {"Izquierda": 0, "Centro": 0, "Derecha": 0}
    medios_por_bloque = {"Izquierda": [], "Centro": [], "Derecha": []}
    for m in medios:
        b = clasificar_bloque_editorial(m)
        conteo[b] += 1
        medios_por_bloque[b].append(m)

    total = len(medios)
    pct_izq = int(round((conteo["Izquierda"] / total) * 100)) if total else 0
    pct_cen = int(round((conteo["Centro"] / total) * 100)) if total else 0
    pct_der = max(0, 100 - pct_izq - pct_cen) if total else 0

    if conteo["Derecha"] > 0 and conteo["Izquierda"] == 0:
        tipo = "Punto Ciego de la Izquierda"
        icono = "🔴"
        color = "#EF4444"
        descripcion = "La prensa conservadora cubre este hecho, pero los medios progresistas lo ignoran."
    elif conteo["Izquierda"] > 0 and conteo["Derecha"] == 0:
        tipo = "Punto Ciego de la Derecha"
        icono = "🔵"
        color = "#3B82F6"
        descripcion = "La prensa progresista cubre este hecho, pero los medios conservadores lo ignoran."
    elif conteo["Izquierda"] > 0 and conteo["Derecha"] > 0:
        tipo = "Cobertura Bipartidista"
        icono = "⚖️"
        color = "#10B981"
        descripcion = "Ambos sectores ideológicos reportan sobre este acontecimiento."
    else:
        tipo = "Cobertura Moderada / Regional"
        icono = "⚪"
        color = "#94A3B8"
        descripcion = "Cubierto únicamente por medios de centro o regionales."

    return {
        "tipo": tipo,
        "icono": icono,
        "color": color,
        "descripcion": descripcion,
        "conteo": conteo,
        "medios_por_bloque": medios_por_bloque,
        "pct_izq": pct_izq,
        "pct_cen": pct_cen,
        "pct_der": pct_der,
        "es_ciego": bool(conteo["Derecha"] == 0 or conteo["Izquierda"] == 0)
    }


# ==========================================
# TRANSPARENCIA Y GRUPOS EDITORIALES (MEDIA OWNERSHIP TRANSPARENCY)
# ==========================================
TRANSPARENCIA_MEDIOS: Dict[str, Dict[str, str]] = {
    "El País": {
        "grupo": "Grupo PRISA",
        "tipo": "Corporación cotizada",
        "propiedad": "Amber Capital, Vivendi, Banco Santander",
        "sede": "Madrid",
        "perfil": "Centro-izquierda institucional / Decano prensa generalista"
    },
    "El Mundo": {
        "grupo": "Unidad Editorial",
        "tipo": "Filial multinacional (RCS MediaGroup)",
        "propiedad": "Urbano Cairo (Italia)",
        "sede": "Madrid",
        "perfil": "Centro-derecha liberal-conservador / Prensa de investigación"
    },
    "ABC": {
        "grupo": "Grupo Vocento",
        "tipo": "Corporación cotizada familiar",
        "propiedad": "Familias Luca de Tena, Ybarra, Bergareche",
        "sede": "Madrid",
        "perfil": "Derecha conservadora y monárquica tradicional"
    },
    "elDiario.es": {
        "grupo": "Diario de Prensa Digital S.L.",
        "tipo": "Independiente / Comunidad de socios",
        "propiedad": "Periodistas fundadores (Ignacio Escolar) y socios",
        "sede": "Madrid",
        "perfil": "Izquierda progresista independiente y fiscalizadora"
    },
    "El Correo": {
        "grupo": "Grupo Vocento",
        "tipo": "Corporación regional Vocento",
        "propiedad": "Grupo Vocento",
        "sede": "Bilbao",
        "perfil": "Centro-constitucionalista / Líder histórico en País Vasco"
    },
    "La Vanguardia": {
        "grupo": "Grupo Godó",
        "tipo": "Grupo familiar catalán",
        "propiedad": "Familia Godó (Conde de Godó)",
        "sede": "Barcelona",
        "perfil": "Centro catalanista moderado e institucional"
    },
    "El Confidencial": {
        "grupo": "Titania Compañía Editorial",
        "tipo": "Sociedad mercantil independiente",
        "propiedad": "José Antonio Sánchez y equipo directivo",
        "sede": "Pozuelo de Alarcón (Madrid)",
        "perfil": "Centro-derecha liberal e influyente en el IBEX 35"
    },
    "El Español": {
        "grupo": "El León de El Español Publicaciones",
        "tipo": "Sociedad accionarial independiente",
        "propiedad": "Pedro J. Ramírez y accionistas privados",
        "sede": "Madrid",
        "perfil": "Centro-derecha liberal y constitucionalista"
    },
    "20 Minutos": {
        "grupo": "Grupo Henneo",
        "tipo": "Conglomerado editorial de origen aragonés",
        "propiedad": "Familia de Yarza",
        "sede": "Zaragoza / Madrid",
        "perfil": "Prensa generalista neutra y de alta difusión"
    },
    "InfoLibre": {
        "grupo": "Ediciones Prensa Libre",
        "tipo": "Independiente / Socios y periodistas",
        "propiedad": "Periodistas y alianza con Mediapart (Francia)",
        "sede": "Madrid",
        "perfil": "Izquierda progresista de investigación social"
    },
    "El Independiente": {
        "grupo": "Park Row Digital",
        "tipo": "Independiente",
        "propiedad": "Casimiro García-Abadillo y periodistas",
        "sede": "Madrid",
        "perfil": "Centro-derecha liberal especializado en política y economía"
    },
    "La Razón": {
        "grupo": "Grupo Planeta / Atresmedia",
        "tipo": "Gran conglomerado audiovisual y editorial",
        "propiedad": "Familia Lara (Grupo Planeta)",
        "sede": "Madrid",
        "perfil": "Derecha conservadora nacional"
    },
    "Público": {
        "grupo": "Display Connectors",
        "tipo": "Grupo de comunicación independiente",
        "propiedad": "Jaume Roures / Toni Vallés",
        "sede": "Madrid",
        "perfil": "Izquierda transformadora y republicana"
    }
}


def obtener_transparencia_medio(medio: str) -> Dict[str, str]:
    """Devuelve los datos de propiedad y grupo editorial de una cabecera."""
    if medio in TRANSPARENCIA_MEDIOS:
        return TRANSPARENCIA_MEDIOS[medio]
    m_norm = _normalizar_nombre_medio(medio)
    for k, v in TRANSPARENCIA_MEDIOS.items():
        if _normalizar_nombre_medio(k) == m_norm:
            return v
    return {
        "grupo": "Independiente / Regional",
        "tipo": "Medio de comunicación",
        "propiedad": "No registrada",
        "sede": "España",
        "perfil": "Generalista"
    }


# ==========================================
# IDENTIDAD VISUAL Y LOGOS DE CABECERAS
# ==========================================
LOGOS_MEDIOS: Dict[str, Dict[str, str]] = {
    "El País": {
        "dominio": "elpais.com",
        "siglas": "EP",
        "color": "#1D4ED8",
        "bg": "#1D4ED8",
    },
    "El Mundo": {
        "dominio": "elmundo.es",
        "siglas": "EM",
        "color": "#0284C7",
        "bg": "#0284C7",
    },
    "ABC": {
        "dominio": "abc.es",
        "siglas": "ABC",
        "color": "#B91C1C",
        "bg": "#111827",
    },
    "elDiario.es": {
        "dominio": "eldiario.es",
        "siglas": "eD",
        "color": "#047857",
        "bg": "#047857",
    },
    "El Correo": {
        "dominio": "elcorreo.com",
        "siglas": "EC",
        "color": "#C2410C",
        "bg": "#C2410C",
    },
    "La Vanguardia": {
        "dominio": "lavanguardia.com",
        "siglas": "LV",
        "color": "#4338CA",
        "bg": "#1E3A8A",
    },
    "El Confidencial": {
        "dominio": "elconfidencial.com",
        "siglas": "EC",
        "color": "#0F766E",
        "bg": "#0F766E",
    },
    "El Español": {
        "dominio": "elespanol.com",
        "siglas": "EE",
        "color": "#BE123C",
        "bg": "#BE123C",
    },
    "20 Minutos": {
        "dominio": "20minutos.es",
        "siglas": "20m",
        "color": "#B45309",
        "bg": "#0284C7",
    },
    "InfoLibre": {
        "dominio": "infolibre.es",
        "siglas": "iL",
        "color": "#7E22CE",
        "bg": "#DC2626",
    },
    "El Independiente": {
        "dominio": "elindependiente.com",
        "siglas": "EI",
        "color": "#334155",
        "bg": "#1E293B",
    },
    "La Razón": {
        "dominio": "larazon.es",
        "siglas": "LR",
        "color": "#1E3A8A",
        "bg": "#1E3A8A",
    },
    "Público": {
        "dominio": "publico.es",
        "siglas": "PB",
        "color": "#A21CAF",
        "bg": "#A21CAF",
    },
}


def obtener_logo_medio(medio: str) -> Dict[str, str]:
    """Obtiene la configuración visual y URL de favicon/logo para una cabecera."""
    if medio in LOGOS_MEDIOS:
        info = LOGOS_MEDIOS[medio].copy()
    else:
        m_norm = _normalizar_nombre_medio(medio)
        info = None
        for k, v in LOGOS_MEDIOS.items():
            if _normalizar_nombre_medio(k) == m_norm:
                info = v.copy()
                break
        if not info:
            siglas = "".join([w[0] for w in medio.split()[:2]]).upper() or "MD"
            info = {
                "dominio": "news.google.com",
                "siglas": siglas,
                "color": "#64748B",
                "bg": "#475569",
            }
    info["url_logo"] = f"https://www.google.com/s2/favicons?domain={info['dominio']}&sz=128"
    return info


def obtener_logo_base64(medio: str) -> Optional[str]:
    """Carga el archivo de imagen local descargado y lo devuelve como data URI base64."""
    import base64
    info = obtener_logo_medio(medio)
    dom = info.get("dominio", "")
    slug = dom.split(".")[0] if dom else ""
    if not slug:
        return None

    archivo_logo = LOGOS_DIR / f"{slug}.png"
    if archivo_logo.exists():
        try:
            datos_bytes = archivo_logo.read_bytes()
            if len(datos_bytes) > 50:
                b64 = base64.b64encode(datos_bytes).decode("ascii")
                return f"data:image/png;base64,{b64}"
        except Exception:
            pass
    return None


def descargar_logos_si_faltan(dest_dir: Optional[Path] = None) -> Dict[str, Path]:
    """Verifica y descarga en disco los logos oficiales de las 13 cabeceras."""
    import urllib.request
    destino = dest_dir or LOGOS_DIR
    destino.mkdir(parents=True, exist_ok=True)
    rutas_descargadas: Dict[str, Path] = {}

    for medio, info in LOGOS_MEDIOS.items():
        dom = info.get("dominio", "")
        if not dom:
            continue
        slug = dom.split(".")[0]
        archivo = destino / f"{slug}.png"
        if not archivo.exists() or archivo.stat().st_size < 50:
            url = f"https://www.google.com/s2/favicons?domain={dom}&sz=128"
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            try:
                with urllib.request.urlopen(req, timeout=4.0) as resp:
                    datos = resp.read()
                    if len(datos) > 50:
                        archivo.write_bytes(datos)
                        rutas_descargadas[medio] = archivo
            except Exception as e:
                print(f"[!] Aviso: No se pudo descargar logo de {medio} ({e})")
        else:
            rutas_descargadas[medio] = archivo

    return rutas_descargadas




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

# ==========================================
# TAXONOMIA DE ENCUADRE ACADEMICA (MORAL FOUNDATIONS & MEDIA FRAMES CORPUS)
# ==========================================
# Anclas semanticas multidimensionales para clasificar el tipo de encuadre
# combinando Moral Foundations Theory (Haidt & Graham) y Media Frames Corpus (Card et al.)
DIMENSIONES_FRAMING_ACADEMICAS: Dict[str, Dict[str, Any]] = {
    "Justicia y Derechos": {
        "descripcion": "Encuadre de equidad, derechos laborales, igualdad y justicia social (Fairness/Cheating - MFC Fairness & Equality)",
        "ancla": "justicia social, igualdad de derechos, no discriminacion, escudo social, equidad laboral, defensa de los vulnerables, derechos humanos",
        "icono": "⚖️"
    },
    "Seguridad y Orden": {
        "descripcion": "Encuadre de ley, orden publico, control policial y represion del delito (Authority/Subversion - MFC Crime & Security)",
        "ancla": "seguridad ciudadana, orden publico, legalidad constitucional, firmeza policial, castigo penal, fronteras y control, desordenes y disturbios",
        "icono": "🛡️"
    },
    "Economía y Recursos": {
        "descripcion": "Encuadre de coste economico, fiscalidad y gasto publico (MFC Economic Frame)",
        "ancla": "gasto publico, inversion productiva, impuestos, presion fiscal, deuda, sostenibilidad economica, empleo, alivio tributario, asfixia financiera",
        "icono": "💶"
    },
    "Conflicto y Poder Político": {
        "descripcion": "Encuadre partidista, juegos de poder y estrategia parlamentaria (MFC Political Frame)",
        "ancla": "estrategia partidista, pacto de gobierno, choque parlamentario, batalla politica, corrupcion, censura, elecciones, maniobra de poder",
        "icono": "🏛️"
    },
    "Cuidado y Humanidad": {
        "descripcion": "Encuadre de empatia, proteccion ante el sufrimiento y ayuda mutua (Care/Harm - MFC Quality of Life)",
        "ancla": "proteccion a las familias, dolor de las victimas, solidaridad ciudadana, apoyo humanitario, bienestar social, compasion, cuidados",
        "icono": "🤝"
    }
}

# Parametros para extraccion contrastiva bayesiana no supervisada (Monroe, Colaresi & Quinn, 2008)
DIRICHLET_PRIOR_ALPHA: float = 0.5  # Regularizador bayesiano para atenuar frecuencias espurias
UMBRAL_Z_SCORE_CONTRASTE: float = 0.8  # Desviaciones estandar minimas para considerar un termino distintivo


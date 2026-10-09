"""
src/features/lexical_framing.py
Modulo de Analisis de Encuadre Lexico y Batalla del Lenguaje (Dueling Lexicons).

Permite identificar y contrastar la eleccion de palabras (word choice) que
hacen las distintas cabeceras editoriales para referirse al mismo acontecimiento:
1. Deteccion de pares lexicos contrapuestos preconfigurados (e.g. Huelga vs Disturbios).
2. Descubrimiento automatico no supervisado de pares enfrentados mediante embeddings SBERT.
3. Extraccion de vocabulario exclusivo y distintivo por periodico en un suceso.
4. Buscador interactivo de dilemas lexicos sobre todo el corpus.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from itertools import combinations
import math
from pathlib import Path
import re
import sys
from typing import Any, Dict, List, Optional, Set, Tuple
import unicodedata
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Permitir ejecucion modular
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import (
    PARES_LEXICOS_ENCUADRE,
    clasificar_bloque_editorial,
    obtener_prior_editorial,
    PRIORS_EDITORIALES,
    DIRICHLET_PRIOR_ALPHA,
    UMBRAL_Z_SCORE_CONTRASTE,
    DIMENSIONES_FRAMING_ACADEMICAS,
)
from src.features.story_clusterer import SucesoCluster


# Stopwords exhaustivas en espanol para aislar terminos semanticos de encuadre
STOPWORDS_ES: Set[str] = {
    "a", "al", "algo", "algunas", "algunos", "ante", "antes", "anos", "ayer", "cada",
    "cinco", "como", "con", "consulte", "contra", "cual", "cuando", "cuatro", "de", "del",
    "dia", "dias", "dice", "directo", "donde", "dos", "durante", "e", "el", "ella",
    "ellos", "en", "entre", "era", "esa", "ese", "eso", "esta", "estan", "estar",
    "estas", "este", "estos", "fue", "ha", "habia", "hace", "hacer", "hasta", "hay",
    "hora", "hoy", "integro", "la", "las", "le", "les", "lo", "los", "luego",
    "manana", "mas", "me", "mi", "mucho", "muchos", "muy", "nada", "ni", "no",
    "nos", "nosotros", "o", "otra", "otras", "otro", "otros", "para", "pero", "pide",
    "poco", "por", "porque", "puede", "pueden", "primer", "primera", "que", "quien", "quienes",
    "se", "segun", "ser", "sera", "si", "sido", "sin", "sobre", "son", "su",
    "sus", "tambien", "tanto", "texto", "tiene", "todo", "todos", "tras", "tres", "ultima",
    "un", "una", "uno", "unos", "vea", "video", "ya", "yo"
}

# Nombres de figuras politicas, partidos, cargos y nombres propios que NO constituyen encuadre valorativo
ENTIDADES_POLITICAS_NO_FRAMING: Set[str] = {
    "sanchez", "pedro", "feijoo", "alberto", "nunez", "diaz", "yolanda",
    "abascal", "santiago", "montero", "maria", "jesus", "puigdemont", "carles",
    "marlaska", "grande", "ayuso", "isabel", "biden", "trump", "netanyahu", "david",
    "pp", "psoe", "vox", "sumar", "podemos", "junts", "erc", "pnv", "bildu",
    "espana", "espanoles", "madrid", "barcelona", "gobierno", "partido", "partidos", "ministro",
    "presidente", "diputados", "congreso", "senado", "tribunal", "supremo"
}

# Verbos procedimentales declarativos y ruido periodistico que no aportan valor de encuadre
VERBOS_Y_RUIDO_PRENSA: Set[str] = {
    "exigen", "exige", "piden", "pide", "reclaman", "reclama", "solicitan", "solicita",
    "acusan", "acusa", "afirman", "afirma", "senalan", "senala", "aseguran", "asegura",
    "advierten", "advierte", "anuncian", "anuncia", "llega", "llegan", "sigue", "siguen",
    "vuelve", "vuelven", "pasa", "pasan", "deja", "dejan", "cree", "creen", "mantiene",
    "mantienen", "busca", "buscan", "quiere", "quieren", "tienen", "tiene", "hace", "hacen",
    "dice", "dicen", "primer", "primera", "segundo", "segunda", "tercero", "ultimo", "ultima",
    "nuevo", "nueva", "nuevos", "nuevas", "acceso", "horas", "martes", "miercoles",
    "jueves", "viernes", "sabado", "domingo", "lunes", "semana", "mes", "ano", "anos",
    "total", "tras", "forma", "caso", "momento", "parte", "partes", "punto", "puntos",
    "suceso", "acontecimiento", "declaraciones", "reunion", "informe"
}

# Expresiones compuestas de encuadre contrastadas (colocaciones idiomaticas del debate publico)
EXPRESIONES_COMPUESTAS_FRAMING: List[str] = [
    "derechos humanos", "derechos fundamentales", "tribunal constitucional",
    "estado de derecho", "separacion de poderes", "presuncion de inocencia",
    "libertad de expresion", "seguridad juridica", "orden constitucional",
    "cambio climatico", "crisis climatica", "emergencia climatica",
    "transicion ecologica", "violencia machista", "violencia de genero",
    "justicia social", "escudo social", "gasto publico", "presion fiscal",
    "asfixia fiscal", "justicia fiscal", "reforma laboral", "flexibilizacion laboral",
    "crisis migratoria", "control de fronteras", "danos colaterales",
    "victimas civiles", "vivienda digna", "ocupacion ilegal", "ley de amnistia",
    "conflicto politico", "delito de malversacion", "delito de odio",
    "orden publico", "golpe de estado", "gasto militar", "sanidad publica",
    "educacion publica", "bienestar social", "poder judicial"
]



def normalizar_texto(texto: str) -> str:
    """Elimina tildes y diacriticos y convierte a minusculas."""
    texto_min = texto.lower()
    return "".join(
        c for c in unicodedata.normalize("NFD", texto_min)
        if unicodedata.category(c) != "Mn"
    )


try:
    from nltk.stem.snowball import SnowballStemmer
    _STEMMER_ES = SnowballStemmer("spanish")
except Exception:
    _STEMMER_ES = None


def son_misma_raiz(w1: str, w2: str) -> bool:
    """Detecta si dos palabras comparten raiz morfologica espanola (stemming) o variantes."""
    if w1 == w2:
        return True
    if _STEMMER_ES is not None:
        try:
            s1 = _STEMMER_ES.stem(w1.lower())
            s2 = _STEMMER_ES.stem(w2.lower())
            if s1 == s2 and len(s1) >= 3:
                return True
        except Exception:
            pass
    if len(w1) >= 4 and len(w2) >= 4:
        if w1[:4] == w2[:4] and (len(w1) <= 6 or len(w2) <= 6):
            return True
    return SequenceMatcher(None, w1, w2).ratio() > 0.75


@dataclass
class ParLexicoDetectado:
    termino_a: str
    termino_b: str
    usos_a: Dict[str, List[str]]  # {medio: [titulares_donde_aparece]}
    usos_b: Dict[str, List[str]]  # {medio: [titulares_donde_aparece]}
    es_conflicto_directo: bool   # True si un medio usa A y otro medio usa B


@dataclass
class ParAutomaticoDescubierto:
    medio_a: str
    termino_a: str
    medio_b: str
    termino_b: str
    afinidad_semantica: float
    divergencia_encuadre: float
    divergencia_ideologica: float
    divergencia_postura: float
    score: float
    dimension_a: str = ""
    dimension_b: str = ""
    icono_a: str = ""
    icono_b: str = ""


@dataclass
class TerminoFraming:
    termino: str
    medio: str
    score_ideologico: float    # -1.0 (Izquierda / Progresismo) a +1.0 (Derecha / Conservadurismo)
    score_postura: float       # -1.0 (Condena / Alarma) a +1.0 (Apoyo / Legitimacion)
    score_politicidad: float   # Salience de debate politico/axiologico vs lenguaje factico
    carga_total: float         # Magnitud del encuadre
    es_exclusivo: bool         # True si solo este medio lo usa en este suceso
    frecuencia: int = 1
    titulares: List[str] = field(default_factory=list)
    dimension_framing: str = ""
    icono_dimension: str = ""
    z_score_contraste: float = 0.0


def calcular_log_odds_dirichlet(
    conteo_grupo: Counter,
    conteo_referencia: Counter,
    alpha: float = DIRICHLET_PRIOR_ALPHA
) -> Dict[str, float]:
    """
    Calcula el Log-Odds Ratio estandarizado con Dirichlet Prior (Monroe, Colaresi & Quinn, 2008).
    
    Aisla que terminos estan sobrerrepresentados en el grupo de estudio frente al grupo
    de contraste de forma estadisticamente significativa, atenuando ruidos y frecuencias comunes:
    - z_score > 0: palabra distintivamente empleada por el grupo de estudio.
    - z_score < 0: palabra mas caracteristica del grupo de referencia.
    - z_score cercano a 0: palabra comun o sin divergencia periodistica.
    """
    vocabulario = set(conteo_grupo.keys()).union(set(conteo_referencia.keys()))
    if not vocabulario:
        return {}

    n_g = sum(conteo_grupo.values())
    n_r = sum(conteo_referencia.values())
    alpha_0 = len(vocabulario) * alpha

    z_scores: Dict[str, float] = {}
    for w in vocabulario:
        y_g = conteo_grupo.get(w, 0)
        y_r = conteo_referencia.get(w, 0)

        # Log-odds Dirichlet regularizadas
        omega_g = (y_g + alpha) / max(1e-9, (n_g + alpha_0 - (y_g + alpha)))
        omega_r = (y_r + alpha) / max(1e-9, (n_r + alpha_0 - (y_r + alpha)))

        delta = math.log(max(1e-9, omega_g)) - math.log(max(1e-9, omega_r))
        varianza = (1.0 / (y_g + alpha)) + (1.0 / (y_r + alpha))
        sigma = math.sqrt(varianza)

        z = delta / max(1e-9, sigma)
        z_scores[w] = round(float(z), 3)

    return z_scores


@dataclass
class EnfoqueEspectro:
    bloque: str                      # "Izquierda", "Centro", "Derecha"
    medios: List[str]                # Medios presentes de ese bloque
    num_noticias: int
    dimension_dominante: str         # "Justicia y Derechos", etc.
    icono_dimension: str             # "⚖️", etc.
    terminos_clave: List[str]        # Palabras de encuadre destacadas sin ruido
    titular_destacado: str           # Titular representativo del bloque
    score_ideologico_medio: float
    score_postura_medio: float


@dataclass
class AnalisisLexicoSuceso:
    cluster_id: int
    titulo_representativo: str
    medios_presentes: List[str]
    vocabulario_exclusivo: Dict[str, List[str]]  # {medio: [terminos_exclusivos_con_carga]}
    pares_detectados: List[ParLexicoDetectado]
    pares_automaticos: List[ParAutomaticoDescubierto] = field(default_factory=list)
    terminos_por_medio: Dict[str, List[TerminoFraming]] = field(default_factory=dict)
    terminos_exclusivos_por_medio: Dict[str, List[TerminoFraming]] = field(default_factory=dict)
    choques_encuadre: List[ParAutomaticoDescubierto] = field(default_factory=list)
    enfoques_por_bloque: Dict[str, EnfoqueEspectro] = field(default_factory=dict)


class AnalizadorLexico:
    def __init__(self, pares_encuadre: Optional[List[Tuple[str, str]]] = None):
        """
        Inicializa el analizador lexico con soporte dinamico de encuadre y dilemas de referencia.
        """
        self.pares_encuadre = pares_encuadre or PARES_LEXICOS_ENCUADRE

    @staticmethod
    def extraer_terminos_significativos(texto: str) -> List[str]:
        """
        Extrae palabras significativas (>= 4 letras, no stopwords) preservando mayusculas originales.
        """
        palabras = re.findall(r"\b[a-zA-Z\u00C0-\u017F]{4,}\b", texto)
        return [
            p for p in palabras
            if normalizar_texto(p) not in STOPWORDS_ES
        ]

    @staticmethod
    def extraer_candidatos_framing(texto: str) -> List[str]:
        """
        Extrae unigramas y colocaciones significativas de encuadre autenticas,
        filtrando entidades politicas (Feijoo, Sanchez...), verbos declarativos y ruido periodistico.
        No concatena palabras arbitrarias ni genera bigramas artificiales.
        """
        texto_norm = normalizar_texto(texto)
        candidatos: List[str] = []

        # 1. Detectar expresiones compuestas reconocidas de encuadre en el texto original
        for exp in EXPRESIONES_COMPUESTAS_FRAMING:
            if exp in texto_norm:
                candidatos.append(exp)

        # 2. Extraer unigramas limpios de carga de encuadre (>= 4 letras)
        palabras = re.findall(r"\b[a-zA-Z\u00C0-\u017F]{4,}\b", texto)
        for p in palabras:
            norm = normalizar_texto(p)
            if (
                norm not in STOPWORDS_ES
                and norm not in ENTIDADES_POLITICAS_NO_FRAMING
                and norm not in VERBOS_Y_RUIDO_PRENSA
                and len(norm) >= 4
            ):
                candidatos.append(norm)

        return candidatos

    def descubrir_pares_automaticos(
        self,
        suceso: SucesoCluster,
        analizador_framing=None,
        top_k: int = 5
    ) -> List[ParAutomaticoDescubierto]:
        """
        Descubre automaticamente pares de palabras contrapuestas comparando el vocabulario
        exclusivo y distintivo de los diferentes medios para un mismo suceso.
        
        Mecanismo:
        1. Extrae los terminos distintivos de cada medio en la historia.
        2. Calcula afinidad semantica (similitud coseno en R^384).
        3. Proyecta ambos terminos en los ejes ideologico y de postura.
        4. Detecta palabras que comparten campo conceptual pero expresan encuadres opuestos.
        """
        if analizador_framing is None:
            try:
                from src.models.framing_analyzer import AnalizadorEncuadre
                analizador_framing = AnalizadorEncuadre()
            except Exception:
                return []

        # Extraer vocabulario por medio
        palabras_por_medio: Dict[str, Set[str]] = defaultdict(set)
        frecuencias_por_medio: Dict[str, Counter] = defaultdict(Counter)

        for n in suceso.noticias:
            medio = n["medio"]
            texto = f"{n['titular']} {n.get('entradilla', '')}"
            terminos = self.extraer_terminos_significativos(texto)
            for t in terminos:
                t_norm = normalizar_texto(t)
                palabras_por_medio[medio].add(t_norm)
                frecuencias_por_medio[medio][t_norm] += 1

        medios = list(palabras_por_medio.keys())
        if len(medios) < 2:
            return []

        # Para cada medio, obtener vocabulario distintivo (preferentemente exclusivo)
        vocab_distintivo: Dict[str, List[str]] = {}
        for m in medios:
            otros = [om for om in medios if om != m]
            palabras_otros = set().union(*[palabras_por_medio[om] for om in otros])
            exclusivas = [p for p in palabras_por_medio[m] if p not in palabras_otros]
            exclusivas.sort(key=lambda p: frecuencias_por_medio[m][p], reverse=True)
            
            # Si tiene pocas exclusivas, rellenar con sus palabras mas frecuentes
            if len(exclusivas) < 6:
                comunes_top = [p for p, _ in frecuencias_por_medio[m].most_common(10) if p not in exclusivas]
                vocab_distintivo[m] = (exclusivas + comunes_top)[:12]
            else:
                vocab_distintivo[m] = exclusivas[:12]

        modelo = getattr(analizador_framing, "modelo", None)
        if modelo is None:
            return []

        candidatos: List[ParAutomaticoDescubierto] = []

        for m1, m2 in combinations(medios, 2):
            w_list1 = vocab_distintivo.get(m1, [])
            w_list2 = vocab_distintivo.get(m2, [])
            if not w_list1 or not w_list2:
                continue

            e1 = modelo.encode(w_list1, normalize_embeddings=True)
            e2 = modelo.encode(w_list2, normalize_embeddings=True)
            sim_mat = cosine_similarity(e1, e2)

            for i, w1 in enumerate(w_list1):
                for j, w2 in enumerate(w_list2):
                    if son_misma_raiz(w1, w2):
                        continue

                    sim = float(sim_mat[i, j])
                    # Deben pertenecer al mismo universo conceptual (sim >= 0.35)
                    # pero no ser sinonimos identicos (sim <= 0.88)
                    if 0.35 <= sim <= 0.88:
                        x1 = analizador_framing.proyectar_en_eje(e1[i], analizador_framing.eje_ideologico)
                        x2 = analizador_framing.proyectar_en_eje(e2[j], analizador_framing.eje_ideologico)
                        y1 = analizador_framing.proyectar_en_eje(e1[i], analizador_framing.eje_postura)
                        y2 = analizador_framing.proyectar_en_eje(e2[j], analizador_framing.eje_postura)

                        div_x = abs(x1 - x2)
                        div_y = abs(y1 - y2)
                        div_total = div_x + div_y

                        # Tension de encuadre ponderada
                        score = div_total * (1.0 + sim)

                        candidatos.append(ParAutomaticoDescubierto(
                            medio_a=m1,
                            termino_a=w1,
                            medio_b=m2,
                            termino_b=w2,
                            afinidad_semantica=round(sim, 3),
                            divergencia_encuadre=round(div_total, 3),
                            divergencia_ideologica=round(div_x, 3),
                            divergencia_postura=round(div_y, 3),
                            score=round(score, 3)
                        ))

        candidatos.sort(key=lambda x: x.score, reverse=True)

        # Deduplicar
        unicos: List[ParAutomaticoDescubierto] = []
        vistos: Set[Tuple[str, str]] = set()
        for c in candidatos:
            clave = tuple(sorted([c.termino_a, c.termino_b]))
            if clave not in vistos:
                vistos.add(clave)
                unicos.append(c)

        return unicos[:top_k]

    def analizar_suceso(
        self,
        suceso: SucesoCluster,
        analizador_framing=None,
        descubrir_automaticos: bool = True
    ) -> AnalisisLexicoSuceso:
        """
        Analiza el encuadre lexico dentro de un acontecimiento informativo.
        Identifica que terminos con CARGA POLITICA Y FRAMING emplea cada cabecera,
        filtrando estrictamente palabras neutras o facticas (como 'suceso', 'acontecimiento', 'martes', etc.).
        Genera una comparativa de terminos por medio y detecta choques de encuadre en vivo.
        """
        if analizador_framing is None:
            try:
                from src.models.framing_analyzer import AnalizadorEncuadre
                analizador_framing = AnalizadorEncuadre()
            except Exception:
                analizador_framing = None

        candidatos_por_medio: Dict[str, List[str]] = defaultdict(list)
        frecuencias_por_medio: Dict[str, Counter] = defaultdict(Counter)
        titulares_por_termino: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))

        for n in suceso.noticias:
            medio = n["medio"]
            texto_completo = f"{n['titular']} {n.get('entradilla', '')}"
            candidatos = self.extraer_candidatos_framing(texto_completo)
            candidatos_por_medio[medio].extend(candidatos)
            for c in set(candidatos):
                frecuencias_por_medio[medio][c] += 1
                titulares_por_termino[medio][c].append(n["titular"])

        todos_candidatos = list({c for c_list in candidatos_por_medio.values() for c in c_list})
        scores_terminos: Dict[str, Dict] = {}

        if analizador_framing is not None and getattr(analizador_framing, "modelo", None) is not None and todos_candidatos:
            try:
                embs = analizador_framing.modelo.encode(todos_candidatos, normalize_embeddings=True)
                for i, t in enumerate(todos_candidatos):
                    emb = embs[i]
                    if hasattr(analizador_framing, "calcular_carga_framing"):
                        res_carga = analizador_framing.calcular_carga_framing(emb)
                        sx = res_carga["score_ideologico"]
                        sy = res_carga["score_postura"]
                        sp = res_carga["score_politicidad"]
                        carga = res_carga["carga_total"]
                        dim_framing = res_carga.get("dimension_framing", "Conflicto y Poder Político")
                        icono_dim = res_carga.get("icono_dimension", "🏛️")
                    else:
                        sx = float(analizador_framing.proyectar_en_eje(emb, analizador_framing.eje_ideologico))
                        sy = float(analizador_framing.proyectar_en_eje(emb, analizador_framing.eje_postura))
                        sp = 0.0
                        carga = abs(sx) * 1.5 + abs(sy) * 1.2
                        dim_framing = "Conflicto y Poder Político"
                        icono_dim = "🏛️"

                    # FILTRO ESTRICTO ANTI-RUIDO NO POLITICO:
                    # Elimina palabras genericas de cronica como 'suceso', 'acontecimiento', 'declaraciones', 'horas'
                    if sp < -0.06:
                        continue
                    if carga < 0.18 and sp < 0.05 and abs(sx) < 0.08 and abs(sy) < 0.08:
                        continue

                    scores_terminos[t] = {
                        "emb": emb,
                        "score_ideologico": sx,
                        "score_postura": sy,
                        "score_politicidad": sp,
                        "carga_total": carga,
                        "dimension_framing": dim_framing,
                        "icono_dimension": icono_dim
                    }
            except Exception:
                pass

        # Si el filtro elimino todo o no hay modelo, respaldo basico
        if not scores_terminos and todos_candidatos:
            for t in todos_candidatos:
                # Filtrar explicitamente terminos neutros de prensa
                if normalizar_texto(t) in {"suceso", "acontecimiento", "horas", "declaraciones", "reunion", "informe", "martes", "miercoles"}:
                    continue
                scores_terminos[t] = {
                    "score_ideologico": 0.0,
                    "score_postura": 0.0,
                    "score_politicidad": 0.0,
                    "carga_total": 0.20,
                    "dimension_framing": "Conflicto y Poder Político",
                    "icono_dimension": "🏛️"
                }

        # 1. Construir comparativa de terminos por cabecera y vocabulario exclusivo
        terminos_por_medio: Dict[str, List[TerminoFraming]] = {}
        terminos_exclusivos_por_medio: Dict[str, List[TerminoFraming]] = {}
        vocabulario_exclusivo: Dict[str, List[str]] = {}

        for medio in suceso.medios_presentes:
            otros_medios = [om for om in suceso.medios_presentes if om != medio]
            cands_otros = set().union(*[candidatos_por_medio[om] for om in otros_medios]) if otros_medios else set()

            # Extraccion contrastiva bayesiana no supervisada (Monroe, Colaresi & Quinn, 2008)
            conteo_medio = Counter(candidatos_por_medio[medio])
            conteo_otros = Counter([c for om in otros_medios for c in candidatos_por_medio[om]])
            z_scores_medio = calcular_log_odds_dirichlet(conteo_medio, conteo_otros)

            cands_validos = [c for c in set(candidatos_por_medio[medio]) if c in scores_terminos]
            # Priorizar terminos con alta carga de encuadre y alto contraste relativo (z-score positivo)
            cands_validos.sort(
                key=lambda c: (
                    scores_terminos[c]["carga_total"] * (1.0 + max(0.0, z_scores_medio.get(c, 0.0) * 0.4)),
                    frecuencias_por_medio[medio][c]
                ),
                reverse=True
            )

            lista_tf: List[TerminoFraming] = []
            lista_excl_tf: List[TerminoFraming] = []

            for c in cands_validos:
                es_excl = (c not in cands_otros)
                sc = scores_terminos[c]
                z_val = z_scores_medio.get(c, 0.0)
                tf = TerminoFraming(
                    termino=c,
                    medio=medio,
                    score_ideologico=sc["score_ideologico"],
                    score_postura=sc["score_postura"],
                    score_politicidad=sc["score_politicidad"],
                    carga_total=sc["carga_total"],
                    es_exclusivo=es_excl,
                    frecuencia=frecuencias_por_medio[medio][c],
                    titulares=titulares_por_termino[medio][c][:3],
                    dimension_framing=sc.get("dimension_framing", "Conflicto y Poder Político"),
                    icono_dimension=sc.get("icono_dimension", "🏛️"),
                    z_score_contraste=z_val
                )
                lista_tf.append(tf)
                if es_excl:
                    lista_excl_tf.append(tf)

            terminos_por_medio[medio] = lista_tf[:12]
            terminos_exclusivos_por_medio[medio] = lista_excl_tf[:8]
            vocabulario_exclusivo[medio] = [t.termino for t in lista_excl_tf[:8]]

        # 2. Choques de encuadre dinamicos con deteccion de polarizacion semantica
        choques_encuadre: List[ParAutomaticoDescubierto] = []
        if len(suceso.medios_presentes) >= 2 and scores_terminos:
            candidatos_choque = []
            for m1, m2 in combinations(suceso.medios_presentes, 2):
                bloque_1 = clasificar_bloque_editorial(m1)
                bloque_2 = clasificar_bloque_editorial(m2)

                # Priorizar contraste editorial genuino (distintos bloques o priors divergentes)
                prior_1 = obtener_prior_editorial(m1)
                prior_2 = obtener_prior_editorial(m2)
                delta_prior = abs(prior_1 - prior_2)

                if bloque_1 == bloque_2 and delta_prior < 0.25:
                    continue

                terms_1 = [
                    t for t in terminos_por_medio.get(m1, [])
                    if "emb" in scores_terminos.get(t.termino, {}) and t.carga_total >= 0.18
                    and t.termino not in ENTIDADES_POLITICAS_NO_FRAMING and len(t.termino) >= 4
                ]
                terms_2 = [
                    t for t in terminos_por_medio.get(m2, [])
                    if "emb" in scores_terminos.get(t.termino, {}) and t.carga_total >= 0.18
                    and t.termino not in ENTIDADES_POLITICAS_NO_FRAMING and len(t.termino) >= 4
                ]

                for t1 in terms_1[:6]:
                    e1 = scores_terminos[t1.termino]["emb"]
                    for t2 in terms_2[:6]:
                        if son_misma_raiz(t1.termino, t2.termino):
                            continue

                        e2 = scores_terminos[t2.termino]["emb"]
                        sim = float(np.dot(e1, e2))
                        # Rango semantico ajustado para captar pares reales (amparo vs condena = 0.375, amnistia vs impunidad = 0.433)
                        if 0.28 <= sim <= 0.88:
                            div_x = abs(t1.score_ideologico - t2.score_ideologico)
                            div_y = abs(t1.score_postura - t2.score_postura)
                            div_total = div_x + div_y
                            es_dim_distinta = (t1.dimension_framing != t2.dimension_framing)

                            if div_total >= 0.18 or (es_dim_distinta and div_total >= 0.14):
                                bonus_opuestos = 1.3 if (
                                    (bloque_1 == "Izquierda" and bloque_2 == "Derecha") or
                                    (bloque_1 == "Derecha" and bloque_2 == "Izquierda")
                                ) else 1.0
                                bonus_dim = 0.25 if es_dim_distinta else 0.0
                                score_clash = (div_total + bonus_dim) * (1.0 + sim) * bonus_opuestos
                                candidatos_choque.append(ParAutomaticoDescubierto(
                                    medio_a=m1,
                                    termino_a=t1.termino,
                                    medio_b=m2,
                                    termino_b=t2.termino,
                                    afinidad_semantica=round(sim, 3),
                                    divergencia_encuadre=round(div_total, 3),
                                    divergencia_ideologica=round(div_x, 3),
                                    divergencia_postura=round(div_y, 3),
                                    score=round(score_clash, 3),
                                    dimension_a=t1.dimension_framing,
                                    dimension_b=t2.dimension_framing,
                                    icono_a=t1.icono_dimension,
                                    icono_b=t2.icono_dimension
                                ))

            candidatos_choque.sort(key=lambda x: x.score, reverse=True)
            unicos_choques: List[ParAutomaticoDescubierto] = []
            vistos_choques: Set[Tuple[str, str]] = set()
            for c in candidatos_choque:
                clave = tuple(sorted([c.termino_a, c.termino_b]))
                if clave not in vistos_choques:
                    vistos_choques.add(clave)
                    unicos_choques.append(c)
            # Conservar hasta 2 dilemas mas contrastados
            choques_encuadre = unicos_choques[:2]

        # 3. Enfoque editorial y foco tematico por espectro politico (Ground News Style)
        enfoques_por_bloque: Dict[str, EnfoqueEspectro] = {}
        for bloque_nom in ["Izquierda", "Centro", "Derecha"]:
            noticias_b = [n for n in suceso.noticias if clasificar_bloque_editorial(n["medio"]) == bloque_nom]
            if not noticias_b:
                continue

            medios_b = sorted(list({n["medio"] for n in noticias_b}))

            # Recopilar todos los terminos de encuadre extraidos para los medios de este bloque
            terminos_bloque_raw: List[TerminoFraming] = []
            for m in medios_b:
                terminos_bloque_raw.extend(terminos_por_medio.get(m, []))

            # Filtrar entidades y ordenar por carga e importancia
            terminos_bloque_validos = [
                t for t in terminos_bloque_raw
                if t.termino not in ENTIDADES_POLITICAS_NO_FRAMING and len(t.termino) >= 4
            ]
            terminos_bloque_validos.sort(key=lambda t: (t.carga_total * (1.0 + max(0.0, t.z_score_contraste * 0.4)), t.frecuencia), reverse=True)

            # Deduplicar preservando orden
            terminos_unicos: List[str] = []
            terminos_top_obj: List[TerminoFraming] = []
            vistos_term: Set[str] = set()
            for t in terminos_bloque_validos:
                if t.termino not in vistos_term and not any(son_misma_raiz(t.termino, vt) for vt in vistos_term):
                    vistos_term.add(t.termino)
                    terminos_unicos.append(t.termino)
                    terminos_top_obj.append(t)

            # El enfoque dominante se calcula a partir de los terminos de encuadre mas distintivos del bloque
            dims_bloque: Counter = Counter()
            for t in terminos_top_obj[:6]:
                if t.dimension_framing:
                    peso = max(0.1, t.carga_total) * (1.0 + max(0.0, t.z_score_contraste * 0.5))
                    dims_bloque[t.dimension_framing] += peso

            dim_dom = dims_bloque.most_common(1)[0][0] if dims_bloque else "Conflicto y Poder Político"
            icono_dom = DIMENSIONES_FRAMING_ACADEMICAS.get(dim_dom, {}).get("icono", "📌")

            titular_top = noticias_b[0]["titular"]

            enfoques_por_bloque[bloque_nom] = EnfoqueEspectro(
                bloque=bloque_nom,
                medios=medios_b,
                num_noticias=len(noticias_b),
                dimension_dominante=dim_dom,
                icono_dimension=icono_dom,
                terminos_clave=terminos_unicos[:4],
                titular_destacado=titular_top,
                score_ideologico_medio=0.0,
                score_postura_medio=0.0
            )

        # 4. Deteccion de pares preconfigurados de referencia (retrocompatibilidad)
        pares_detectados: List[ParLexicoDetectado] = []
        for term_a, term_b in self.pares_encuadre:
            pat_a = re.compile(rf"\b{re.escape(normalizar_texto(term_a))}", re.IGNORECASE)
            pat_b = re.compile(rf"\b{re.escape(normalizar_texto(term_b))}", re.IGNORECASE)

            usos_a: Dict[str, List[str]] = defaultdict(list)
            usos_b: Dict[str, List[str]] = defaultdict(list)

            for n in suceso.noticias:
                medio = n["medio"]
                texto_norm = normalizar_texto(f"{n['titular']} {n.get('entradilla', '')}")

                if pat_a.search(texto_norm):
                    usos_a[medio].append(n["titular"])
                if pat_b.search(texto_norm):
                    usos_b[medio].append(n["titular"])

            if usos_a or usos_b:
                medios_a = set(usos_a.keys())
                medios_b = set(usos_b.keys())
                es_conflicto = bool(medios_a and medios_b and (medios_a != medios_b or len(medios_a) > 0))
                pares_detectados.append(ParLexicoDetectado(
                    termino_a=term_a,
                    termino_b=term_b,
                    usos_a=dict(usos_a),
                    usos_b=dict(usos_b),
                    es_conflicto_directo=es_conflicto
                ))

        return AnalisisLexicoSuceso(
            cluster_id=suceso.cluster_id,
            titulo_representativo=suceso.titulo_representativo,
            medios_presentes=suceso.medios_presentes,
            vocabulario_exclusivo=vocabulario_exclusivo,
            pares_detectados=pares_detectados,
            pares_automaticos=choques_encuadre,
            terminos_por_medio=terminos_por_medio,
            terminos_exclusivos_por_medio=terminos_exclusivos_por_medio,
            choques_encuadre=choques_encuadre,
            enfoques_por_bloque=enfoques_por_bloque
        )

    def buscar_par_en_corpus(
        self,
        df: pd.DataFrame,
        termino_a: str,
        termino_b: str
    ) -> Dict:
        """
        Escanea todo el corpus en busca de dos terminos enfrentados.
        Permite saber que medios usan con mas frecuencia A frente a B.
        """
        pat_a = re.compile(rf"\b{re.escape(normalizar_texto(termino_a))}", re.IGNORECASE)
        pat_b = re.compile(rf"\b{re.escape(normalizar_texto(termino_b))}", re.IGNORECASE)

        df_scan = df.copy()
        textos_norm = [normalizar_texto(f"{t} {e}") for t, e in zip(df_scan["titular"], df_scan.get("entradilla", ""))]
        df_scan["_norm"] = textos_norm

        mask_a = df_scan["_norm"].str.contains(pat_a, regex=True)
        mask_b = df_scan["_norm"].str.contains(pat_b, regex=True)

        noticias_a = df_scan[mask_a]
        noticias_b = df_scan[mask_b]

        conteo_a = noticias_a["medio"].value_counts().to_dict()
        conteo_b = noticias_b["medio"].value_counts().to_dict()

        todos_medios = sorted(list(set(df_scan["medio"].unique())))
        tabla_comparativa = [
            {
                "Medio": m,
                f"Uso de '{termino_a}'": conteo_a.get(m, 0),
                f"Uso de '{termino_b}'": conteo_b.get(m, 0),
                "Preferencia": termino_a if conteo_a.get(m, 0) > conteo_b.get(m, 0) else (termino_b if conteo_b.get(m, 0) > conteo_a.get(m, 0) else "Equilibrado / Neutro")
            }
            for m in todos_medios
        ]

        return {
            "termino_a": termino_a,
            "termino_b": termino_b,
            "total_a": int(mask_a.sum()),
            "total_b": int(mask_b.sum()),
            "conteo_a": conteo_a,
            "conteo_b": conteo_b,
            "tabla_comparativa": tabla_comparativa,
            "ejemplos_a": [
                {"medio": r["medio"], "titular": r["titular"]}
                for _, r in noticias_a.head(6).iterrows()
            ],
            "ejemplos_b": [
                {"medio": r["medio"], "titular": r["titular"]}
                for _, r in noticias_b.head(6).iterrows()
            ]
        }

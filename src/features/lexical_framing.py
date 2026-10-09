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
from pathlib import Path
import re
import sys
from typing import Dict, List, Optional, Set, Tuple
import unicodedata
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Permitir ejecucion modular
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import PARES_LEXICOS_ENCUADRE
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


def normalizar_texto(texto: str) -> str:
    """Elimina tildes y diacriticos y convierte a minusculas."""
    texto_min = texto.lower()
    return "".join(
        c for c in unicodedata.normalize("NFD", texto_min)
        if unicodedata.category(c) != "Mn"
    )


def son_misma_raiz(w1: str, w2: str) -> bool:
    """Detecta si dos palabras comparten raiz morfologica o son variantes gramaticales."""
    if w1 == w2:
        return True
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
        Extrae unigramas y bigramas relevantes para analisis de encuadre politico y valorativo.
        """
        palabras = re.findall(r"\b[a-zA-Z\u00C0-\u017F]{4,}\b", texto)
        tokens = [p.lower() for p in palabras if normalizar_texto(p) not in STOPWORDS_ES]
        candidatos = list(tokens)
        for i in range(len(tokens) - 1):
            candidatos.append(f"{tokens[i]} {tokens[i+1]}")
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
                    else:
                        sx = float(analizador_framing.proyectar_en_eje(emb, analizador_framing.eje_ideologico))
                        sy = float(analizador_framing.proyectar_en_eje(emb, analizador_framing.eje_postura))
                        sp = 0.0
                        carga = abs(sx) * 1.5 + abs(sy) * 1.2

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
                        "carga_total": carga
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
                    "carga_total": 0.20
                }

        # 1. Construir comparativa de terminos por cabecera y vocabulario exclusivo
        terminos_por_medio: Dict[str, List[TerminoFraming]] = {}
        terminos_exclusivos_por_medio: Dict[str, List[TerminoFraming]] = {}
        vocabulario_exclusivo: Dict[str, List[str]] = {}

        for medio in suceso.medios_presentes:
            otros_medios = [om for om in suceso.medios_presentes if om != medio]
            cands_otros = set().union(*[candidatos_por_medio[om] for om in otros_medios]) if otros_medios else set()

            cands_validos = [c for c in set(candidatos_por_medio[medio]) if c in scores_terminos]
            cands_validos.sort(key=lambda c: (scores_terminos[c]["carga_total"], frecuencias_por_medio[medio][c]), reverse=True)

            lista_tf: List[TerminoFraming] = []
            lista_excl_tf: List[TerminoFraming] = []

            for c in cands_validos:
                es_excl = (c not in cands_otros)
                sc = scores_terminos[c]
                tf = TerminoFraming(
                    termino=c,
                    medio=medio,
                    score_ideologico=sc["score_ideologico"],
                    score_postura=sc["score_postura"],
                    score_politicidad=sc["score_politicidad"],
                    carga_total=sc["carga_total"],
                    es_exclusivo=es_excl,
                    frecuencia=frecuencias_por_medio[medio][c],
                    titulares=titulares_por_termino[medio][c][:3]
                )
                lista_tf.append(tf)
                if es_excl:
                    lista_excl_tf.append(tf)

            terminos_por_medio[medio] = lista_tf[:12]
            terminos_exclusivos_por_medio[medio] = lista_excl_tf[:8]
            vocabulario_exclusivo[medio] = [t.termino for t in lista_excl_tf[:8]]

        # 2. Choques de encuadre dinamicos (Framing Clashes)
        choques_encuadre: List[ParAutomaticoDescubierto] = []
        if len(suceso.medios_presentes) >= 2 and scores_terminos:
            candidatos_choque = []
            for m1, m2 in combinations(suceso.medios_presentes, 2):
                terms_1 = [t for t in terminos_por_medio.get(m1, []) if "emb" in scores_terminos.get(t.termino, {})]
                terms_2 = [t for t in terminos_por_medio.get(m2, []) if "emb" in scores_terminos.get(t.termino, {})]

                for t1 in terms_1[:8]:
                    e1 = scores_terminos[t1.termino]["emb"]
                    for t2 in terms_2[:8]:
                        if son_misma_raiz(t1.termino, t2.termino):
                            continue

                        e2 = scores_terminos[t2.termino]["emb"]
                        sim = float(np.dot(e1, e2))
                        if 0.28 <= sim <= 0.88:
                            div_x = abs(t1.score_ideologico - t2.score_ideologico)
                            div_y = abs(t1.score_postura - t2.score_postura)
                            div_total = div_x + div_y

                            if div_total >= 0.18:
                                score_clash = div_total * (1.0 + sim)
                                candidatos_choque.append(ParAutomaticoDescubierto(
                                    medio_a=m1,
                                    termino_a=t1.termino,
                                    medio_b=m2,
                                    termino_b=t2.termino,
                                    afinidad_semantica=round(sim, 3),
                                    divergencia_encuadre=round(div_total, 3),
                                    divergencia_ideologica=round(div_x, 3),
                                    divergencia_postura=round(div_y, 3),
                                    score=round(score_clash, 3)
                                ))

            candidatos_choque.sort(key=lambda x: x.score, reverse=True)
            unicos_choques: List[ParAutomaticoDescubierto] = []
            vistos_choques: Set[Tuple[str, str]] = set()
            for c in candidatos_choque:
                clave = tuple(sorted([c.termino_a, c.termino_b]))
                if clave not in vistos_choques:
                    vistos_choques.add(clave)
                    unicos_choques.append(c)
            choques_encuadre = unicos_choques[:6]

        # Respaldo de pares automaticos si no se encontraron choques
        if not choques_encuadre and (descubrir_automaticos or analizador_framing is not None):
            choques_encuadre = self.descubrir_pares_automaticos(suceso, analizador_framing=analizador_framing)

        # 3. Deteccion de pares preconfigurados de referencia (retrocompatibilidad)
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
            choques_encuadre=choques_encuadre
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

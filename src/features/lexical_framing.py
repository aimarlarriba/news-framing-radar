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
    "de", "la", "que", "el", "en", "y", "a", "los", "del", "se", "las", "por", "un", "para", "con", "no",
    "una", "su", "al", "lo", "como", "mas", "pero", "sus", "le", "ya", "o", "fue", "este", "ha", "si",
    "porque", "esta", "son", "entre", "esta", "cuando", "muy", "sin", "sobre", "ser", "tiene", "tambien",
    "me", "hasta", "hay", "donde", "quien", "desde", "todo", "nos", "durante", "todos", "uno", "les", "ni",
    "contra", "otros", "ese", "eso", "ante", "ellos", "e", "esto", "mi", "antes", "algunos", "que", "unos",
    "yo", "otro", "otras", "otra", "el", "tanto", "esa", "estos", "mucho", "quienes", "nada", "muchos",
    "cual", "poco", "ella", "estar", "estas", "algunas", "algo", "nosotros", "tras", "sera", "era",
    "cada", "hace", "dos", "tres", "cuatro", "cinco", "anos", "dia", "dias", "hoy", "ayer", "manana",
    "segun", "dice", "pide", "directo", "ultima", "hora", "video", "vea", "consulte", "texto", "integro",
    "sido", "este", "estan", "puede", "pueden", "hacer", "habia", "primer", "primera", "tras", "luego"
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
class AnalisisLexicoSuceso:
    cluster_id: int
    titulo_representativo: str
    medios_presentes: List[str]
    vocabulario_exclusivo: Dict[str, List[str]]  # {medio: [terminos_que_solo_usa_este_medio]}
    pares_detectados: List[ParLexicoDetectado]
    pares_automaticos: List[ParAutomaticoDescubierto] = field(default_factory=list)


class AnalizadorLexico:
    def __init__(self, pares_encuadre: Optional[List[Tuple[str, str]]] = None):
        """
        Inicializa el analizador lexico con la lista de dilemas de encuadre.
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
        descubrir_automaticos: bool = False
    ) -> AnalisisLexicoSuceso:
        """
        Analiza el encuadre lexico dentro de un acontecimiento informativo.
        Identifica que palabras son exclusivas de cada cabecera, que pares contrapuestos se activan,
        y opcionalmente descubre pares de forma automatica no supervisada.
        """
        palabras_por_medio: Dict[str, Set[str]] = defaultdict(set)
        frecuencias_por_medio: Dict[str, Counter] = defaultdict(Counter)

        for n in suceso.noticias:
            medio = n["medio"]
            texto_completo = f"{n['titular']} {n.get('entradilla', '')}"
            terminos = self.extraer_terminos_significativos(texto_completo)
            for t in terminos:
                t_norm = normalizar_texto(t)
                palabras_por_medio[medio].add(t_norm)
                frecuencias_por_medio[medio][t_norm] += 1

        # 1. Extraer palabras exclusivas (usadas por 1 medio y por NINGUN otro en este suceso)
        vocabulario_exclusivo: Dict[str, List[str]] = {}
        for medio, conjunto in palabras_por_medio.items():
            otros_medios = [m for m in palabras_por_medio.keys() if m != medio]
            palabras_otros = set().union(*[palabras_por_medio[m] for m in otros_medios]) if otros_medios else set()
            exclusivas = [p for p in conjunto if p not in palabras_otros]
            exclusivas.sort(key=lambda p: frecuencias_por_medio[medio][p], reverse=True)
            vocabulario_exclusivo[medio] = exclusivas[:8]

        # 2. Detectar pares de encuadre enfrentados en las noticias del suceso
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

        # 3. Descubrimiento automatico de pares enfrentados si se solicita
        pares_automaticos: List[ParAutomaticoDescubierto] = []
        if descubrir_automaticos or analizador_framing is not None:
            pares_automaticos = self.descubrir_pares_automaticos(suceso, analizador_framing=analizador_framing)

        return AnalisisLexicoSuceso(
            cluster_id=suceso.cluster_id,
            titulo_representativo=suceso.titulo_representativo,
            medios_presentes=suceso.medios_presentes,
            vocabulario_exclusivo=vocabulario_exclusivo,
            pares_detectados=pares_detectados,
            pares_automaticos=pares_automaticos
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

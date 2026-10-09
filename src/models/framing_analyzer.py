"""
src/models/framing_analyzer.py
Modulo de Analisis de Encuadre Editorial (Framing) y Polarizacion Multimedio.

Calcula la proyeccion cartesiana 2D de las noticias sobre dos ejes universales:
- Eje X (Ideologico): -1.0 = Izquierda / Progresismo <---> +1.0 = Derecha / Conservadurismo
- Eje Y (Postura):    -1.0 = Condena / Rechazo / Censura <---> +1.0 = Apoyo / Respaldo / Legitimacion

Incorpora calibracion SemAxis con pares contrastivos y priors editoriales para
garantizar una ordenacion robusta y coherente de las cabeceras en el mapa cartesiano.
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import sys
from typing import Any, Dict, List, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer

# Permitir ejecucion directa como script y como paquete modular
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import (
    POLO_CARGA_POLITICA,
    POLO_FACTICO_NEUTRO,
    DEFAULT_PESO_PRIOR,
    PRIORS_EDITORIALES,
    PARES_SEMAXIS_IDEOLOGIA,
    PARES_SEMAXIS_POSTURA,
    SBERT_MODEL_NAME,
    DIMENSIONES_FRAMING_ACADEMICAS,
)
from src.features.story_clusterer import SucesoCluster


@dataclass
class NoticiaEncuadre:
    id: str
    medio: str
    titular: str
    score_ideologico: float  # Coordenada X (-1.0 = Izquierda / Progresismo, +1.0 = Derecha / Conservadurismo)
    score_tono: float        # Coordenada Y (-1.0 = Condena / Rechazo, +1.0 = Apoyo / Respaldo)
    es_agencia: bool = False # Si proviene de teletipo EFE, Europa Press, etc.
    enlace: str = ""         # URL original de la noticia


@dataclass
class SucesoAnalizado:
    cluster_id: int
    titulo_representativo: str
    num_noticias: int
    medios_presentes: List[str]
    entidades_nucleares: List[str]
    indice_polarizacion: float  # Divergencia media entre cabeceras (0.0 = Consenso, >0.25 = Polarizado)
    coordenadas_por_medio: Dict[str, Tuple[float, float]]  # {medio: (x_medio, y_medio)}
    noticias_encuadre: List[NoticiaEncuadre]


class AnalizadorEncuadre:
    def __init__(self, nombre_modelo: str = SBERT_MODEL_NAME):
        """
        Inicializa el modelo Sentence-BERT y precalcula los vectores directores
        unitarios de los ejes semanticos utilizando SemAxis.
        """
        self.modelo = SentenceTransformer(nombre_modelo)

        # Construccion de ejes SemAxis mediante pares de contraste equilibrados
        self.eje_ideologico = self.crear_vector_semaxis(PARES_SEMAXIS_IDEOLOGIA)
        self.eje_postura = self.crear_vector_semaxis(PARES_SEMAXIS_POSTURA)
        self.eje_tono = self.eje_postura

        # Eje de Carga Politica / Salience (Encuadre ideologico y axiolgico vs lenguaje factico neutro)
        self.eje_carga_politica = self.crear_vector_eje(POLO_CARGA_POLITICA, POLO_FACTICO_NEUTRO)

        # Taxonomia multidimensional de encuadre (Moral Foundations & Media Frames Corpus)
        self.vectores_dimensiones_framing: Dict[str, np.ndarray] = {}
        for dim_nombre, dim_info in DIMENSIONES_FRAMING_ACADEMICAS.items():
            emb_ancla = self.modelo.encode(dim_info["ancla"], normalize_embeddings=True)
            self.vectores_dimensiones_framing[dim_nombre] = emb_ancla

        # Priors editoriales para calibracion bayesiana opcional
        self.priors_editoriales = PRIORS_EDITORIALES

    @staticmethod
    def normalizar(v: np.ndarray) -> np.ndarray:
        """Devuelve el vector unitario (norma L2 = 1)."""
        norma = np.linalg.norm(v)
        return v if norma == 0 else v / norma

    def crear_vector_semaxis(self, pares_contraste: List[Tuple[str, str]]) -> np.ndarray:
        """
        Construye el vector director unitario de un eje SemAxis promediando
        las direcciones normalizadas de pares polares contrastivos (An et al., 2018).
        """
        vectores_dif = []
        for pos, neg in pares_contraste:
            v_pos = self.modelo.encode(pos, normalize_embeddings=True)
            v_neg = self.modelo.encode(neg, normalize_embeddings=True)
            dif = v_pos - v_neg
            norma = np.linalg.norm(dif)
            if norma > 0:
                vectores_dif.append(dif / norma)

        if not vectores_dif:
            return np.zeros(384)

        eje = np.mean(vectores_dif, axis=0)
        return self.normalizar(eje)

    def crear_vector_eje(self, polo_positivo: str, polo_negativo: str) -> np.ndarray:
        """
        Construye el vector director unitario de un eje semantico bipolar clasico.
        v_eje = normalizar(v_positivo - v_negativo)
        """
        v_pos = self.modelo.encode(polo_positivo, normalize_embeddings=True)
        v_neg = self.modelo.encode(polo_negativo, normalize_embeddings=True)
        return self.normalizar(v_pos - v_neg)

    @staticmethod
    def proyectar_en_eje(embedding: np.ndarray, vector_eje: np.ndarray) -> float:
        """
        Calcula la proyeccion escalar (producto punto) del embedding sobre el eje.
        Valores > 0 indican cercania al polo positivo.
        Valores < 0 indican cercania al polo negativo.
        """
        return float(np.dot(embedding, vector_eje))

    def clasificar_dimension_framing(self, embedding: np.ndarray) -> Tuple[str, str, float]:
        """
        Identifica la dimension de encuadre academica (MFC / Moral Foundations) dominante
        mediante proyeccion de similitud coseno en el espacio vectorial multilingue.
        Devuelve (nombre_dimension, icono, score_afinidad).
        """
        mejor_dim = "Conflicto y Poder Político"
        max_sim = -1.0
        for dim_nombre, vec in self.vectores_dimensiones_framing.items():
            sim = float(np.dot(embedding, vec))
            if sim > max_sim:
                max_sim = sim
                mejor_dim = dim_nombre

        icono = DIMENSIONES_FRAMING_ACADEMICAS.get(mejor_dim, {}).get("icono", "📌")
        return mejor_dim, icono, round(max_sim, 3)

    def calcular_carga_framing(self, embedding: np.ndarray) -> Dict[str, Any]:
        """
        Calcula cuantitativamente la carga politica y valor de encuadre de un termino:
        - score_ideologico: Proyeccion en el eje izquierda/derecha (-1.0 a +1.0)
        - score_postura: Proyeccion en el eje condena/apoyo (-1.0 a +1.0)
        - score_politicidad: Distincion entre debate politico/axiologico y lenguaje factico/tramites
        - dimension_framing: Dimension academica dominante (MFC / Moral Foundations)
        - icono_dimension: Icono representativo de la dimension
        - afinidad_dimension: Similitud coseno con el ancla de la dimension
        - carga_total: Magnitud combinada de encuadre
        """
        score_x = self.proyectar_en_eje(embedding, self.eje_ideologico)
        score_y = self.proyectar_en_eje(embedding, self.eje_postura)
        score_p = self.proyectar_en_eje(embedding, self.eje_carga_politica)
        dim_nombre, icono, afinidad = self.clasificar_dimension_framing(embedding)
        carga = abs(score_x) * 1.5 + abs(score_y) * 1.2 + max(0.0, score_p) * 1.5
        return {
            "score_ideologico": round(float(score_x), 3),
            "score_postura": round(float(score_y), 3),
            "score_politicidad": round(float(score_p), 3),
            "dimension_framing": dim_nombre,
            "icono_dimension": icono,
            "afinidad_dimension": afinidad,
            "carga_total": round(float(carga), 3)
        }

    def calcular_coordenadas_noticia(
        self,
        embedding: np.ndarray,
        medio: str,
        peso_prior: float = DEFAULT_PESO_PRIOR
    ) -> Tuple[float, float]:
        """
        Calcula las coordenadas 2D (X = Ideologia, Y = Postura) combinando
        la proyeccion SemAxis del texto con la calibracion editorial bayesiana.
        
        Aplica modulacion de salience por politicidad:
        - Si la noticia es puramente factica o procesal (baja politicidad), se
          atenúan las coordenadas hacia la zona neutra y se evita que el ruido
          vectorial amplifique una polarizacion inexistente.
        - Si la noticia contiene debate, conflicto o encuadre ideologico real,
          despliega la proyeccion completa en los cuadrantes.
        """
        # Salience ideologica / politicidad del texto (-1.0 a +1.0)
        raw_p = self.proyectar_en_eje(embedding, self.eje_carga_politica)
        # salience in [0.08, 1.0]: si raw_p <= -0.05 es un tramite factual o cronica rutinaria
        salience = float(np.clip((raw_p + 0.05) / 0.15, 0.08, 1.0))

        # Eje X: Ideologia (-1 = Izq, +1 = Der)
        raw_x = self.proyectar_en_eje(embedding, self.eje_ideologico)
        norm_x = float(np.clip(raw_x * 3.5 * salience, -1.0, 1.0))
        prior_x = self.priors_editoriales.get(medio, 0.0)

        # En textos facticos el prior actua como ancla suave sin proyectar a los extremos
        x_final = float(np.clip(salience * norm_x + (1.0 - salience) * (prior_x * 0.4), -1.0, 1.0))

        # Eje Y: Postura / Tono valorativo (-1 = Condena / Alarma, +1 = Apoyo / Respaldo)
        raw_y = self.proyectar_en_eje(embedding, self.eje_postura)
        y_final = float(np.clip(raw_y * 3.5 * salience, -1.0, 1.0))

        return round(x_final, 4), round(y_final, 4)

    def analizar_suceso(self, suceso: SucesoCluster) -> SucesoAnalizado:
        """
        Analiza el encuadre editorial y calcula la polarizacion entre medios de un suceso.
        """
        # Paso 1: Codificar los textos de las noticias del suceso
        textos = [f"{n['titular']} {n.get('entradilla', '')}".strip() for n in suceso.noticias]
        embeddings = self.modelo.encode(textos, normalize_embeddings=True)

        # Paso 2: Proyectar cada noticia en los dos ejes semanticos
        noticias_encuadre: List[NoticiaEncuadre] = []
        for idx, n in enumerate(suceso.noticias):
            emb = embeddings[idx]
            x, y = self.calcular_coordenadas_noticia(emb, n["medio"])
            noticia = NoticiaEncuadre(
                id=n["id"],
                medio=n["medio"],
                titular=n["titular"],
                score_ideologico=x,
                score_tono=y,
                es_agencia=bool(n.get("es_agencia", False)),
                enlace=str(n.get("enlace", ""))
            )
            noticias_encuadre.append(noticia)

        # Paso 3: Agrupar por medio y calcular la coordenada promedio (x, y) de cada periodico
        noticias_por_medio = defaultdict(list)
        for n in noticias_encuadre:
            noticias_por_medio[n.medio].append(n)

        coordenadas_por_medio: Dict[str, Tuple[float, float]] = {}
        for medio, lista in noticias_por_medio.items():
            media_x = float(np.mean([item.score_ideologico for item in lista]))
            media_y = float(np.mean([item.score_tono for item in lista]))
            coordenadas_por_medio[medio] = (round(media_x, 4), round(media_y, 4))

        # Paso 4: Calcular el Indice de Polarizacion (distancia euclidea media entre pares de medios)
        if len(coordenadas_por_medio) >= 2:
            puntos = list(coordenadas_por_medio.values())
            distancias = [
                float(np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2))
                for p1, p2 in combinations(puntos, 2)
            ]
            indice_polarizacion = round(float(np.mean(distancias)), 4)
        else:
            indice_polarizacion = 0.0

        # Paso 5: Devolver el objeto estructurado
        return SucesoAnalizado(
            cluster_id=suceso.cluster_id,
            titulo_representativo=suceso.titulo_representativo,
            num_noticias=suceso.num_noticias,
            medios_presentes=suceso.medios_presentes,
            entidades_nucleares=suceso.entidades_nucleares,
            indice_polarizacion=indice_polarizacion,
            coordenadas_por_medio=coordenadas_por_medio,
            noticias_encuadre=noticias_encuadre
        )

    def analizar_todos(self, sucesos: List[SucesoCluster]) -> List[SucesoAnalizado]:
        """Procesa una lista completa de sucesos y los ordena por polarizacion descendente."""
        analizados = [self.analizar_suceso(s) for s in sucesos]
        analizados.sort(key=lambda s: s.indice_polarizacion, reverse=True)
        return analizados

"""
src/features/story_clusterer.py
Modulo de Mineria de Datos: Agrupamiento Jerarquico de Noticias por Suceso (Story Clustering).

Objetivo:
Identificar grupos de noticias que cubren el MISMO acontecimiento informativo
a partir de representaciones densas con Sentence-BERT y una regla explicable de
restriccion de entidades clave (Constrained Clustering).

Clasificacion de salida:
- sucesos_contrastados: cubiertos por >= 2 cabeceras distintas (aptos para medir polarizacion y sesgo).
- puntos_ciegos: cubiertos por 1 unica cabecera (exclusivas, agenda unilateral o silencios mediaticos).
"""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re
import sys
from typing import Dict, List, Optional, Set, Tuple
import unicodedata
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics.pairwise import cosine_similarity

# Permitir ejecucion directa como script y como paquete modular
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import (
    DEFAULT_CLUSTER_THRESHOLD,
    DEFAULT_LINKAGE,
    DEFAULT_MIN_OUTLETS,
    NOTICIAS_PARQUET,
    SBERT_MODEL_NAME,
    UBIQUITOUS_ENTITIES,
)


def _sin_tildes(texto: str) -> str:
    """Elimina tildes y diacriticos para comparacion semantica uniforme."""
    return "".join(
        c for c in unicodedata.normalize("NFD", texto)
        if unicodedata.category(c) != "Mn"
    )


# Conjunto normalizado de entidades ubicuas (minusculas y sin tildes)
UBICUAS_NORMALIZADAS: Set[str] = {_sin_tildes(p).lower() for p in UBIQUITOUS_ENTITIES}


# Verbos procedimentales y palabras de accion comunes al inicio de titulares
VERBOS_INICIALES_DESCARTE: Set[str] = {
    "muere", "detienen", "condenan", "rechazan", "exigen", "piden", "descubren",
    "anuncian", "acuerdan", "advierten", "avisan", "aprueban", "confirman", "investigan",
    "imputan", "proponen", "reclaman", "plantean", "critican", "defienden", "niegan",
    "censuran", "respaldan", "frenan", "pactan", "llaman", "llega", "suben", "bajan",
    "cae", "gana", "pierde", "rompe", "busca", "intenta", "vuelve", "sufre", "ordena",
    "avanza", "falla", "destapan", "alerta", "alertan", "suspende", "paraliza", "publica"
}


@dataclass
class SucesoCluster:
    cluster_id: int
    titulo_representativo: str
    num_noticias: int
    medios_presentes: List[str]
    entidades_nucleares: List[str]
    noticias: List[Dict]


@dataclass
class ResultadoAgrupamiento:
    sucesos_contrastados: List[SucesoCluster]
    puntos_ciegos: List[SucesoCluster]


class AgrupadorSucesos:
    def __init__(
        self,
        umbral_distancia: float = DEFAULT_CLUSTER_THRESHOLD,
        min_medios_distintos: int = DEFAULT_MIN_OUTLETS,
        criterio_enlace: str = DEFAULT_LINKAGE,
        nombre_modelo: str = SBERT_MODEL_NAME
    ):
        """
        Inicializa el agrupador de noticias por suceso con Sentence-BERT.
        """
        self.umbral_distancia = umbral_distancia
        self.min_medios_distintos = min_medios_distintos
        self.criterio_enlace = criterio_enlace
        self.modelo = SentenceTransformer(nombre_modelo)

    @staticmethod
    def extraer_entidades_clave(titular: str) -> Set[str]:
        """
        Extrae nombres propios y acronimos del titular excluyendo instituciones,
        entidades genericas/ubicuas y verbos de accion procedimentales al inicio del titular.
        """
        palabras = re.findall(r"\b[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+\b|\b[A-ZÁÉÍÓÚÑ]{2,}\b", titular)
        entidades_candidatas: Set[str] = set()
        for idx, p in enumerate(palabras):
            p_norm = _sin_tildes(p).lower()
            if p_norm in UBICUAS_NORMALIZADAS:
                continue
            # Descartar verbos procedimentales comunes si estan en posicion inicial
            if idx == 0 and p_norm in VERBOS_INICIALES_DESCARTE:
                continue
            if len(p) > 2:
                entidades_candidatas.add(p)
        return entidades_candidatas

    def generar_embeddings(self, textos: List[str]) -> np.ndarray:
        """
        Paso 1: Convierte la lista de textos (titular + entradilla) a vectores densos en R^384.
        """
        return self.modelo.encode(textos, normalize_embeddings=True)

    def calcular_matriz_distancia_restringida(
        self,
        embeddings: np.ndarray,
        titulares: List[str]
    ) -> np.ndarray:
        """
        Calcula la matriz de distancias coseno de SBERT e introduce la restriccion de entidades:
        Si dos noticias estan semanticamente cerca (distancia < 0.35) pero tienen entidades identificadas
        que NO tienen interseccion (protagonistas distintos), se veta la union asignando distancia 1.0.
        """
        sim_mat = cosine_similarity(embeddings)
        sim_mat = np.clip(sim_mat, 0.0, 1.0)
        dist_mat = 1.0 - sim_mat
        np.fill_diagonal(dist_mat, 0.0)

        n = len(titulares)
        entidades_por_noticia = [self.extraer_entidades_clave(t) for t in titulares]

        # Aplicacion de la restriccion de entidades (Veto de protagonistas disjuntos)
        for i in range(n):
            ents_i = entidades_por_noticia[i]
            if not ents_i:
                continue
            for j in range(i + 1, n):
                ents_j = entidades_por_noticia[j]
                if not ents_j:
                    continue
                # Si ambas noticias tienen entidades especificas identificadas
                # y no comparten NINGUNA, vetar la union forzando distancia maxima
                if dist_mat[i, j] < 0.35 and not (ents_i & ents_j):
                    dist_mat[i, j] = 1.0
                    dist_mat[j, i] = 1.0

        return dist_mat

    def ejecutar_clustering(self, matriz_distancias: np.ndarray) -> np.ndarray:
        """
        Paso 2: Aplica AgglomerativeClustering con enlace promedio sobre distancias precomputadas.
        """
        clusterer = AgglomerativeClustering(
            metric="precomputed",
            linkage=self.criterio_enlace,
            distance_threshold=self.umbral_distancia,
            n_clusters=None
        )
        return clusterer.fit_predict(matriz_distancias)

    def estructurar_resultados(
        self,
        df_noticias: pd.DataFrame,
        etiquetas_clusters: np.ndarray,
        embeddings: Optional[np.ndarray] = None
    ) -> ResultadoAgrupamiento:
        """
        Paso 3: Estructura los clusters y los divide en:
        - sucesos_contrastados: cubiertos por >= min_medios_distintos (debate cruzado para analisis de sesgo).
        - puntos_ciegos: cubiertos por 1 unico medio (agenda unilateral / exclusivas / temas silenciados).
        Selecciona el MEDOIDE SEMANTICO como titular representativo para maxima neutralidad y representatividad.
        """
        df = df_noticias.copy()
        df["cluster_id"] = etiquetas_clusters
        df["_original_idx"] = np.arange(len(df))

        contrastados: List[SucesoCluster] = []
        puntos_ciegos: List[SucesoCluster] = []

        for c_id, grupo in df.groupby("cluster_id"):
            medios = grupo["medio"].unique().tolist()
            ents_grupo = [self.extraer_entidades_clave(t) for t in grupo["titular"]]
            conteo = Counter([e for s in ents_grupo for e in s])
            entidades_nucleares = [e for e, c in conteo.most_common(5) if c >= max(1, len(grupo) // 2)]

            # Seleccion del medoide semantico (titular mas central y representativo del cluster)
            idx_relativo_medoide = 0
            if embeddings is not None and len(grupo) > 1:
                indices_embs = grupo["_original_idx"].to_numpy()
                sub_embs = embeddings[indices_embs]
                centroid = np.mean(sub_embs, axis=0, keepdims=True)
                norm_c = np.linalg.norm(centroid)
                if norm_c > 0:
                    centroid = centroid / norm_c
                    sims_al_centro = np.dot(sub_embs, centroid.T).flatten()
                    idx_relativo_medoide = int(np.argmax(sims_al_centro))

            titular_rep = grupo.iloc[idx_relativo_medoide]["titular"]
            noticias_clean = grupo.drop(columns=["_original_idx"]).to_dict(orient="records")

            suceso = SucesoCluster(
                cluster_id=int(c_id),
                titulo_representativo=titular_rep,
                num_noticias=len(grupo),
                medios_presentes=medios,
                entidades_nucleares=entidades_nucleares,
                noticias=noticias_clean
            )

            if len(medios) >= self.min_medios_distintos:
                contrastados.append(suceso)
            else:
                puntos_ciegos.append(suceso)

        # Ordenar por relevancia (los temas con mas noticias primero)
        contrastados.sort(key=lambda s: s.num_noticias, reverse=True)
        puntos_ciegos.sort(key=lambda s: s.num_noticias, reverse=True)

        return ResultadoAgrupamiento(
            sucesos_contrastados=contrastados,
            puntos_ciegos=puntos_ciegos
        )

    def procesar(self, df_noticias: pd.DataFrame) -> ResultadoAgrupamiento:
        """Pipeline completo: de DataFrame de noticias a resultado con sucesos contrastados y puntos ciegos."""
        df_limpio = df_noticias.copy()
        if "medio" in df_limpio.columns:
            df_limpio["medio"] = df_limpio["medio"].replace({"El Pais": "El País"})
        textos = df_limpio["texto_analisis"].tolist()
        titulares = df_limpio["titular"].tolist()
        embeddings = self.generar_embeddings(textos)
        matriz_dist = self.calcular_matriz_distancia_restringida(embeddings, titulares)
        etiquetas = self.ejecutar_clustering(matriz_dist)
        return self.estructurar_resultados(df_limpio, etiquetas, embeddings=embeddings)


if __name__ == "__main__":
    if NOTICIAS_PARQUET.exists():
        df_demo = pd.read_parquet(NOTICIAS_PARQUET)
        print(f"Cargadas {len(df_demo)} noticias de {NOTICIAS_PARQUET.name}")
        agrupador = AgrupadorSucesos()
        resultado = agrupador.procesar(df_demo)
        print(f"Sucesos contrastados (>=2 medios): {len(resultado.sucesos_contrastados)}")
        print(f"Puntos ciegos (1 medio): {len(resultado.puntos_ciegos)}")

"""
src/features/story_clusterer.py
Modulo de Mineria de Datos: Agrupamiento Jerarquico de Noticias por Suceso (Story Clustering).

Objetivo:
Identificar grupos de noticias que cubren el MISMO acontecimiento informativo
a partir de representaciones densas con Sentence-BERT y una regla explicable de
restriccion de entidades clave (Constrained Clustering).
"""

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import re
import sys
from typing import Dict, List, Optional, Set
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


@dataclass
class SucesoCluster:
    cluster_id: int
    titulo_representativo: str
    num_noticias: int
    medios_presentes: List[str]
    entidades_nucleares: List[str]
    noticias: List[Dict]


class AgrupadorSucesos:
    def __init__(
        self,
        nombre_modelo: str = SBERT_MODEL_NAME,
        umbral_distancia: float = DEFAULT_CLUSTER_THRESHOLD,
        min_medios_distintos: int = DEFAULT_MIN_OUTLETS,
        linkage: str = DEFAULT_LINKAGE
    ):
        """
        :param nombre_modelo: Modelo de Sentence-BERT optimizado para espanol.
        :param umbral_distancia: Distancia maxima para unir dos noticias en el mismo suceso.
        :param min_medios_distintos: Filtro de negocio: minimo de medios diferentes para validar el suceso.
        :param linkage: Metodo de enlace jerarquico ('average' validado optimo en benchmark).
        """
        self.modelo = SentenceTransformer(nombre_modelo)
        self.umbral_distancia = umbral_distancia
        self.min_medios_distintos = min_medios_distintos
        self.linkage = linkage

    @staticmethod
    def extraer_entidades_clave(titular: str) -> Set[str]:
        """
        Extrae nombres propios y acronimos del titular excluyendo instituciones
        y partidos genericos/ubicuos.
        """
        palabras = re.findall(r"\b[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+|\b[A-ZÁÉÍÓÚÑ]{2,}\b", titular)
        return {p for p in palabras if p not in UBIQUITOUS_ENTITIES and len(p) > 2}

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
        dist_mat = 1.0 - sim_mat
        np.fill_diagonal(dist_mat, 0.0)
        dist_mat = np.clip(dist_mat, 0.0, 1.0)

        entidades = [self.extraer_entidades_clave(t) for t in titulares]
        N = len(titulares)

        for i in range(N):
            for j in range(i + 1, N):
                if dist_mat[i, j] < 0.35:
                    e_i = entidades[i]
                    e_j = entidades[j]
                    # Si ambas tienen entidades y no comparten ninguna: veto matematico
                    if len(e_i) > 0 and len(e_j) > 0 and len(e_i.intersection(e_j)) == 0:
                        dist_mat[i, j] = 1.0
                        dist_mat[j, i] = 1.0

        return dist_mat

    def ejecutar_clustering(self, matriz_distancias: np.ndarray) -> np.ndarray:
        """
        Paso 2: Aplica AgglomerativeClustering con matriz precomputada de distancias.
        """
        clustering = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=self.umbral_distancia,
            metric="precomputed",
            linkage=self.linkage
        )
        return clustering.fit_predict(matriz_distancias)

    def extraer_sucesos_validos(
        self,
        df_noticias: pd.DataFrame,
        etiquetas_clusters: np.ndarray
    ) -> List[SucesoCluster]:
        """
        Paso 3: Asigna cada noticia a su cluster y filtra aplicando la regla de diseno:
        Solo se consideran 'sucesos validos' aquellos donde len(set(medios)) >= min_medios_distintos.
        """
        df = df_noticias.copy()
        df["cluster_id"] = etiquetas_clusters

        sucesos: List[SucesoCluster] = []

        for c_id, grupo in df.groupby("cluster_id"):
            medios = grupo["medio"].unique().tolist()
            if len(medios) >= self.min_medios_distintos:
                # Entidades mas representativas del cluster
                ents_grupo = [self.extraer_entidades_clave(t) for t in grupo["titular"]]
                conteo = Counter([e for s in ents_grupo for e in s])
                entidades_nucleares = [e for e, c in conteo.most_common(5) if c >= max(1, len(grupo) // 2)]

                suceso = SucesoCluster(
                    cluster_id=int(c_id),
                    titulo_representativo=grupo.iloc[0]["titular"],
                    num_noticias=len(grupo),
                    medios_presentes=medios,
                    entidades_nucleares=entidades_nucleares,
                    noticias=grupo.to_dict(orient="records")
                )
                sucesos.append(suceso)

        # Ordenar por relevancia (los temas con mas noticias primero)
        sucesos.sort(key=lambda s: s.num_noticias, reverse=True)
        return sucesos

    def procesar(self, df_noticias: pd.DataFrame) -> List[SucesoCluster]:
        """Pipeline completo: de DataFrame de noticias a lista de sucesos contrastados."""
        textos = df_noticias["texto_analisis"].tolist()
        titulares = df_noticias["titular"].tolist()
        embeddings = self.generar_embeddings(textos)
        matriz_dist = self.calcular_matriz_distancia_restringida(embeddings, titulares)
        etiquetas = self.ejecutar_clustering(matriz_dist)
        return self.extraer_sucesos_validos(df_noticias, etiquetas)


if __name__ == "__main__":
    if NOTICIAS_PARQUET.exists():
        df_hoy = pd.read_parquet(NOTICIAS_PARQUET)
        print(f"Cargadas {len(df_hoy)} noticias reales. Agrupando por sucesos...")
        
        agrupador = AgrupadorSucesos()
        sucesos = agrupador.procesar(df_hoy)

        print(f"\n[OK] Se han detectado {len(sucesos)} sucesos cubiertos por >= {agrupador.min_medios_distintos} medios distintos:\n")
        for i, s in enumerate(sucesos, 1):
            ents_txt = f" | Entidades: {', '.join(s.entidades_nucleares)}" if s.entidades_nucleares else ""
            print(f"=== SUCESO #{i} ({s.num_noticias} noticias | Medios: {', '.join(s.medios_presentes)}{ents_txt}) ===")
            for n in s.noticias:
                print(f"  * [{n['medio']}] {n['titular']}")
            print()
    else:
        print(f"No se encuentra el archivo {NOTICIAS_PARQUET}. Ejecuta primero rss_collector.py.")

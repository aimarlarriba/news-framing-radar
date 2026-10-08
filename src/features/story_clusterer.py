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


@dataclass
class ResultadoAgrupamiento:
    sucesos_contrastados: List[SucesoCluster]  # >= min_medios_distintos (debate cruzado para radar 2D)
    puntos_ciegos: List[SucesoCluster]         # 1 solo medio (cobertura unilateral / exclusivas / agenda)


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
        :param min_medios_distintos: Filtro de negocio: minimo de medios diferentes para validar el suceso contrastado.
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

    def extraer_sucesos(
        self,
        df_noticias: pd.DataFrame,
        etiquetas_clusters: np.ndarray
    ) -> ResultadoAgrupamiento:
        """
        Paso 3: Asigna cada noticia a su cluster y clasifica en:
        - sucesos_contrastados: cubiertos por >= min_medios_distintos (debate cruzado para analisis de sesgo).
        - puntos_ciegos: cubiertos por 1 unico medio (agenda unilateral / exclusivas / temas silenciados).
        """
        df = df_noticias.copy()
        df["cluster_id"] = etiquetas_clusters

        contrastados: List[SucesoCluster] = []
        puntos_ciegos: List[SucesoCluster] = []

        for c_id, grupo in df.groupby("cluster_id"):
            medios = grupo["medio"].unique().tolist()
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
        textos = df_noticias["texto_analisis"].tolist()
        titulares = df_noticias["titular"].tolist()
        embeddings = self.generar_embeddings(textos)
        matriz_dist = self.calcular_matriz_distancia_restringida(embeddings, titulares)
        etiquetas = self.ejecutar_clustering(matriz_dist)
        return self.extraer_sucesos(df_noticias, etiquetas)


if __name__ == "__main__":
    if NOTICIAS_PARQUET.exists():
        df_hoy = pd.read_parquet(NOTICIAS_PARQUET)
        print(f"Cargadas {len(df_hoy)} noticias reales. Agrupando por sucesos...")
        
        agrupador = AgrupadorSucesos()
        resultado = agrupador.procesar(df_hoy)

        print(f"\n=======================================================")
        print(f"1. SUCESOS CONTRASTADOS (>= {agrupador.min_medios_distintos} medios distintos): {len(resultado.sucesos_contrastados)}")
        print(f"=======================================================\n")
        for i, s in enumerate(resultado.sucesos_contrastados, 1):
            ents_txt = f" | Entidades: {', '.join(s.entidades_nucleares)}" if s.entidades_nucleares else ""
            print(f"=== SUCESO #{i} ({s.num_noticias} noticias | Medios: {', '.join(s.medios_presentes)}{ents_txt}) ===")
            for n in s.noticias:
                print(f"  * [{n['medio']}] {n['titular']}")
            print()

        print(f"\n=======================================================")
        print(f"2. PUNTOS CIEGOS / EXCLUSIVAS (1 solo medio): {len(resultado.puntos_ciegos)}")
        print(f"=======================================================\n")
        resumen_ciegos = Counter([s.medios_presentes[0] for s in resultado.puntos_ciegos])
        for medio, count in resumen_ciegos.most_common():
            print(f"  * {medio:<12}: {count} temas unicos / no cubiertos por otros medios")
            
        print("\nEjemplos destacados de temas en exclusiva / puntos ciegos:")
        for s in resultado.puntos_ciegos[:8]:
            print(f"  - [{s.medios_presentes[0]}] {s.titulo_representativo}")
    else:
        print(f"No se encuentra el archivo {NOTICIAS_PARQUET}. Ejecuta primero rss_collector.py.")

"""
src/models/framing_analyzer.py
Modulo de Analisis de Encuadre Editorial (Framing) y Polarizacion Multimedio.

Calcula la proyeccion cartesiana 2D de las noticias sobre dos ejes universales:
- Eje X (Ideologico): -1.0 = Izquierda / Progresismo <---> +1.0 = Derecha / Conservadurismo
- Eje Y (Postura):    -1.0 = Condena / Rechazo / Censura <---> +1.0 = Apoyo / Respaldo / Legitimacion

Calcula el Indice de Polarizacion Multimedio como la divergencia euclidea media
entre los centroides editoriales de las distintas cabeceras.
"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
import sys
from typing import Dict, List, Optional, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer

# Permitir ejecucion directa como script y como paquete modular
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import (
    POLO_IZQUIERDA,
    POLO_DERECHA,
    POLO_CONDENA,
    POLO_APOYO,
    SBERT_MODEL_NAME,
)
from src.features.story_clusterer import SucesoCluster


@dataclass
class NoticiaEncuadre:
    id: str
    medio: str
    titular: str
    score_ideologico: float  # Coordenada X (-1.0 = Izquierda / Progresismo, +1.0 = Derecha / Conservadurismo)
    score_tono: float        # Coordenada Y (-1.0 = Condena / Rechazo, +1.0 = Apoyo / Respaldo)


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
        unitarios de los ejes semanticos definidos en src.config.
        """
        self.modelo = SentenceTransformer(nombre_modelo)

        # Construccion de los vectores directores unitarios en R^384
        # Eje X: Positivo = Derecha / Conservadurismo, Negativo = Izquierda / Progresismo
        self.eje_ideologico = self.crear_vector_eje(
            polo_positivo=POLO_DERECHA,
            polo_negativo=POLO_IZQUIERDA
        )
        # Eje Y: Positivo = Apoyo / Respaldo / Legitimacion, Negativo = Condena / Rechazo / Censura
        self.eje_tono = self.crear_vector_eje(
            polo_positivo=POLO_APOYO,
            polo_negativo=POLO_CONDENA
        )
        # Alias para semantica de postura
        self.eje_postura = self.eje_tono

    @staticmethod
    def normalizar(v: np.ndarray) -> np.ndarray:
        """Devuelve el vector unitario (norma L2 = 1)."""
        norma = np.linalg.norm(v)
        return v if norma == 0 else v / norma

    def crear_vector_eje(self, polo_positivo: str, polo_negativo: str) -> np.ndarray:
        """
        Construye el vector director unitario de un eje semantico:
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

    def analizar_suceso(self, suceso: SucesoCluster) -> SucesoAnalizado:
        """
        Analiza el encuadre editorial y calcula la polarizacion entre medios de un suceso.
        """
        # Paso 1: Codificar los textos de las noticias del suceso
        textos = [n["texto_analisis"] for n in suceso.noticias]
        embeddings = self.modelo.encode(textos, normalize_embeddings=True)

        # Paso 2: Proyectar cada noticia en los dos ejes semanticos
        noticias_encuadre: List[NoticiaEncuadre] = []
        for idx, n in enumerate(suceso.noticias):
            emb = embeddings[idx]
            x = self.proyectar_en_eje(emb, self.eje_ideologico)
            y = self.proyectar_en_eje(emb, self.eje_tono)
            noticia = NoticiaEncuadre(
                id=n["id"],
                medio=n["medio"],
                titular=n["titular"],
                score_ideologico=round(x, 4),
                score_tono=round(y, 4)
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


if __name__ == "__main__":
    from src.features.story_clusterer import AgrupadorSucesos
    import pandas as pd
    from src.config import NOTICIAS_PARQUET

    if NOTICIAS_PARQUET.exists():
        df_hoy = pd.read_parquet(NOTICIAS_PARQUET)
        print("Cargando y agrupando noticias...")
        agrupador = AgrupadorSucesos()
        resultado = agrupador.procesar(df_hoy)

        if resultado.sucesos_contrastados:
            print(f"Analizando encuadre y polarizacion sobre {len(resultado.sucesos_contrastados)} sucesos contrastados...\n")
            analizador = AnalizadorEncuadre()
            analizados = analizador.analizar_todos(resultado.sucesos_contrastados)

            for i, s in enumerate(analizados[:5], 1):
                print(f"Suceso #{i} | Polarizacion: {s.indice_polarizacion:.4f}")
                print(f"  Titulo: {s.titulo_representativo}")
                print(f"  Medios: {s.medios_presentes}")
                print(f"  Coordenadas: {s.coordenadas_por_medio}")
                print("-" * 60)

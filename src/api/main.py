"""
src/api/main.py
API REST de Alto Rendimiento para News Framing Radar construida con FastAPI.

Endpoints:
- GET  /                  : Informacion de la API y documentacion interactiva.
- GET  /api/health        : Estado de salud y metricas del corpus en disco.
- GET  /api/sucesos       : Lista de sucesos contrastados con polarizacion y coordenadas 2D.
- GET  /api/puntos-ciegos : Lista de coberturas unilaterales y temas exclusivos por medio.
- POST /api/recolectar    : Dispara la recoleccion incremental de los feeds RSS en vivo.
"""

from pathlib import Path
import sys
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd

# Permitir ejecucion modular y directa
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import NOTICIAS_PARQUET
from src.data.rss_collector import ColectorRSS
from src.features.story_clusterer import AgrupadorSucesos, ResultadoAgrupamiento
from src.models.framing_analyzer import AnalizadorEncuadre, SucesoAnalizado

app = FastAPI(
    title="News Framing Radar API",
    description="Auditoria algoritmica de sesgo, encuadre y polarizacion en la prensa digital espanola.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Permitir CORS para cualquier cliente frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Cache en memoria para evitar recomputar innecesariamente
_cache_agrupamiento: Optional[ResultadoAgrupamiento] = None
_cache_analizados: Optional[List[SucesoAnalizado]] = None


def obtener_datos_procesados(forzar_recarga: bool = False):
    """Carga los datos y ejecuta el pipeline de agrupamiento y encuadre si no estan en cache."""
    global _cache_agrupamiento, _cache_analizados

    if not NOTICIAS_PARQUET.exists():
        raise HTTPException(
            status_code=404,
            detail="No se ha encontrado el archivo de noticias procesadas. Ejecuta /api/recolectar primero."
        )

    if _cache_analizados is None or forzar_recarga:
        df = pd.read_parquet(NOTICIAS_PARQUET)
        agrupador = AgrupadorSucesos()
        _cache_agrupamiento = agrupador.procesar(df)

        analizador = AnalizadorEncuadre()
        _cache_analizados = analizador.analizar_todos(_cache_agrupamiento.sucesos_contrastados)

    return _cache_agrupamiento, _cache_analizados


@app.get("/", tags=["Info"])
def root():
    return {
        "proyecto": "News Framing Radar",
        "descripcion": "Auditoria de encuadre y polarizacion mediatica en tiempo real",
        "version": "1.0.0",
        "docs": "/docs",
        "medios_monitorizados": ["El Pais", "El Mundo", "ABC", "elDiario.es"]
    }


@app.get("/api/health", tags=["Salud"])
def health():
    existe_corpus = NOTICIAS_PARQUET.exists()
    total_filas = 0
    if existe_corpus:
        try:
            df = pd.read_parquet(NOTICIAS_PARQUET)
            total_filas = len(df)
        except Exception:
            pass

    return {
        "status": "healthy",
        "corpus_disponible": existe_corpus,
        "total_noticias": total_filas,
        "ruta_datos": str(NOTICIAS_PARQUET)
    }


@app.get("/api/sucesos", tags=["Sucesos & Polarizacion"])
def listar_sucesos():
    """Devuelve los sucesos contrastados cubiertos por >= 2 medios ordenados por polarizacion."""
    _, sucesos_analizados = obtener_datos_procesados()
    return {
        "total_sucesos": len(sucesos_analizados),
        "sucesos": [
            {
                "cluster_id": s.cluster_id,
                "titulo": s.titulo_representativo,
                "num_noticias": s.num_noticias,
                "medios_presentes": s.medios_presentes,
                "entidades_nucleares": s.entidades_nucleares,
                "indice_polarizacion": s.indice_polarizacion,
                "coordenadas_por_medio": s.coordenadas_por_medio,
                "noticias": [
                    {
                        "id": n.id,
                        "medio": n.medio,
                        "titular": n.titular,
                        "score_ideologico": n.score_ideologico,
                        "score_tono": n.score_tono
                    }
                    for n in s.noticias_encuadre
                ]
            }
            for s in sucesos_analizados
        ]
    }


@app.get("/api/puntos-ciegos", tags=["Puntos Ciegos & Agenda"])
def listar_puntos_ciegos():
    """Devuelve los temas cubiertos en exclusiva por un unico medio (agenda unilateral)."""
    agrupamiento, _ = obtener_datos_procesados()
    ciegos = agrupamiento.puntos_ciegos

    resumen_por_medio = {}
    for s in ciegos:
        medio = s.medios_presentes[0]
        resumen_por_medio[medio] = resumen_por_medio.get(medio, 0) + 1

    return {
        "total_puntos_ciegos": len(ciegos),
        "resumen_por_medio": resumen_por_medio,
        "historias": [
            {
                "cluster_id": s.cluster_id,
                "medio": s.medios_presentes[0],
                "titulo": s.titulo_representativo,
                "entidades": s.entidades_nucleares,
                "noticias": [
                    {"titular": n["titular"], "enlace": n.get("enlace", "")}
                    for n in s.noticias
                ]
            }
            for s in ciegos
        ]
    }


@app.post("/api/recolectar", tags=["Ingesta"])
def recolectar_en_vivo(background_tasks: BackgroundTasks):
    """Lanza la recoleccion incremental de los RSS en segundo plano y actualiza el corpus."""
    def tarea_recoleccion():
        global _cache_agrupamiento, _cache_analizados
        colector = ColectorRSS()
        nuevas = colector.recolectar_todas()
        if nuevas:
            colector.guardar_incremental(nuevas)
            # Invalidar cache
            _cache_agrupamiento = None
            _cache_analizados = None

    background_tasks.add_task(tarea_recoleccion)
    return {
        "mensaje": "Recoleccion incremental iniciada en segundo plano.",
        "status": "in_progress"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)

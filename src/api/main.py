"""
src/api/main.py
API REST de Alto Rendimiento para News Framing Radar construida con FastAPI.

Endpoints:
- GET  /                           : Informacion de la API y documentacion interactiva.
- GET  /api/health                 : Estado de salud y metricas del corpus en disco.
- GET  /api/sucesos                : Lista de sucesos contrastados con polarizacion y coordenadas 2D.
- GET  /api/sucesos/{cluster_id}/lexico: Analisis lexico y batalla del lenguaje para un suceso concreto.
- GET  /api/lexico/comparar        : Comparador de pares lexicos contrapuestos (ej. Huelga vs Disturbios).
- GET  /api/puntos-ciegos          : Lista de coberturas unilaterales y temas exclusivos por medio.
- POST /api/recolectar             : Dispara la recoleccion incremental de los feeds RSS en vivo.
"""

from pathlib import Path
import sys
from typing import Dict, List, Optional
from fastapi import FastAPI, HTTPException, BackgroundTasks, Query
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd

# Permitir ejecucion modular y directa
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config import NOTICIAS_PARQUET, PARES_LEXICOS_ENCUADRE, FEEDS_CONFIG
from src.data.rss_collector import ColectorRSS
from src.features.story_clusterer import AgrupadorSucesos, ResultadoAgrupamiento
from src.features.lexical_framing import AnalizadorLexico
from src.models.framing_analyzer import AnalizadorEncuadre, SucesoAnalizado

app = FastAPI(
    title="News Framing Radar API",
    description="Auditoria algoritmica de sesgo, encuadre editorial, polarizacion y batalla del lenguaje en prensa digital.",
    version="1.1.0",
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
_cache_df: Optional[pd.DataFrame] = None
_cache_analizador_modelo: Optional[AnalizadorEncuadre] = None


def obtener_datos_procesados(forzar_recarga: bool = False):
    """Carga los datos y ejecuta el pipeline de agrupamiento y encuadre si no estan en cache."""
    global _cache_agrupamiento, _cache_analizados, _cache_df, _cache_analizador_modelo

    if not NOTICIAS_PARQUET.exists():
        raise HTTPException(
            status_code=404,
            detail="No se ha encontrado el archivo de noticias procesadas. Ejecuta /api/recolectar primero."
        )

    if _cache_analizados is None or _cache_df is None or forzar_recarga:
        df = pd.read_parquet(NOTICIAS_PARQUET)
        df["medio"] = df["medio"].replace({"El Pais": "El País"})
        _cache_df = df

        agrupador = AgrupadorSucesos()
        _cache_agrupamiento = agrupador.procesar(df)

        analizador = AnalizadorEncuadre()
        _cache_analizados = analizador.analizar_todos(_cache_agrupamiento.sucesos_contrastados)
        _cache_analizador_modelo = analizador

    return _cache_agrupamiento, _cache_analizados, _cache_df


@app.get("/", tags=["Info"])
def root():
    return {
        "proyecto": "News Framing Radar",
        "descripcion": "Auditoria de encuadre, polarizacion y batalla del lenguaje en tiempo real",
        "version": "1.1.0",
        "docs": "/docs",
        "medios_monitorizados": list(FEEDS_CONFIG.keys()),
        "pares_lexicos_configurados": len(PARES_LEXICOS_ENCUADRE)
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
    _, sucesos_analizados, _ = obtener_datos_procesados()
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


@app.get("/api/sucesos/{cluster_id}/lexico", tags=["Encuadre Léxico"])
def analizar_lexico_suceso(cluster_id: int):
    """Devuelve el vocabulario exclusivo y los dilemas de encuadre detectados para un suceso especifico."""
    agrupamiento, _, _ = obtener_datos_procesados()
    todos = agrupamiento.sucesos_contrastados + agrupamiento.puntos_ciegos
    suceso = next((s for s in todos if s.cluster_id == cluster_id), None)

    if suceso is None:
        raise HTTPException(status_code=404, detail=f"Suceso con cluster_id={cluster_id} no encontrado.")

    analizador_lexico = AnalizadorLexico()
    analizador_framing = _cache_analizador_modelo
    analisis = analizador_lexico.analizar_suceso(suceso, analizador_framing=analizador_framing, descubrir_automaticos=True)

    return {
        "cluster_id": cluster_id,
        "titulo": analisis.titulo_representativo,
        "medios_presentes": analisis.medios_presentes,
        "vocabulario_exclusivo": analisis.vocabulario_exclusivo,
        "comparativa_medios": {
            medio: [
                {
                    "termino": t.termino,
                    "score_ideologico": t.score_ideologico,
                    "score_postura": t.score_postura,
                    "score_politicidad": t.score_politicidad,
                    "carga_total": t.carga_total,
                    "es_exclusivo": t.es_exclusivo,
                    "frecuencia": t.frecuencia,
                    "titulares": t.titulares
                }
                for t in lista_t
            ]
            for medio, lista_t in analisis.terminos_por_medio.items()
        },
        "pares_detectados": [
            {
                "termino_a": p.termino_a,
                "termino_b": p.termino_b,
                "usos_a": p.usos_a,
                "usos_b": p.usos_b,
                "es_conflicto_directo": p.es_conflicto_directo
            }
            for p in analisis.pares_detectados
        ],
        "pares_automaticos": [
            {
                "medio_a": p.medio_a,
                "termino_a": p.termino_a,
                "medio_b": p.medio_b,
                "termino_b": p.termino_b,
                "afinidad_semantica": p.afinidad_semantica,
                "divergencia_encuadre": p.divergencia_encuadre,
                "divergencia_ideologica": p.divergencia_ideologica,
                "divergencia_postura": p.divergencia_postura,
                "score": p.score
            }
            for p in analisis.pares_automaticos
        ],
        "choques_encuadre": [
            {
                "medio_a": p.medio_a,
                "termino_a": p.termino_a,
                "medio_b": p.medio_b,
                "termino_b": p.termino_b,
                "afinidad_semantica": p.afinidad_semantica,
                "divergencia_encuadre": p.divergencia_encuadre,
                "divergencia_ideologica": p.divergencia_ideologica,
                "divergencia_postura": p.divergencia_postura,
                "score": p.score
            }
            for p in analisis.choques_encuadre
        ],
        "enfoques_por_bloque": {
            bloque: {
                "bloque": enf.bloque,
                "medios": enf.medios,
                "num_noticias": enf.num_noticias,
                "dimension_dominante": enf.dimension_dominante,
                "icono_dimension": enf.icono_dimension,
                "terminos_clave": enf.terminos_clave,
                "titular_destacado": enf.titular_destacado,
                "score_ideologico_medio": enf.score_ideologico_medio,
                "score_postura_medio": enf.score_postura_medio,
            }
            for bloque, enf in analisis.enfoques_por_bloque.items()
        }
    }


@app.get("/api/sucesos/filtrar", tags=["Sucesos & Polarizacion"])
def filtrar_sucesos(
    q: Optional[str] = Query(None, description="Termino de busqueda (titular, protagonista o palabra clave)"),
    medio: Optional[str] = Query(None, description="Filtrar sucesos cubiertos por este medio"),
    min_polarizacion: Optional[float] = Query(None, description="Filtrar sucesos con polarizacion >= umbral")
):
    """Permite buscar y filtrar los sucesos de la agenda por texto, medio o polarizacion minima."""
    _, sucesos_analizados, _ = obtener_datos_procesados()
    filtrados = sucesos_analizados

    if q:
        q_norm = q.lower().strip()
        filtrados = [
            s for s in filtrados
            if q_norm in s.titulo_representativo.lower()
            or any(q_norm in ent.lower() for ent in s.entidades_nucleares)
            or any(q_norm in n.titular.lower() for n in s.noticias_encuadre)
        ]

    if medio:
        filtrados = [s for s in filtrados if medio in s.medios_presentes]

    if min_polarizacion is not None:
        filtrados = [s for s in filtrados if s.indice_polarizacion >= min_polarizacion]

    return {
        "criterios": {"q": q, "medio": medio, "min_polarizacion": min_polarizacion},
        "total_coincidencias": len(filtrados),
        "sucesos": [
            {
                "cluster_id": s.cluster_id,
                "titulo": s.titulo_representativo,
                "num_noticias": s.num_noticias,
                "medios_presentes": s.medios_presentes,
                "entidades_nucleares": s.entidades_nucleares,
                "indice_polarizacion": s.indice_polarizacion,
                "coordenadas_por_medio": s.coordenadas_por_medio
            }
            for s in filtrados
        ]
    }


@app.get("/api/lexico/comparar", tags=["Encuadre Léxico"])
def comparar_terminos_corpus(
    termino_a: str = Query(..., description="Primer termino del par (ej. 'Huelga' o 'Inmigrantes')"),
    termino_b: str = Query(..., description="Segundo termino contrapuesto (ej. 'Disturbios' o 'Invasion')")
):
    """Compara el uso de dos terminos enfrentados a traves de todo el corpus de noticias."""
    _, _, df = obtener_datos_procesados()
    analizador_lexico = AnalizadorLexico()
    return analizador_lexico.buscar_par_en_corpus(df, termino_a, termino_b)


@app.get("/api/puntos-ciegos", tags=["Puntos Ciegos & Agenda"])
def listar_puntos_ciegos():
    """Devuelve los temas cubiertos en exclusiva por un unico medio (agenda unilateral)."""
    agrupamiento, _, _ = obtener_datos_procesados()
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
    """Lanza la recoleccion incremental de los RSS en segundo plano y actualiza el corpus con proteccion de concurrencia."""
    def tarea_recoleccion():
        global _cache_agrupamiento, _cache_analizados, _cache_df, _cache_analizador_modelo
        colector = ColectorRSS()
        nuevas = colector.recolectar_todas()
        if nuevas:
            colector.guardar_incremental(nuevas)
            # Invalidar cache de forma segura
            _cache_agrupamiento = None
            _cache_analizados = None
            _cache_df = None
            _cache_analizador_modelo = None

    background_tasks.add_task(tarea_recoleccion)
    return {
        "mensaje": "Recoleccion incremental asincrona iniciada en segundo plano.",
        "status": "in_progress"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8000, reload=True)

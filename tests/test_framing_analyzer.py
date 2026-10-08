"""
Pruebas unitarias para el Analizador de Encuadre y Polarizacion.
"""
import pytest
import numpy as np
from src.models.framing_analyzer import AnalizadorEncuadre, NoticiaEncuadre
from src.features.story_clusterer import SucesoCluster


def test_vectores_eje_unitarios():
    analizador = AnalizadorEncuadre()
    norm_x = np.linalg.norm(analizador.eje_ideologico)
    norm_y = np.linalg.norm(analizador.eje_tono)
    assert np.isclose(norm_x, 1.0, atol=1e-5), "El vector ideologico debe tener norma unitaria"
    assert np.isclose(norm_y, 1.0, atol=1e-5), "El vector de postura debe tener norma unitaria"


def test_polarizacion_no_negativa():
    analizador = AnalizadorEncuadre()
    suceso = SucesoCluster(
        cluster_id=1,
        titulo_representativo="Debate sobre la guerra de Gaza",
        num_noticias=2,
        medios_presentes=["El País", "El Mundo"],
        entidades_nucleares=["Gaza"],
        noticias=[
            {"id": "1", "medio": "El País", "titular": "Bombardeos sobre Gaza", "texto_analisis": "Alto el fuego en Gaza"},
            {"id": "2", "medio": "El Mundo", "titular": "Operacion militar en Gaza", "texto_analisis": "Defensa de Israel"}
        ]
    )
    analizado = analizador.analizar_suceso(suceso)
    assert analizado.indice_polarizacion >= 0.0, "El indice de polarizacion nunca debe ser negativo"
    assert "El País" in analizado.coordenadas_por_medio
    assert "El Mundo" in analizado.coordenadas_por_medio

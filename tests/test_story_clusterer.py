"""
Pruebas unitarias para el Agrupador Jerarquico y Restriccion de Entidades.
"""
import numpy as np
import pandas as pd
from src.features.story_clusterer import AgrupadorSucesos, SucesoCluster


def test_extraccion_entidades_omite_ubicuas():
    # Debe extraer "Zapatero" y "Yanes", pero omitir "El", "Juez", "Fiscalia", "Espana"
    titular = "El juez y la Fiscalia investigan las joyas de Zapatero tasadas por Yanes en Espana"
    entidades = AgrupadorSucesos.extraer_entidades_clave(titular)
    assert "Zapatero" in entidades
    assert "Yanes" in entidades
    assert "Fiscalia" not in entidades
    assert "Espana" not in entidades
    assert "Juez" not in entidades


def test_veto_entidades_disjuntas():
    agrupador = AgrupadorSucesos()
    # Dos titulares con palabras superficialmente similares pero protagonistas distintos
    titulares = [
        "El tribunal condena a Leire Diez por presunto fraude",
        "El tribunal condena a Llorca por irregularidades en el Mundial"
    ]
    # Simular embeddings con distancia coseno baja (< 0.35)
    embeddings = np.array([
        [1.0, 0.0, 0.0],
        [0.95, 0.05, 0.0]
    ])
    dist_mat = agrupador.calcular_matriz_distancia_restringida(embeddings, titulares)
    
    # Al tener entidades disjuntas ("Diez" vs "Llorca"), se debe imponer veto (D=1.0)
    assert dist_mat[0, 1] == 1.0
    assert dist_mat[1, 0] == 1.0


def test_estructurar_resultados():
    agrupador = AgrupadorSucesos(min_medios_distintos=2)
    df_mock = pd.DataFrame([
        {"id": "1", "medio": "El País", "titular": "Noticia 1", "texto_analisis": "T1"},
        {"id": "2", "medio": "El Mundo", "titular": "Noticia 2", "texto_analisis": "T2"},
        {"id": "3", "medio": "ABC", "titular": "Exclusiva 1", "texto_analisis": "T3"}
    ])
    # Clusters: 0 para las dos primeras (2 medios), 1 para la tercera (1 medio)
    etiquetas = np.array([0, 0, 1])
    res = agrupador.estructurar_resultados(df_mock, etiquetas)
    
    assert len(res.sucesos_contrastados) == 1
    assert len(res.puntos_ciegos) == 1
    assert res.sucesos_contrastados[0].num_noticias == 2
    assert set(res.sucesos_contrastados[0].medios_presentes) == {"El País", "El Mundo"}


def test_descarte_verbo_inicial_y_seleccion_medoide():
    # 1. Verificar descarte de verbos iniciales en mayuscula
    titular_verbo = "Detienen al cabecilla de la red corrupta en Sevilla"
    entidades = AgrupadorSucesos.extraer_entidades_clave(titular_verbo)
    assert "Detienen" not in entidades, "El verbo inicial no debe extraerse como entidad"
    assert "Sevilla" in entidades

    # 2. Verificar seleccion de medoide representativo cuando hay embeddings
    agrupador = AgrupadorSucesos(min_medios_distintos=2)
    df_grupo = pd.DataFrame([
        {"id": "1", "medio": "El País", "titular": "Extremo A muy sesgado", "texto_analisis": "A"},
        {"id": "2", "medio": "El Mundo", "titular": "Titular Central Neutro", "texto_analisis": "B"},
        {"id": "3", "medio": "ABC", "titular": "Extremo B muy sesgado", "texto_analisis": "C"}
    ])
    etiquetas = np.array([0, 0, 0])
    # Simular que el segundo titular esta justo en el centroide
    embs = np.array([
        [-1.0, 0.0],
        [0.0, 0.01],
        [1.0, 0.0]
    ])
    res = agrupador.estructurar_resultados(df_grupo, etiquetas, embeddings=embs)
    assert res.sucesos_contrastados[0].titulo_representativo == "Titular Central Neutro"


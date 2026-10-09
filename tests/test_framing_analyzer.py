"""
Pruebas unitarias para el Analizador de Encuadre y Polarizacion.
"""
import numpy as np
from src.models.framing_analyzer import AnalizadorEncuadre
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


def test_eje_carga_politica_y_salience():
    analizador = AnalizadorEncuadre()
    norm_p = np.linalg.norm(analizador.eje_carga_politica)
    assert np.isclose(norm_p, 1.0, atol=1e-5), "El eje de carga politica debe ser unitario"

    emb_politico = analizador.modelo.encode("justicia social y amnistia", normalize_embeddings=True)
    emb_neutro = analizador.modelo.encode("suceso y acontecimiento", normalize_embeddings=True)

    carga_pol = analizador.calcular_carga_framing(emb_politico)
    carga_neu = analizador.calcular_carga_framing(emb_neutro)

    assert carga_pol["carga_total"] > carga_neu["carga_total"], "El termino politico debe tener mayor carga total que el neutro"
    assert carga_pol["score_politicidad"] > carga_neu["score_politicidad"], "El termino politico debe tener mayor politicidad que 'suceso/acontecimiento'"


def test_noticia_factica_no_sobrepolarizada():
    """Verifica que una noticia procesal/administrativa no se proyecta a los extremos del mapa cartesiano."""
    analizador = AnalizadorEncuadre()
    suceso = SucesoCluster(
        cluster_id=42,
        titulo_representativo="El Tribunal Supremo da 48 horas a las partes para alegaciones procesales",
        num_noticias=2,
        medios_presentes=["El Mundo", "El Correo"],
        entidades_nucleares=["Tribunal Supremo"],
        noticias=[
            {
                "id": "1",
                "medio": "El Mundo",
                "titular": "El Tribunal Supremo da 48 horas a las partes para que presenten alegaciones antes de resolver el recurso",
                "entradilla": "Plazo formal fijado en el calendario judicial"
            },
            {
                "id": "2",
                "medio": "El Correo",
                "titular": "El Supremo pisa el acelerador para resolver los recursos tras la convocatoria",
                "entradilla": "Tramite ordinario de la sala de lo contencioso"
            }
        ]
    )
    analizado = analizador.analizar_suceso(suceso)
    # Al ser un tramite puramente factico/procesal, la polarizacion no debe dispararse artificialmente
    assert analizado.indice_polarizacion < 0.30, f"Polarizacion no debe ser extrema en noticia factica ({analizado.indice_polarizacion})"
    # El Mundo no debe quedar desnaturalizado en el cuadrante de izquierda extrema
    coord_mundo = analizado.coordenadas_por_medio["El Mundo"]
    assert coord_mundo[0] > -0.20, f"El Mundo no debe ser proyectado a la extrema izquierda en noticia judicial factica: {coord_mundo}"


def test_clasificacion_puntos_ciegos():
    """Verifica la logica Ground News de categorizacion de puntos ciegos por bloque ideologico."""
    from src.config import clasificar_punto_ciego

    # Solo medios de derecha -> Punto ciego de la izquierda
    res_izq_ciego = clasificar_punto_ciego(["El Mundo", "ABC", "La Razón"])
    assert res_izq_ciego["tipo"] == "Punto Ciego de la Izquierda"
    assert res_izq_ciego["es_ciego"] is True
    assert res_izq_ciego["pct_izq"] == 0
    assert res_izq_ciego["pct_der"] == 100

    # Solo medios de izquierda -> Punto ciego de la derecha
    res_der_ciego = clasificar_punto_ciego(["El País", "elDiario.es", "Público"])
    assert res_der_ciego["tipo"] == "Punto Ciego de la Derecha"
    assert res_der_ciego["es_ciego"] is True
    assert res_der_ciego["pct_izq"] == 100
    assert res_der_ciego["pct_der"] == 0

    # Cobertura en ambos lados -> Bipartidista
    res_bipart = clasificar_punto_ciego(["El País", "ABC"])
    assert res_bipart["tipo"] == "Cobertura Bipartidista"
    assert res_bipart["es_ciego"] is False


def test_transparencia_medios():
    """Verifica que el mapa de transparencia editorial identifique los grupos corporativos."""
    from src.config import obtener_transparencia_medio

    prisa = obtener_transparencia_medio("El País")
    assert prisa["grupo"] == "Grupo PRISA"

    vocento = obtener_transparencia_medio("ABC")
    assert vocento["grupo"] == "Grupo Vocento"

    unidad = obtener_transparencia_medio("El Mundo")
    assert "Unidad Editorial" in unidad["grupo"]

    socios = obtener_transparencia_medio("elDiario.es")
    assert "socios" in socios["propiedad"].lower() or "escolar" in socios["propiedad"].lower()


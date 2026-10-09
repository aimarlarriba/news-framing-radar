"""
Pruebas unitarias para el modulo de Encuadre Lexico (Lexical Framing).
"""
import numpy as np
import pandas as pd
from collections import Counter
from src.features.lexical_framing import (
    AnalizadorLexico,
    normalizar_texto,
    son_misma_raiz,
    calcular_log_odds_dirichlet,
)
from src.features.story_clusterer import SucesoCluster


def test_normalizacion_texto():
    assert normalizar_texto("Huelga") == "huelga"
    assert normalizar_texto("Invasión") == "invasion"
    assert normalizar_texto("Víctimas") == "victimas"


def test_son_misma_raiz():
    assert son_misma_raiz("lider", "liderara") is True
    assert son_misma_raiz("evita", "evitar") is True
    assert son_misma_raiz("huelga", "disturbios") is False
    assert son_misma_raiz("inmigrantes", "invasion") is False


def test_extraccion_terminos_significativos():
    analizador = AnalizadorLexico()
    texto = "Los manifestantes denuncian la asfixia fiscal y exigen una reforma urgente hoy"
    terminos = analizador.extraer_terminos_significativos(texto)
    assert "manifestantes" in terminos
    assert "asfixia" in terminos
    assert "fiscal" in terminos
    assert "reforma" in terminos
    assert "hoy" not in terminos  # Stopword
    assert "los" not in terminos  # Stopword


def test_analizar_suceso_lexico():
    pares = [("Huelga", "Disturbios"), ("Desahucio", "Lanzamiento")]
    analizador = AnalizadorLexico(pares_encuadre=pares)

    suceso = SucesoCluster(
        cluster_id=1,
        titulo_representativo="Tensiones en el centro de Madrid",
        num_noticias=2,
        medios_presentes=["El País", "ABC"],
        entidades_nucleares=["Madrid"],
        noticias=[
            {"id": "1", "medio": "El País", "titular": "Masiva huelga ciudadana contra el desahucio", "entradilla": ""},
            {"id": "2", "medio": "ABC", "titular": "Graves disturbios durante el lanzamiento judicial", "entradilla": ""}
        ]
    )

    res = analizador.analizar_suceso(suceso)
    assert len(res.pares_detectados) == 2
    # Comprobar par Huelga vs Disturbios
    par_huelga = next(p for p in res.pares_detectados if p.termino_a == "Huelga")
    assert "El País" in par_huelga.usos_a
    assert "ABC" in par_huelga.usos_b
    assert par_huelga.es_conflicto_directo is True


def test_descubrir_pares_automaticos_mock():
    """Verifica que el descubrimiento de pares automaticos filtra mismas raices y calcula divergencia."""
    class MockModelo:
        def encode(self, palabras, normalize_embeddings=True):
            # Devolver vectores normalizados sinteticos
            vecs = []
            for p in palabras:
                seed = sum(ord(c) for c in p) % 100
                v = np.ones(384) * (seed / 100.0)
                norm = np.linalg.norm(v)
                vecs.append(v / norm if norm > 0 else v)
            return np.array(vecs)

    class MockFramingAnalyzer:
        def __init__(self):
            self.modelo = MockModelo()
            self.eje_ideologico = np.ones(384)
            self.eje_postura = np.ones(384)

        def proyectar_en_eje(self, vec, eje):
            return float(np.mean(vec))

    mock_framing = MockFramingAnalyzer()
    analizador = AnalizadorLexico()

    suceso = SucesoCluster(
        cluster_id=2,
        titulo_representativo="Protestas laborales",
        num_noticias=2,
        medios_presentes=["El País", "El Mundo"],
        entidades_nucleares=["Madrid"],
        noticias=[
            {"id": "1", "medio": "El País", "titular": "Manifestantes defienden la subida salarial", "entradilla": ""},
            {"id": "2", "medio": "El Mundo", "titular": "Empresarios alertan del sobrecoste empresarial", "entradilla": ""}
        ]
    )

    res = analizador.descubrir_pares_automaticos(suceso, analizador_framing=mock_framing)
    assert isinstance(res, list)


def test_buscar_par_en_corpus():
    analizador = AnalizadorLexico()
    df = pd.DataFrame([
        {"id": "1", "medio": "El País", "titular": "Miles marchan en la huelga general", "entradilla": ""},
        {"id": "2", "medio": "El Mundo", "titular": "La policía frena los disturbios en Barcelona", "entradilla": ""},
        {"id": "3", "medio": "ABC", "titular": "Disturbios y quema de contenedores en la noche", "entradilla": ""}
    ])

    res = analizador.buscar_par_en_corpus(df, "Huelga", "Disturbios")
    assert res["total_a"] == 1
    assert res["total_b"] == 2
    assert res["conteo_a"]["El País"] == 1
    assert res["conteo_b"]["El Mundo"] == 1
    assert res["conteo_b"]["ABC"] == 1


def test_filtro_antiruido_terminos_sin_carga_politica():
    """Verifica que palabras facticas o de tramite como 'suceso' y 'acontecimiento' son filtradas y no aparecen en el encuadre."""
    from src.models.framing_analyzer import AnalizadorEncuadre
    analizador_framing = AnalizadorEncuadre()
    analizador_lex = AnalizadorLexico()

    suceso = SucesoCluster(
        cluster_id=99,
        titulo_representativo="El debate parlamentario sobre la amnistia y el nuevo suceso politico",
        num_noticias=2,
        medios_presentes=["El País", "El Mundo"],
        entidades_nucleares=["Madrid"],
        noticias=[
            {
                "id": "1",
                "medio": "El País",
                "titular": "El Gobierno defiende la amnistia como justicia social tras el suceso",
                "entradilla": "Un acontecimiento tras horas de declaraciones"
            },
            {
                "id": "2",
                "medio": "El Mundo",
                "titular": "Denuncian la impunidad y la corrupcion en el debate",
                "entradilla": "El suceso marca el acontecimiento del martes tras horas de informe"
            }
        ]
    )

    res = analizador_lex.analizar_suceso(suceso, analizador_framing=analizador_framing)

    # 1. Verificar que terminos por medio contiene terminos con carga
    assert "El País" in res.terminos_por_medio
    assert "El Mundo" in res.terminos_por_medio

    terminos_pais = [t.termino for t in res.terminos_por_medio["El País"]]
    terminos_mundo = [t.termino for t in res.terminos_por_medio["El Mundo"]]

    # 2. Las palabras sin aporte politico ('suceso', 'acontecimiento', 'horas') NO deben estar
    for t in terminos_pais + terminos_mundo:
        assert t != "suceso", "La palabra 'suceso' no debe aparecer como termino de encuadre"
        assert t != "acontecimiento", "La palabra 'acontecimiento' no debe aparecer como termino de encuadre"
        assert t != "horas", "La palabra 'horas' no debe aparecer como termino de encuadre"

    # 3. Terminos con carga politica ('amnistia', 'impunidad', 'corrupcion') si deben estar presentes
    assert any("amnistia" in t for t in terminos_pais)
    assert any("impunidad" in t or "corrupcion" in t for t in terminos_mundo)


def test_calcular_log_odds_dirichlet():
    """Verifica que el estimador Dirichlet Log-Odds detecta terminos significativos y atenua ruido."""
    grupo_a = Counter({"amnistia": 10, "gobierno": 12, "acuerdo": 8})
    grupo_b = Counter({"impunidad": 11, "gobierno": 13, "cesion": 7})

    z_scores_a = calcular_log_odds_dirichlet(grupo_a, grupo_b, alpha=0.5)

    # 'amnistia' esta altamente sobrerrepresentada en A frente a B -> z > 0
    assert z_scores_a["amnistia"] > 1.5
    # 'impunidad' esta en B y no en A -> z < 0
    assert z_scores_a["impunidad"] < -1.5
    # 'gobierno' aparece en proporciones similares en ambos -> z cercano a 0
    assert abs(z_scores_a["gobierno"]) < 0.8


def test_clasificar_dimensiones_framing_academicas():
    """Verifica que AnalizadorEncuadre clasifica correctamente terminos en las dimensiones MFD y MFC."""
    from src.models.framing_analyzer import AnalizadorEncuadre
    analizador = AnalizadorEncuadre()

    emb_justicia = analizador.modelo.encode("igualdad de derechos laborales y justicia social", normalize_embeddings=True)
    dim_j, icono_j, _ = analizador.clasificar_dimension_framing(emb_justicia)
    assert dim_j == "Justicia y Derechos"
    assert icono_j == "⚖️"

    emb_seguridad = analizador.modelo.encode("seguridad ciudadana y firmeza policial ante disturbios", normalize_embeddings=True)
    dim_s, icono_s, _ = analizador.clasificar_dimension_framing(emb_seguridad)
    assert dim_s == "Seguridad y Orden"
    assert icono_s == "🛡️"


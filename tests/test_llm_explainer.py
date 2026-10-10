"""
Pruebas unitarias para el modulo ExplicadorLLM (integracion opcional con Gemini API).
"""
import unittest
from unittest.mock import MagicMock, patch
from src.models.llm_explainer import ExplicadorLLM


class TestExplicadorLLM(unittest.TestCase):

    def test_disponibilidad_sin_api_key(self):
        """Verifica que sin API key o con clave corta no este disponible."""
        expl = ExplicadorLLM(api_key="")
        self.assertFalse(expl.esta_disponible)
        res = expl.sintetizar_dualidad(
            cluster_id=1,
            titulo_suceso="Prueba",
            enfoques_por_bloque={},
            noticias=[]
        )
        self.assertIsNone(res)

    def test_disponibilidad_con_api_key(self):
        """Verifica que reconozca una API key valida."""
        expl = ExplicadorLLM(api_key="AIzaSyDummyKeyForTestingPurposes123")
        self.assertTrue(expl.esta_disponible)

    @patch("httpx.Client.post")
    def test_sintesis_exitosa_y_cache(self, mock_post):
        """Verifica llamada exitosa a Gemini API y almacenamiento en cache."""
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "El bloque progresista prioriza la defensa de derechos mientras el bloque conservador enfatiza el orden procesal."}
                        ]
                    }
                }
            ]
        }
        mock_post.return_value = mock_resp

        expl = ExplicadorLLM(api_key="AIzaSyDummyKeyForTestingPurposes123")
        res1 = expl.sintetizar_dualidad(
            cluster_id=42,
            titulo_suceso="Aprobacion de ley",
            enfoques_por_bloque={},
            noticias=[{"medio": "El Pais", "titular": "Noticia 1"}]
        )
        self.assertIsNotNone(res1)
        self.assertIn("bloque progresista", res1)
        self.assertEqual(mock_post.call_count, 1)

        # La segunda llamada debe resolverse desde la cache en memoria sin llamar de nuevo a HTTP
        res2 = expl.sintetizar_dualidad(
            cluster_id=42,
            titulo_suceso="Aprobacion de ley",
            enfoques_por_bloque={},
            noticias=[]
        )
        self.assertEqual(res1, res2)
        self.assertEqual(mock_post.call_count, 1)

    @patch("httpx.Client.post")
    def test_fallback_gracioso_ante_error(self, mock_post):
        """Verifica que ante fallo de red o HTTP 500 no levante excepcion sino devuelva None."""
        mock_resp = MagicMock()
        mock_resp.status_code = 500
        mock_resp.text = "Internal Server Error"
        mock_post.return_value = mock_resp

        expl = ExplicadorLLM(api_key="AIzaSyDummyKeyForTestingPurposes123")
        res = expl.sintetizar_dualidad(
            cluster_id=99,
            titulo_suceso="Acontecimiento con error",
            enfoques_por_bloque={},
            noticias=[]
        )
        self.assertIsNone(res)

    def test_sintesis_heuristica_local(self):
        """Verifica que la sintesis heuristica genere explicaciones validas sin red."""
        expl = ExplicadorLLM(api_key="")
        mock_enf_izq = MagicMock(dimension_dominante="Derechos y reformas", terminos_clave=["vivienda", "alquiler"])
        mock_enf_der = MagicMock(dimension_dominante="Propiedad y mercado", terminos_clave=["okupación", "seguridad"])
        texto = expl.generar_sintesis_heuristica(
            titulo_suceso="Debate sobre la ley de vivienda",
            enfoques_por_bloque={"Izquierda": mock_enf_izq, "Derecha": mock_enf_der}
        )
        self.assertIn("bloque progresista", texto)
        self.assertIn("Derechos y reformas", texto)
        self.assertIn("bloque conservador", texto)
        self.assertIn("Propiedad y mercado", texto)

    @patch("httpx.Client.post")
    def test_fallback_cuota_429(self, mock_post):
        """Verifica que un error 429 active fallback heuristico sin romper el flujo."""
        mock_resp = MagicMock()
        mock_resp.status_code = 429
        mock_resp.json.return_value = {"error": {"message": "Resource exhausted"}}
        mock_post.return_value = mock_resp

        expl = ExplicadorLLM(api_key="AIzaSyDummyKeyForTestingPurposes123")
        analisis = expl.obtener_analisis_discursivo(
            cluster_id=123,
            titulo_suceso="Caso judicial relevante",
            enfoques_por_bloque={},
            noticias=[]
        )
        self.assertEqual(analisis["fuente"], "algoritmica")
        self.assertIsNotNone(analisis["texto"])
        self.assertTrue(expl.cuota_agotada)

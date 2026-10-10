"""
src/models/llm_explainer.py
Modulo opcional de sintesis y explicacion de dualidad de encuadre editorial mediante Google Gemini API.

Permite generar una sintesis periodistica concisa en lenguaje natural
comparando los marcos narrativos de los bloques progresista, conservador y moderado.
Disenado con arquitectura resiliente (fallback transparente si no hay API key o no hay red).
"""

import os
from typing import Any, Dict, List, Optional
import httpx

from src.config import GEMINI_API_KEY, GEMINI_MODEL_NAME


class ExplicadorLLM:
    def __init__(self, api_key: Optional[str] = None, modelo: Optional[str] = None):
        """
        Inicializa el cliente ligero REST para Gemini.
        Prioriza la clave suministrada, luego la variable de entorno GEMINI_API_KEY o GOOGLE_API_KEY.
        """
        self.api_key = (
            api_key
            or os.getenv("GEMINI_API_KEY")
            or os.getenv("GOOGLE_API_KEY")
            or GEMINI_API_KEY
            or ""
        ).strip()
        self.modelo = (modelo or GEMINI_MODEL_NAME or "gemini-2.5-flash").replace("models/", "")
        self._cache_sintesis: Dict[int, str] = {}
        self.ultimo_error: Optional[str] = None

    @property
    def esta_disponible(self) -> bool:
        """Devuelve True si existe una clave de API configurada."""
        return bool(self.api_key and len(self.api_key) > 10)

    def _obtener_modelos_candidatos(self) -> List[str]:
        """
        Consulta la API de Google para descubrir los modelos activos para la clave de API,
        filtrando los obsoletos y priorizando 'flash'.
        """
        candidatos_detectados: List[str] = []
        try:
            url = f"https://generativelanguage.googleapis.com/v1beta/models?key={self.api_key}"
            with httpx.Client(timeout=4.0) as client:
                resp = client.get(url)
                if resp.status_code == 200:
                    modelos_api = resp.json().get("models", [])
                    flash_mods: List[str] = []
                    otros_mods: List[str] = []
                    for m in modelos_api:
                        m_name = m.get("name", "").replace("models/", "")
                        methods = m.get("supportedGenerationMethods", [])
                        if "generateContent" in methods:
                            if "flash" in m_name.lower():
                                flash_mods.append(m_name)
                            else:
                                otros_mods.append(m_name)
                    flash_mods.sort(reverse=True)
                    candidatos_detectados = flash_mods + otros_mods
        except Exception:
            pass

        contingencia = ["gemini-2.5-flash", "gemini-1.5-flash", "gemini-2.5-pro", "gemini-1.5-pro"]
        
        lista_final: List[str] = []
        if self.modelo and "2.0" not in self.modelo:
            lista_final.append(self.modelo)

        for m in candidatos_detectados:
            if m not in lista_final and "2.0" not in m:
                lista_final.append(m)

        for m in contingencia:
            if m not in lista_final:
                lista_final.append(m)

        return lista_final

    def sintetizar_dualidad(
        self,
        cluster_id: int,
        titulo_suceso: str,
        enfoques_por_bloque: Dict[str, Any],
        noticias: List[Dict[str, Any]],
        timeout_segundos: float = 15.0
    ) -> Optional[str]:
        """
        Genera una sintesis de 2-3 frases explicando el choque de encuadres entre los bloques editoriales.
        Devuelve el texto generado o None en caso de error/ausencia de API key.
        """
        self.ultimo_error = None
        if not self.esta_disponible:
            self.ultimo_error = "API Key no configurada o demasiado corta."
            return None

        # Comprobar cache en memoria
        if cluster_id in self._cache_sintesis:
            return self._cache_sintesis[cluster_id]

        # Resumir los datos para el prompt
        bloques_desc = []
        for b_nom, enf in enfoques_por_bloque.items():
            terminos_str = ", ".join(f"«{t}»" for t in getattr(enf, "terminos_clave", [])[:4])
            dim = getattr(enf, "dimension_dominante", "")
            bloques_desc.append(f"- Bloque {b_nom}: marco dominante '{dim}', términos distintivos: {terminos_str}")

        titulares_muestra = []
        for n in noticias[:5]:
            medio = n.get("medio", "")
            tit = n.get("titular", "")
            titulares_muestra.append(f"- [{medio}]: \"{tit}\"")

        bloques_texto = "\n".join(bloques_desc) or "No especificado"
        titulares_texto = "\n".join(titulares_muestra) or "No especificado"

        prompt = (
            "Eres un analista experto en periodismo comparado y análisis de encuadre (framing).\n"
            f"Acontecimiento cubierto: \"{titulo_suceso}\"\n\n"
            f"Enfoques detectados por bloque editorial:\n{bloques_texto}\n\n"
            f"Titulares de muestra:\n{titulares_texto}\n\n"
            "Instrucción:\n"
            "Escribe una síntesis concisa de máximo 2 o 3 frases (máximo 50 palabras) que explique "
            "con rigor analítico y neutralidad la dualidad o divergencia de encuadre entre los bloques editoriales "
            "(qué ángulo o perspectiva prioriza cada uno y qué enfatizan o minimizan). "
            "Ve directo al grano sin introducciones como 'En este acontecimiento'."
        )

        modelos_a_probar = self._obtener_modelos_candidatos()

        payload = {
            "contents": [
                {
                    "parts": [{"text": prompt}]
                }
            ],
            "generationConfig": {
                "temperature": 0.2,
                "maxOutputTokens": 200
            }
        }

        ultimo_err_404 = None
        for mod in modelos_a_probar:
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{mod}:generateContent?key={self.api_key}"
            try:
                with httpx.Client(timeout=timeout_segundos) as client:
                    resp = client.post(url, json=payload)
                    if resp.status_code == 200:
                        data = resp.json()
                        candidatos = data.get("candidates", [])
                        if candidatos:
                            partes = candidatos[0].get("content", {}).get("parts", [])
                            if partes and "text" in partes[0]:
                                texto_resultado = partes[0]["text"].strip()
                                self._cache_sintesis[cluster_id] = texto_resultado
                                self.ultimo_error = None
                                self.modelo = mod
                                return texto_resultado
                            finish_r = candidatos[0].get("finishReason", "sin texto")
                            self.ultimo_error = f"Respuesta de Gemini sin texto ({finish_r})"
                        else:
                            self.ultimo_error = "Gemini no devolvió candidatos de respuesta."
                    elif resp.status_code == 404:
                        try:
                            ultimo_err_404 = resp.json().get("error", {}).get("message", resp.text)
                        except Exception:
                            ultimo_err_404 = resp.text
                    elif resp.status_code == 429:
                        self.cuota_agotada = True
                        self.ultimo_error = (
                            "Límite de cuota gratuita alcanzado en Gemini API (429). "
                            "Se ha activado automáticamente la síntesis analítica algorítmica explicable."
                        )
                        break
                    else:
                        try:
                            msg = resp.json().get("error", {}).get("message", resp.text)
                        except Exception:
                            msg = resp.text
                        self.ultimo_error = f"Gemini API error ({resp.status_code}): {msg}"
                        break
            except Exception as e:
                self.ultimo_error = f"Error de red/conexión ({type(e).__name__}): {str(e)}"
                break

        if not self.ultimo_error and ultimo_err_404:
            self.ultimo_error = f"Gemini API error (404): {ultimo_err_404}"

        return None

    def generar_sintesis_heuristica(
        self,
        titulo_suceso: str,
        enfoques_por_bloque: Dict[str, Any],
        noticias: Optional[List[Dict[str, Any]]] = None,
        dilemas_directos: Optional[List[Any]] = None
    ) -> str:
        """
        Genera una síntesis analítica rigurosa y explicable basada en los marcos léxicos
        y dimensiones dominantes extraídas por el pipeline sin requerir conexión a internet ni API keys.
        """
        enf_izq = enfoques_por_bloque.get("Izquierda")
        enf_der = enfoques_por_bloque.get("Derecha")
        enf_cen = enfoques_por_bloque.get("Centro")

        frases: List[str] = []

        # 1. Choque entre bloques principales si ambos están presentes
        if enf_izq and enf_der:
            dim_izq = getattr(enf_izq, "dimension_dominante", "Derechos y reforma")
            terms_izq = [f"«{t}»" for t in getattr(enf_izq, "terminos_clave", [])[:3]]
            str_izq = f" ({', '.join(terms_izq)})" if terms_izq else ""

            dim_der = getattr(enf_der, "dimension_dominante", "Seguridad e institucional")
            terms_der = [f"«{t}»" for t in getattr(enf_der, "terminos_clave", [])[:3]]
            str_der = f" ({', '.join(terms_der)})" if terms_der else ""

            frases.append(
                f"El bloque progresista orienta el encuadre prioritariamente hacia la dimensión de **{dim_izq}**{str_izq}, "
                f"mientras que el bloque conservador pivota en torno a **{dim_der}**{str_der}."
            )
        elif enf_izq:
            dim_izq = getattr(enf_izq, "dimension_dominante", "Social y derechos")
            terms_izq = [f"«{t}»" for t in getattr(enf_izq, "terminos_clave", [])[:3]]
            str_izq = f" mediante términos como {', '.join(terms_izq)}" if terms_izq else ""
            frases.append(
                f"Cobertura liderada predominantemente por cabeceras de izquierda, articulando el relato sobre **{dim_izq}**{str_izq}."
            )
        elif enf_der:
            dim_der = getattr(enf_der, "dimension_dominante", "Orden y fiscalización")
            terms_der = [f"«{t}»" for t in getattr(enf_der, "terminos_clave", [])[:3]]
            str_der = f" mediante términos como {', '.join(terms_der)}" if terms_der else ""
            frases.append(
                f"Cobertura impulsada de manera unilateral por el bloque conservador, focalizada en **{dim_der}**{str_der}."
            )
        elif enf_cen:
            dim_cen = getattr(enf_cen, "dimension_dominante", "Institucional")
            frases.append(
                f"Cobertura de prisma moderado o regional centrada en la dimensión **{dim_cen}**."
            )

        # 2. Contraste léxico si existen dilemas directos
        if dilemas_directos:
            dil = dilemas_directos[0]
            term_a = getattr(dil, "termino_a", "")
            term_b = getattr(dil, "termino_b", "")
            if term_a and term_b:
                frases.append(
                    f"La disputa conceptual central confronta el uso de «{term_a}» frente al marco de «{term_b}»."
                )

        if not frases:
            frases.append(
                f"Los medios analizados presentan una cobertura distribuida del acontecimiento con matices de enfoque en los titulares destacados."
            )

        return " ".join(frases)

    def obtener_analisis_discursivo(
        self,
        cluster_id: int,
        titulo_suceso: str,
        enfoques_por_bloque: Dict[str, Any],
        noticias: Optional[List[Dict[str, Any]]] = None,
        dilemas_directos: Optional[List[Any]] = None,
        forzar_ia: bool = False
    ) -> Dict[str, Any]:
        """
        Punto de entrada unificado: intenta síntesis con Gemini si la cuota lo permite,
        y provee fallback heurístico transparente si no hay API key o si se supera la cuota (429).
        """
        noticias_list = noticias or []
        # Si ya está en cache de Gemini
        if cluster_id in self._cache_sintesis:
            return {
                "texto": self._cache_sintesis[cluster_id],
                "fuente": "gemini",
                "modelo": self.modelo,
                "error": None
            }

        # Si hay API key y no se ha agotado la cuota previamente (o se fuerza reintento)
        if self.esta_disponible and (not getattr(self, "cuota_agotada", False) or forzar_ia):
            texto_gemini = self.sintetizar_dualidad(
                cluster_id=cluster_id,
                titulo_suceso=titulo_suceso,
                enfoques_por_bloque=enfoques_por_bloque,
                noticias=noticias_list
            )
            if texto_gemini:
                return {
                    "texto": texto_gemini,
                    "fuente": "gemini",
                    "modelo": self.modelo,
                    "error": None
                }

        # Fallback algorítmico heurístico inmediato y garantizado
        sintesis_auto = self.generar_sintesis_heuristica(
            titulo_suceso=titulo_suceso,
            enfoques_por_bloque=enfoques_por_bloque,
            noticias=noticias_list,
            dilemas_directos=dilemas_directos
        )
        return {
            "texto": sintesis_auto,
            "fuente": "algoritmica",
            "modelo": "Heurística & NLP Local",
            "error": self.ultimo_error
        }


"""
src/data/rss_collector.py
Modulo de Ingesta y Limpieza de Datos (Data Engineering):
Recolecta en tiempo real las noticias publicadas en los canales RSS de las principales
cabeceras de prensa espanola, con soporte para:
  - Deduplicacion incremental automatica mediante hash criptografico (SHA-256 de URL).
  - Deteccion y etiquetado de teletipos de agencia sindicados (EFE, Europa Press, Servimedia).
  - Almacenamiento dual columnar optimizado (.parquet) y de consulta (.csv).
"""

import hashlib
import os
import re
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Dict, List, Optional, Set, Tuple

import feedparser
import pandas as pd
import requests
from bs4 import BeautifulSoup


@dataclass
class Noticia:
    id: str
    medio: str
    titular: str
    entradilla: str
    texto_analisis: str
    enlace: str
    fecha_publicacion: str
    seccion: str
    es_agencia: bool
    agencia_detectada: Optional[str]
    fecha_captura: str


class ColectorRSS:
    FEEDS_PREDETERMINADOS = {
        "El País": {
            "url": "https://feeds.elpais.com/mrss-s/pages/ep/site/elpais.com/section/espana/portada",
            "seccion": "España / Política"
        },
        "El Mundo": {
            "url": "https://e00-elmundo.uecdn.es/elmundo/rss/espana.xml",
            "seccion": "España"
        },
        "ABC": {
            "url": "https://www.abc.es/rss/2.0/espana/",
            "seccion": "España"
        },
        "elDiario.es": {
            "url": "https://www.eldiario.es/rss/politica/",
            "seccion": "Política"
        }
    }

    HEADERS = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    }

    PATRON_AGENCIAS = re.compile(
        r"(?:^|\b)(?:[-(/\[]|\s)*(EFE|EUROPA\s+PRESS|EP|SERVIMEDIA|REUTERS|AGENCIA\s+EFE)(?:[-)/\]]|\s|:|$)",
        re.IGNORECASE
    )

    def __init__(self, feeds: Optional[Dict[str, Dict[str, str]]] = None):
        self.feeds = feeds or self.FEEDS_PREDETERMINADOS

    @staticmethod
    def generar_id(enlace: str, titular: str) -> str:
        """Genera un hash SHA-256 unico de 16 caracteres para identificar la noticia."""
        cadena = enlace.strip() if enlace else titular.strip()
        return hashlib.sha256(cadena.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def limpiar_texto(html_o_texto: str) -> str:
        """Elimina etiquetas HTML residuales, enlaces de cola y espacios extra."""
        if not html_o_texto:
            return ""
        texto = BeautifulSoup(html_o_texto, "html.parser").get_text(separator=" ", strip=True)
        # Limpiar coletillas habituales de los feeds
        texto = re.sub(r"\bLeer(?:\s+m[aá]s)?$", "", texto, flags=re.IGNORECASE).strip()
        texto = re.sub(r"\s+", " ", texto).strip()
        return texto

    def detectar_agencia(self, titular: str, entradilla: str) -> Tuple[bool, Optional[str]]:
        """
        Detecta si una noticia procede de un teletipo de agencia de noticias
        (EFE, Europa Press, etc.) para evitar atribuir sesgo propio a contenido sindicado.
        """
        # Comprobar entradilla (donde suelen poner la firma de cabecera) y titular
        coincidencia = self.PATRON_AGENCIAS.search(entradilla[:120]) or self.PATRON_AGENCIAS.search(titular)
        if coincidencia:
            nombre = coincidencia.group(1).upper()
            if nombre in ("EP", "EUROPA PRESS"):
                nombre = "Europa Press"
            elif nombre in ("EFE", "AGENCIA EFE"):
                nombre = "EFE"
            elif nombre == "SERVIMEDIA":
                nombre = "Servimedia"
            return True, nombre
        return False, None

    def recolectar_medio(self, medio: str, config: Dict[str, str]) -> List[Noticia]:
        """Descarga y procesa las noticias de un canal RSS individual."""
        url = config["url"]
        seccion = config.get("seccion", "General")
        noticias_medio: List[Noticia] = []

        try:
            respuesta = requests.get(url, headers=self.HEADERS, timeout=12)
            if respuesta.status_code != 200:
                print(f"[!] {medio:<12}: Error HTTP {respuesta.status_code}")
                return []

            feed = feedparser.parse(respuesta.content)
            ahora_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            for entrada in feed.entries:
                titular = self.limpiar_texto(getattr(entrada, "title", ""))
                resumen_raw = getattr(entrada, "summary", "") or getattr(entrada, "description", "")
                entradilla = self.limpiar_texto(resumen_raw)
                enlace = getattr(entrada, "link", "")
                fecha_pub = getattr(entrada, "published", "") or getattr(entrada, "updated", "")

                if not titular:
                    continue

                noticia_id = self.generar_id(enlace, titular)
                es_agencia, agencia = self.detectar_agencia(titular, entradilla)

                # Texto optimizado para embeddings semanticos (SBERT)
                if entradilla:
                    texto_analisis = f"{titular}. {entradilla}"
                else:
                    texto_analisis = titular

                noticias_medio.append(Noticia(
                    id=noticia_id,
                    medio=medio,
                    titular=titular,
                    entradilla=entradilla,
                    texto_analisis=texto_analisis,
                    enlace=enlace,
                    fecha_publicacion=fecha_pub,
                    seccion=seccion,
                    es_agencia=es_agencia,
                    agencia_detectada=agencia,
                    fecha_captura=ahora_iso
                ))

            num_agencias = sum(1 for n in noticias_medio if n.es_agencia)
            print(f"[OK] {medio:<12}: {len(noticias_medio):>2} noticias capturadas ({num_agencias} de agencia).")
        except Exception as e:
            print(f"[ERROR] {medio:<12}: Error al recolectar - {e}")

        return noticias_medio

    def recolectar_todas(self) -> List[Noticia]:
        """Recolecta noticias de todas las cabeceras configuradas."""
        todas: List[Noticia] = []
        print("\n=======================================================")
        print("   RECOLECTOR RSS INCREMENTAL - PRENSA ESPAÑOLA")
        print("=======================================================")
        for medio, conf in self.feeds.items():
            noticias = self.recolectar_medio(medio, conf)
            todas.extend(noticias)
        print("-" * 55)
        print(f"Total capturado en esta pasada: {len(todas)} noticias.")
        return todas

    def guardar_incremental(
        self,
        noticias: List[Noticia],
        ruta_base: str = "data/processed/noticias"
    ) -> pd.DataFrame:
        """
        Guarda las noticias de forma incremental (sin duplicados):
        - Lee el historico existente si ya fue creado.
        - Descarta las que ya tengan el mismo ID.
        - Concatena las nuevas y guarda en .parquet y .csv.
        """
        ruta_parquet = f"{ruta_base}.parquet"
        ruta_csv = f"{ruta_base}.csv"
        os.makedirs(os.path.dirname(ruta_base), exist_ok=True)

        df_nuevas = pd.DataFrame([asdict(n) for n in noticias])

        if os.path.exists(ruta_parquet):
            try:
                df_existente = pd.read_parquet(ruta_parquet)
                ids_existentes: Set[str] = set(df_existente["id"])
                # Filtrar solo aquellas cuyo id no este en la base de datos
                df_a_insertar = df_nuevas[~df_nuevas["id"].isin(ids_existentes)]
                duplicadas = len(df_nuevas) - len(df_a_insertar)
                
                if len(df_a_insertar) > 0:
                    df_final = pd.concat([df_existente, df_a_insertar], ignore_index=True)
                    print(f"[INCREMENTAL] {len(df_a_insertar)} noticias NUEVAS añadidas ({duplicadas} ya existían).")
                else:
                    df_final = df_existente
                    print(f"[INCREMENTAL] 0 noticias nuevas. Todas las {len(df_nuevas)} ya estaban registradas.")
            except Exception as e:
                print(f"[!] Error leyendo parquet existente ({e}), sobrescribiendo...")
                df_final = df_nuevas
        else:
            df_final = df_nuevas
            print(f"[CREACIÓN] Base de datos inicial creada con {len(df_final)} noticias.")

        # Guardar en formato columnar optimizado (Parquet) y CSV para inspeccion
        df_final.to_parquet(ruta_parquet, index=False, engine="pyarrow")
        df_final.to_csv(ruta_csv, index=False, encoding="utf-8")
        print(f"[OK] Persistencia completa:")
        print(f"     • Parquet: {ruta_parquet} ({len(df_final)} filas totales)")
        print(f"     • CSV:     {ruta_csv}")
        return df_final


def main():
    colector = ColectorRSS()
    noticias = colector.recolectar_todas()
    if noticias:
        df = colector.guardar_incremental(noticias, ruta_base="data/processed/noticias")
        
        # Resumen de cabeceras y agencias
        print("\n--- RESUMEN DE LA BASE DE DATOS ---")
        print(df.groupby(["medio", "es_agencia"]).size().unstack(fill_value=0).rename(
            columns={False: "Editoriales Propias", True: "Teletipos de Agencia"}
        ))


if __name__ == "__main__":
    main()

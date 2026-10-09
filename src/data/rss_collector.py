"""
src/data/rss_collector.py
Modulo de Ingestion de Datos: Colector RSS de Prensa Digital Espanola.

Caracteristicas:
- Cobertura integral de 13 cabeceras digitales lideres en Espana
- Deteccion automatica de cables de agencias de noticias (EFE, Europa Press, etc.)
- Deduplicacion incremental basada en hashes SHA-256 de URLs/titulares
- Exportacion dual sincronizada (.parquet y .csv) sin duplicados
- Configuracion centralizada en src.config
"""

from dataclasses import asdict, dataclass
from datetime import datetime
import hashlib
from pathlib import Path
import re
import sys
from typing import Dict, List, Optional, Set, Tuple

# Permitir ejecucion directa como script y como paquete modular
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bs4 import BeautifulSoup
import feedparser
import pandas as pd
import requests

from src.config import (
    FEEDS_CONFIG,
    NOTICIAS_CSV,
    NOTICIAS_PARQUET,
    USER_AGENT,
)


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
    FEEDS_PREDETERMINADOS = FEEDS_CONFIG

    HEADERS = {
        "User-Agent": USER_AGENT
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
        texto = re.sub(r"\bLeer(?:\s+m[aá]s)?$", "", texto, flags=re.IGNORECASE).strip()
        texto = re.sub(r"\s+", " ", texto).strip()
        return texto

    def detectar_agencia(self, titular: str, entradilla: str) -> Tuple[bool, Optional[str]]:
        """
        Detecta si una noticia procede de un teletipo de agencia de noticias
        (EFE, Europa Press, etc.) para evitar atribuir sesgo propio a contenido sindicado.
        """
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
            try:
                respuesta = requests.get(url, headers=self.HEADERS, timeout=12)
            except (requests.exceptions.SSLError, requests.exceptions.ConnectionError, Exception):
                respuesta = requests.get(url, headers=self.HEADERS, timeout=12, verify=False)
            if respuesta.status_code != 200:
                print(f"[!] {medio:<12}: Error HTTP {respuesta.status_code}")
                return []

            feed = feedparser.parse(respuesta.content)
            ahora_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            if len(feed.entries) > 0:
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
            else:
                # Extraccion de respaldo para portadas HTML sin RSS nativo (ej. Publico)
                soup = BeautifulSoup(respuesta.content, "html.parser")
                article_tags = soup.find_all("article")
                for a in article_tags:
                    h = a.find(["h2", "h3", "h1"])
                    if not h:
                        continue
                    titular = self.limpiar_texto(h.get_text(separator=" ", strip=True))
                    if not titular or len(titular) < 10:
                        continue
                    link = a.find("a", href=True)
                    enlace = link["href"] if link else ""
                    if enlace.startswith("/"):
                        parsed_base = "/".join(url.split("/")[:3])
                        enlace = parsed_base + enlace
                    desc_tag = a.find("p")
                    entradilla = self.limpiar_texto(desc_tag.get_text(strip=True)) if desc_tag else ""

                    noticia_id = self.generar_id(enlace, titular)
                    es_agencia, agencia = self.detectar_agencia(titular, entradilla)
                    texto_analisis = f"{titular}. {entradilla}" if entradilla else titular

                    noticias_medio.append(Noticia(
                        id=noticia_id,
                        medio=medio,
                        titular=titular,
                        entradilla=entradilla,
                        texto_analisis=texto_analisis,
                        enlace=enlace,
                        fecha_publicacion=ahora_iso,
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
        print("   RECOLECTOR RSS INCREMENTAL - PRENSA ESPANOLA")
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
        ruta_parquet: Optional[Path] = None,
        ruta_csv: Optional[Path] = None
    ) -> pd.DataFrame:
        """
        Guarda las noticias de forma incremental (sin duplicados):
        - Lee el historico existente si ya fue creado.
        - Descarta las que ya tengan el mismo ID.
        - Concatena las nuevas y guarda en .parquet y .csv.
        """
        p_parquet = Path(ruta_parquet) if ruta_parquet else NOTICIAS_PARQUET
        p_csv = Path(ruta_csv) if ruta_csv else NOTICIAS_CSV
        p_parquet.parent.mkdir(parents=True, exist_ok=True)

        df_nuevas = pd.DataFrame([asdict(n) for n in noticias])

        if p_parquet.exists():
            try:
                df_existente = pd.read_parquet(p_parquet)
                ids_existentes: Set[str] = set(df_existente["id"])
                df_a_insertar = df_nuevas[~df_nuevas["id"].isin(ids_existentes)]
                duplicadas = len(df_nuevas) - len(df_a_insertar)
                
                if len(df_a_insertar) > 0:
                    df_final = pd.concat([df_existente, df_a_insertar], ignore_index=True)
                    print(f"[INCREMENTAL] {len(df_a_insertar)} noticias NUEVAS anadidas ({duplicadas} ya existian).")
                else:
                    df_final = df_existente
                    print(f"[INCREMENTAL] 0 noticias nuevas. Todas las {len(df_nuevas)} ya estaban registradas.")
            except Exception as e:
                print(f"[!] Error leyendo parquet existente ({e}), sobrescribiendo...")
                df_final = df_nuevas
        else:
            df_final = df_nuevas
            print(f"[CREACION] Base de datos inicial creada con {len(df_final)} noticias.")

        df_final.to_parquet(p_parquet, index=False, engine="pyarrow")
        df_final.to_csv(p_csv, index=False, encoding="utf-8")
        print(f"[OK] Persistencia completa:")
        print(f"       Parquet: {p_parquet} ({len(df_final)} filas totales)")
        print(f"       CSV:     {p_csv}")
        return df_final


def main():
    colector = ColectorRSS()
    noticias = colector.recolectar_todas()
    if noticias:
        df = colector.guardar_incremental(noticias)
        print("\n--- RESUMEN DE LA BASE DE DATOS ---")
        print(df.groupby(["medio", "es_agencia"]).size().unstack(fill_value=0).rename(
            columns={False: "Editoriales Propias", True: "Teletipos de Agencia"}
        ))


if __name__ == "__main__":
    main()

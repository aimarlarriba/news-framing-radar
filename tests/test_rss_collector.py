"""
Pruebas unitarias para el Colector RSS y deduplicacion criptografica.
"""
from src.data.rss_collector import ColectorRSS


def test_generar_id_consistente():
    colector = ColectorRSS()
    id1 = colector.generar_id("Titular de Prueba", "El País")
    id2 = colector.generar_id("Titular de Prueba", "El País")
    id3 = colector.generar_id("Otro Titular", "El País")

    assert id1 == id2, "El hash SHA-256 debe ser determinista para el mismo titular y medio"
    assert id1 != id3, "Diferentes titulares deben generar hashes distintos"
    assert len(id1) == 16, "El hash SHA-256 truncado debe tener 16 caracteres hexadecimales"


def test_limpiar_texto_html():
    colector = ColectorRSS()
    sucio = "<p>Texto con <b>HTML</b> &amp; espacios   extra.</p>"
    limpio = colector.limpiar_texto(sucio)
    assert "<" not in limpio
    assert ">" not in limpio
    assert "Texto con HTML & espacios extra." == limpio


def test_detectar_agencia():
    colector = ColectorRSS()
    es_agencia, agencia = colector.detectar_agencia("Madrid (EFE). El tribunal...", "Texto de entradilla")
    assert es_agencia is True
    assert agencia == "EFE"

    es_agencia2, agencia2 = colector.detectar_agencia("Titular normal", "EUROPA PRESS - Bruselas...")
    assert es_agencia2 is True
    assert agencia2 == "Europa Press"

    es_agencia3, agencia3 = colector.detectar_agencia("Cronica de investigacion propia.", "Texto de redaccion.")
    assert es_agencia3 is False
    assert agencia3 is None


def test_limpiar_url_tracking_y_normalizar_fecha():
    colector = ColectorRSS()
    url_con_tracking = "https://www.elmundo.es/espana/noticia.html?utm_source=rss&utm_medium=feed&ref=portada#comentarios"
    url_limpia = colector.limpiar_url(url_con_tracking)
    assert "utm_source" not in url_limpia
    assert "utm_medium" not in url_limpia
    assert "ref" not in url_limpia
    assert "#comentarios" not in url_limpia
    assert url_limpia == "https://www.elmundo.es/espana/noticia.html"

    # Fecha RFC 822 o ISO normalizada a 'YYYY-MM-DD HH:MM:SS'
    fecha_rfc = "Fri, 09 Oct 2026 10:15:30 +0200"
    fecha_norm = colector.normalizar_fecha(fecha_rfc)
    assert fecha_norm == "2026-10-09 10:15:30"


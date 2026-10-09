"""
Pruebas de integracion para la API REST de FastAPI.
"""
from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["proyecto"] == "News Framing Radar"
    assert "version" in data


def test_health_endpoint():
    response = client.get("/api/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "total_noticias" in data


def test_comparar_lexico_endpoint():
    response = client.get("/api/lexico/comparar?termino_a=Huelga&termino_b=Disturbios")
    assert response.status_code == 200
    data = response.json()
    assert data["termino_a"] == "Huelga"
    assert data["termino_b"] == "Disturbios"
    assert "tabla_comparativa" in data


def test_filtrar_sucesos_endpoint():
    response = client.get("/api/sucesos/filtrar?min_polarizacion=0.0")
    assert response.status_code == 200
    data = response.json()
    assert "total_coincidencias" in data
    assert "sucesos" in data


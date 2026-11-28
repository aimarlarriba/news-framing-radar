# 📡 News Framing Radar (PROYECTO EN DESARROLLO)

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-1.0.0-009688.svg)](https://fastapi.tiangolo.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-FF4B4B.svg)](https://streamlit.io/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED.svg)](https://www.docker.com/)
[![Tests](https://img.shields.io/badge/Tests-Passing-success.svg)](https://docs.pytest.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Auditoría algorítmica y observatorio en tiempo real de sesgo, encuadre editorial y polarización en la prensa digital española.**

---

## 🎯 ¿Qué es News Framing Radar?

En el ecosistema informativo contemporáneo, dos periódicos pueden cubrir el **mismo acontecimiento** desde prismas valorativos totalmente antagónicos, o decidir silenciar historias incómodas (*Agenda Setting*).

**News Framing Radar** monitoriza las portadas digitales de las principales cabeceras españolas (*El País, El Mundo, ABC y elDiario.es*), agrupa automáticamente las noticias que hablan del mismo suceso sin recurrir a palabras clave fijas y proyecta matemáticamente su enfoque editorial en un plano cartesiano 2D explicable.

---

## 🏗️ Arquitectura del Pipeline

```text
  [ Feeds RSS en Vivo ] ───▶ Ingesta & Deduplicación SHA-256 (rss_collector.py)
                                      │
                                      ▼
                        Almacén Columnar Parquet (noticias.parquet)
                                      │
                                      ▼
                 Embeddings Densos Sentence-BERT (MiniLM-L12-v2)
                                      │
                                      ▼
             Agrupamiento Jerárquico + Veto de Entidades (story_clusterer.py)
                    ┌─────────────────┴─────────────────┐
                    ▼                                   ▼
          [ Sucesos Contrastados ]             [ Puntos Ciegos ]
            (≥ 2 cabeceras)                      (1 única cabecera)
                    │                                   │
                    ▼                                   ▼
        Proyección Cartesiana 2D               Agenda Unilateral
        (framing_analyzer.py)                  (Silencios mediáticos)
                    │                                   │
                    └─────────────────┬─────────────────┘
                                      ▼
             ┌────────────────────────┴────────────────────────┐
             ▼                                                 ▼
   [ Streamlit Dashboard ]                            [ FastAPI REST API ]
   Visualización Interactiva                          Swagger & Integraciones
   http://localhost:8501                              http://localhost:8000/docs
```

---

## 🧠 Metodología Científica (Cero Cajas Negras)

### 1. Representación Densa (SBERT)
Cada noticia (titular + entradilla) se codifica en un vector unitario $\vec{v} \in \mathbb{R}^{384}$ mediante `paraphrase-multilingual-MiniLM-L12-v2`.

### 2. Story Clustering con Veto de Entidades (Constrained Clustering)
* Algoritmo: **Agglomerative Clustering** con enlace promedio (*average linkage*) y umbral de corte por distancia coseno ($D \le 0.30$).
* **Regla de Veto de Entidades:** Si dos noticias tienen proximidad semántica superficial pero **no comparten protagonistas nucleares** del titular, se impone una penalización matemática forzando $D = 1.0$. Esto separa limpiamente macro-causas judiciales distintas (ej. *caso Koldo* vs *caso Begoña Gómez* vs *caso Leire Díez*).

### 3. Ejes Semánticos Universales
En lugar de depender de heurísticas partidistas transitorias, el sistema proyecta cada noticia sobre dos vectores directores unitarios ortogonales:
* **Eje X (Ideológico):**
  * **$-1.0$ (Izquierda / Progresismo):** Derechos humanos, pacifismo, legalidad internacional, alto el fuego, justicia social, servicios públicos, derecho a la vivienda.
  * **$+1.0$ (Derecha / Conservadurismo):** Seguridad nacional, orden público, legalidad estricta, libre mercado, defensa y soberanía, antiterrorismo, iniciativa privada.
* **Eje Y (Postura / Tono Valorativo):**
  * **$-1.0$ (Condena / Rechazo / Censura):** Denuncia, crítica severa, indignación, reproche, acusación de abuso o delito, protesta.
  * **$+1.0$ (Apoyo / Respaldo / Legitimación):** Aval, defensa pública, justificación, celebración, visto bueno, reconocimiento.

### 4. Índice de Polarización Multimedio
Para cada acontecimiento cubierto por $k \ge 2$ medios, se calcula la distancia euclídea media entre sus centroides editoriales:
$$\text{Polarización} = \frac{2}{k(k-1)} \sum_{i < j} \|\vec{c}_i - \vec{c}_j\|_2$$

---

## 🚀 Puesta en Marcha

### Requisitos Previos
* Python 3.11 o superior.
* Docker y Docker Compose (opcional para ejecución en contenedores).

### Opción A: Ejecución Local Directa

1. **Instalar dependencias:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Lanzar el Dashboard visual (Streamlit):**
   ```bash
   streamlit run src/dashboard/app.py
   ```
   *Acceso:* [http://localhost:8501](http://localhost:8501)

3. **Lanzar la API REST (FastAPI):**
   ```bash
   uvicorn src.api.main:app --reload --port 8000
   ```
   *Documentación Swagger:* [http://localhost:8000/docs](http://localhost:8000/docs)  
   *Documentación ReDoc:* [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

### Opción B: Despliegue con Docker Compose

```bash
docker-compose up --build
```
Orquesta automáticamente el contenedor del Dashboard en el puerto `8501` y la API REST en el puerto `8000`, compartiendo el volumen persistente `./data`.

---

## 🧪 Ejecución de Tests Automatizados

La suite completa de tests unitarios y de integración se ejecuta con `pytest`:

```bash
pytest tests -v
```

Cubre:
* Deduplicación criptográfica y detección de teletipos de agencia (`test_rss_collector.py`).
* Restricción de entidades y partición de puntos ciegos (`test_story_clusterer.py`).
* Vectores de proyección y cálculo de polarización (`test_framing_analyzer.py`).
* Endpoints REST de FastAPI (`test_api.py`).

---

## 📂 Estructura del Repositorio

```text
news-framing-radar/
├── data/
│   ├── processed/            # noticias.parquet y noticias.csv
│   └── raw/                  # Descargas brutas
├── experiments/              # Cuadernos y scripts de validación empírica
├── src/
│   ├── api/
│   │   └── main.py           # Endpoints FastAPI y OpenAPI docs
│   ├── dashboard/
│   │   └── app.py            # Interfaz interactiva Streamlit + Plotly
│   ├── data/
│   │   └── rss_collector.py  # Ingesta RSS incremental y deduplicación
│   ├── features/
│   │   └── story_clusterer.py# Agrupamiento jerárquico restringido
│   ├── models/
│   │   └── framing_analyzer.py# Proyecciones 2D y métricas de polarización
│   └── config.py             # Rutas, hiperparámetros y anclas semánticas
├── tests/                    # Tests unitarios y de integración con pytest
├── Dockerfile                # Imagen multi-stage optimizada
├── docker-compose.yml        # Orquestación de servicios
├── requirements.txt          # Dependencias del proyecto
└── README.md
```

---

## 📄 Licencia

Este proyecto está bajo la Licencia MIT. Consulta el archivo [LICENSE](LICENSE) para más detalles.

# ==============================================================================
# Dockerfile - News Framing Radar
# Imagen contenerizada de produccion para despliegue del Dashboard y la API
# ==============================================================================
FROM python:3.11-slim

# Evitar prompts interactivos y generacion de archivos .pyc innecesarios
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive

WORKDIR /app

# Instalar dependencias del sistema necesarias para compilacion ligera
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copiar e instalar dependencias de Python
COPY requirements.txt /app/
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Pre-descarga del modelo de Sentence-BERT durante el build (Cache en la imagen)
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('paraphrase-multilingual-MiniLM-L12-v2')"

# Copiar el codigo fuente del proyecto
COPY src/ /app/src/
COPY data/ /app/data/

# Exponer puertos: 8501 (Streamlit Dashboard) y 8000 (FastAPI REST Backend)
EXPOSE 8501 8000

# Comando por defecto: arrancar el Dashboard en Streamlit
CMD ["streamlit", "run", "src/dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0"]

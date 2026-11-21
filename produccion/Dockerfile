# Servicio web del clasificador de perros y gatos (solo CPU).
# Se construye desde la carpeta principal del proyecto, después de convertir_tfjs.sh:
#   docker build -f produccion/Dockerfile -t clasificador-perros-gatos .
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2

RUN useradd --create-home --uid 10001 app
WORKDIR /app/produccion

COPY produccion/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY modelos/mejor_modelo.keras modelos/mejor_modelo.json /app/modelos/
COPY produccion/web/ ./web/
COPY produccion/clasificador.py produccion/api.py ./
RUN test -f web/modelo_tfjs/model.json || (echo "Falta web/modelo_tfjs: ejecute produccion/convertir_tfjs.sh" && exit 1)

USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/salud', timeout=4)"
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]

"""Servicio web para clasificar fotos de perros y gatos.

Arrancarlo (desde la carpeta produccion/):
    uvicorn api:app --host 0.0.0.0 --port 8000

Rutas:
    GET  /            página web (clasifica en el navegador con TensorFlow.js)
    POST /clasificar  una o varias fotos en el campo "imagenes"
    GET  /salud       estado del servicio
"""
import logging
import os
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from clasificador import Clasificador, ImagenInvalida

MAX_IMAGENES = 32
MAX_BYTES = 10 * 1024 * 1024  # 10 MB por imagen
CARPETA_WEB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")

registro = logging.getLogger("clasificador")
app = FastAPI(title="Clasificador de perros y gatos", version="2.0")
clasificador = Clasificador()


@app.get("/salud")
def salud():
    return {
        "estado": "ok",
        "modelo": clasificador.nombre,
        "segundos_carga_modelo": round(clasificador.segundos_carga, 3),
    }


# "def" y no "async def": FastAPI la corre en un hilo aparte, así el modelo
# (que bloquea mientras calcula) no frena las demás peticiones.
@app.post("/clasificar")
def clasificar(imagenes: List[UploadFile] = File(...)):
    if len(imagenes) > MAX_IMAGENES:
        raise HTTPException(400, f"Máximo {MAX_IMAGENES} imágenes por petición")

    contenidos = []
    for imagen in imagenes:
        tipo = imagen.content_type or ""
        if tipo and not (tipo.startswith("image/") or tipo == "application/octet-stream"):
            raise HTTPException(415, f"{imagen.filename} no es una imagen")
        if imagen.size is not None and imagen.size > MAX_BYTES:
            raise HTTPException(413, f"{imagen.filename} pesa más de 10 MB")
        contenido = imagen.file.read(MAX_BYTES + 1)
        if len(contenido) > MAX_BYTES:
            raise HTTPException(413, f"{imagen.filename} pesa más de 10 MB")
        if not contenido:
            raise HTTPException(400, f"{imagen.filename} está vacío")
        contenidos.append(contenido)

    try:
        resultados = clasificador.clasificar(contenidos)
    except ImagenInvalida as error:
        raise HTTPException(400, f"{imagenes[error.indice].filename}: {error.motivo}")
    except Exception:
        registro.exception("Fallo al clasificar")
        raise HTTPException(500, "Error interno al clasificar")

    return [{"archivo": i.filename, **r} for i, r in zip(imagenes, resultados)]


@app.get("/", include_in_schema=False)
def inicio():
    return RedirectResponse("/web/")


app.mount("/web", StaticFiles(directory=CARPETA_WEB, html=True), name="web")

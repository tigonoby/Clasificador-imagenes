"""Carga el modelo de perros y gatos y clasifica imágenes.

Cada imagen se prepara igual que en el entrenamiento: RGB de 0 a 255, escala de
grises, 100x100 bilineal y una sola división entre 255. La página web
(web/clasificador.js) hace exactamente lo mismo. Si la foto trae orientación
EXIF (fotos de celular), primero se pone derecha.
"""
import json
import os
import time
from io import BytesIO

import tensorflow as tf
from PIL import Image, UnidentifiedImageError

TAMANO = 100
UMBRAL = 0.5
CLASES = ("gato", "perro")  # 0 = gato, 1 = perro
MAX_PIXELES = 40_000_000    # fotos de hasta 40 megapíxeles
CARPETA_MODELOS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "modelos")
RUTA_MODELO = os.environ.get("RUTA_MODELO", os.path.join(CARPETA_MODELOS, "mejor_modelo.keras"))


class ImagenInvalida(ValueError):
    """La imagen número `indice` del lote no se pudo usar."""

    def __init__(self, indice, motivo):
        super().__init__(motivo)
        self.indice = indice
        self.motivo = motivo


def _orientacion(contenido):
    """Lee solo la cabecera: valida que sea una imagen, su tamaño y la orientación EXIF."""
    try:
        with Image.open(BytesIO(contenido)) as imagen:
            ancho, alto = imagen.size
            orientacion = imagen.getexif().get(0x0112, 1)
    except (UnidentifiedImageError, OSError):
        raise ValueError("no es una imagen válida (JPG, PNG, WEBP, BMP o GIF)")
    if ancho * alto > MAX_PIXELES:
        raise ValueError("la imagen es demasiado grande (máximo 40 megapíxeles)")
    return orientacion


def _enderezar(imagen, orientacion):
    """Aplica la orientación EXIF, igual que el navegador al mostrar la foto."""
    if orientacion == 2:
        return tf.image.flip_left_right(imagen)
    if orientacion == 3:
        return tf.image.rot90(imagen, 2)
    if orientacion == 4:
        return tf.image.flip_up_down(imagen)
    if orientacion == 5:
        return tf.image.transpose(imagen)
    if orientacion == 6:
        return tf.image.rot90(imagen, 3)
    if orientacion == 7:
        return tf.image.rot90(tf.image.transpose(imagen), 2)
    if orientacion == 8:
        return tf.image.rot90(imagen, 1)
    return imagen


def preparar_imagen(contenido):
    """Convierte los bytes de una imagen en el tensor de 100x100x1 que espera el modelo."""
    orientacion = _orientacion(contenido)
    imagen = tf.io.decode_image(contenido, channels=3, expand_animations=False)  # uint8 RGB, 0-255
    imagen = _enderezar(imagen, orientacion)
    imagen = tf.image.rgb_to_grayscale(imagen)               # uint8
    imagen = tf.image.resize(imagen, (TAMANO, TAMANO))       # bilineal, float32 de 0 a 255
    return imagen / 255.0                                    # una sola división: 0 a 1


def _leer_ficha(ruta_modelo):
    ruta_json = os.path.splitext(ruta_modelo)[0] + ".json"
    if os.path.exists(ruta_json):
        with open(ruta_json, encoding="utf-8") as f:
            return json.load(f)
    return {}


class Clasificador:
    def __init__(self, ruta_modelo=RUTA_MODELO):
        if not os.path.exists(ruta_modelo):
            raise FileNotFoundError(f"No encontré el modelo en {os.path.abspath(ruta_modelo)}")
        inicio = time.perf_counter()
        self.modelo = tf.keras.models.load_model(ruta_modelo, compile=False)
        self.segundos_carga = time.perf_counter() - inicio
        self.ficha = _leer_ficha(ruta_modelo)
        self.nombre = self.ficha.get("modelo", os.path.splitext(os.path.basename(ruta_modelo))[0])
        # La primera llamada siempre es lenta; la hago de una vez al arrancar
        self.modelo(tf.zeros((1, TAMANO, TAMANO, 1)), training=False)

    def clasificar(self, contenidos):
        """Recibe una lista de imágenes en bytes y devuelve un resultado por imagen.

        ms_preparar es el tiempo de preparar cada imagen; ms_modelo es el tiempo del
        modelo para todo el lote dividido entre el número de imágenes.
        """
        tensores, ms_preparar = [], []
        for indice, contenido in enumerate(contenidos):
            inicio = time.perf_counter()
            try:
                tensores.append(preparar_imagen(contenido))
            except tf.errors.InvalidArgumentError:
                raise ImagenInvalida(indice, "no es una imagen válida (JPG, PNG, WEBP, BMP o GIF)")
            except ValueError as error:
                raise ImagenInvalida(indice, str(error))
            ms_preparar.append((time.perf_counter() - inicio) * 1000)

        inicio = time.perf_counter()
        probabilidades = self.modelo(tf.stack(tensores), training=False).numpy()[:, 0]
        ms_modelo = (time.perf_counter() - inicio) * 1000 / len(contenidos)

        resultados = []
        for p, ms_p in zip(probabilidades, ms_preparar):
            clase = CLASES[int(p >= UMBRAL)]
            resultados.append({
                "clase": clase,
                "probabilidad_perro": round(float(p), 6),
                "confianza": round(float(p if clase == "perro" else 1 - p), 6),
                "ms_preparar": round(ms_p, 2),
                "ms_modelo": round(ms_modelo, 2),
            })
        return resultados

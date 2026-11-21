# Producción: clasificador de perros y gatos

Servicio web con el mejor modelo del cuaderno (`modeloCNN2`, 86,2 % de exactitud en validación y 83 % con 100 fotos externas). Ofrece dos formas de usarlo:

- **Página web** (`/`): clasifica las fotos en el navegador con TensorFlow.js. Las fotos no se envían al servidor.
- **API** (`POST /clasificar`): recibe fotos y responde la clase y la probabilidad.

| Archivo | Para qué sirve |
|---|---|
| `api.py` | Servicio FastAPI: `/clasificar`, `/salud` y la página web |
| `clasificador.py` | Carga el modelo y prepara cada foto igual que en el entrenamiento |
| `web/index.html`, `web/clasificador.js` | Página web y su clasificador en TensorFlow.js |
| `web/modelo_tfjs/` | El modelo en formato TensorFlow.js |
| `convertir_tfjs.py`, `convertir_tfjs.sh` | Generan `web/modelo_tfjs/` a partir de `modelos/mejor_modelo.keras` |
| `requirements.txt` | Librerías con versiones fijas |
| `Dockerfile` | Imagen del servicio (solo CPU, usuario sin privilegios, con chequeo de salud) |

## Preparación de cada foto

El modelo solo da respuestas con sentido si la foto se prepara igual que en el entrenamiento:

1. Leerla en RGB (0 a 255). Si trae orientación EXIF, se endereza primero.
2. Pasarla a escala de grises.
3. Redimensionarla a 100 × 100 con interpolación bilineal.
4. Dividir entre 255 una sola vez.

`clasificador.py` (API) y `web/clasificador.js` (navegador) hacen exactamente estos pasos.

## Desplegar con Docker

Desde la carpeta principal del proyecto:

```bash
docker build -f produccion/Dockerfile -t clasificador-perros-gatos .
docker run -d --name clasificador --restart unless-stopped -p 8000:8000 clasificador-perros-gatos
```

- Página web: <http://localhost:8000/>
- Estado: `curl http://localhost:8000/salud`
- Documentación de la API: <http://localhost:8000/docs>

La imagen pesa unos 2,1 GB (TensorFlow para CPU) y el contenedor usa unos 230 MB de RAM en reposo.

## Usar la API

Una o varias fotos (máximo 32 por petición y 10 MB por foto) en el campo `imagenes`:

```bash
curl -F "imagenes=@foto1.jpg" -F "imagenes=@foto2.jpg" http://localhost:8000/clasificar
```

```json
[{"archivo": "foto1.jpg", "clase": "perro", "probabilidad_perro": 0.937735,
  "confianza": 0.937735, "ms_preparar": 6.1, "ms_modelo": 7.9}]
```

`ms_preparar` es el tiempo de preparar esa foto y `ms_modelo` el tiempo del modelo para todo el lote dividido entre las fotos. Si un archivo no es una imagen válida, la respuesta es un error 400 que dice cuál.

## Cambiar el modelo

Si se entrena un modelo nuevo con el cuaderno, se reemplazan `modelos/mejor_modelo.keras` y `modelos/mejor_modelo.json`, se vuelve a generar la versión web y se reconstruye la imagen:

```bash
bash produccion/convertir_tfjs.sh
docker build -f produccion/Dockerfile -t clasificador-perros-gatos .
```

`convertir_tfjs.sh` usa la imagen de entrenamiento `tf-lab:2.20` (ver `docker/`). En la clase el modelo se convierte con `tensorflowjs_converter --input_format keras`, pero ese convertidor lee modelos de Keras 2 y TensorFlow 2.20 guarda en Keras 3. Por eso el script arma la misma red en Keras 2, le copia los pesos, comprueba que dé la misma salida y escribe el modelo en el formato de TensorFlow.js.

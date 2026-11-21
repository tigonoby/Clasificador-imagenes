# Clasificador de perros y gatos

Tarea de la Clase 13 de Inteligencia Artificial (redes neuronales convolucionales). Entrené los 8 modelos del laboratorio del profesor con el dataset `cats_vs_dogs`, los comparé, elegí el mejor, lo guardé y lo puse en producción como API y como página web. Después lo validé con 100 fotos que no están en el dataset.

## Resultado

En la primera entrega los modelos en escala de grises no aprendían (49 % de validación) porque las imágenes se dividían dos veces entre 255. Con esa línea corregida:

| | Primera entrega | Corregido |
|---|---|---|
| Mejor exactitud de validación de una CNN en gris | 49,2 % | 86,2 % (`modeloCNN2`) |
| Exactitud con las 100 fotos externas | 50 % (siempre decía "gato") | 83 % |

El cuaderno, la API y la página web dan la misma clase en las 100 fotos. La primera entrega quedó guardada en la etiqueta [`entrega-1`](../../tree/entrega-1).

## Contenido

| Archivo o carpeta | Contenido |
|---|---|
| `Informe_Clase13_Clasificador_Perros_Gatos.pdf` | Informe final |
| `Modelo_Corregido_Perros_Gatos.ipynb` | Cuaderno (la lógica del profesor con la corrección marcada) |
| `Modelo_Corregido_Perros_Gatos_ejecutado.ipynb` | El mismo cuaderno ejecutado, con todas las salidas |
| `modelos/` | El mejor modelo en `.keras` y `.h5`, y su ficha (`mejor_modelo.json`) |
| `resultados/corregido/` | Tablas (CSV y JSON) y gráficas del cuaderno y del despliegue |
| `resultados/primera_entrega/` | Tabla de entrenamiento de la primera entrega, para comparar |
| `imagenes_prueba/` | Las 100 fotos de prueba; autor y licencia de cada una en `fuentes.csv` |
| `produccion/` | API, página web con TensorFlow.js y Dockerfile ([instrucciones](produccion/README.md)) |
| `docker/` | Entorno con TensorFlow 2.20 y GPU para ejecutar el cuaderno |
| `informe/` | Fuente del informe |

## Cómo ejecutarlo

Entrenar (Docker con GPU NVIDIA; ver [docker/README.md](docker/README.md)):

```bash
docker build -t tf-lab:2.20 docker/
bash docker/ejecutar_cuaderno.sh "Modelo_Corregido_Perros_Gatos.ipynb" "Modelo_Corregido_Perros_Gatos_ejecutado.ipynb"
```

En Colab se abre `Modelo_Corregido_Perros_Gatos.ipynb` con GPU y se sube la carpeta `imagenes_prueba/` comprimida como `imagenes_prueba.zip` cuando el cuaderno la pida.

Desplegar el clasificador:

```bash
docker build -f produccion/Dockerfile -t clasificador-perros-gatos .
docker run -d -p 8000:8000 clasificador-perros-gatos
```

y abrir <http://localhost:8000/>.

Las fotos de `imagenes_prueba/` son de Wikimedia Commons y conservan sus licencias originales (la mayoría CC BY-SA).

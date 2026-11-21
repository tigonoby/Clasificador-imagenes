# Entorno de entrenamiento

Imagen con TensorFlow 2.20 y GPU para ejecutar el cuaderno sin Colab. Necesita Docker Desktop con WSL 2 y el controlador de NVIDIA.

Desde la carpeta principal del proyecto, en Git Bash:

```bash
docker build -t tf-lab:2.20 docker/
bash docker/ejecutar_cuaderno.sh "Modelo_Corregido_Perros_Gatos.ipynb" "Modelo_Corregido_Perros_Gatos_ejecutado.ipynb"
```

La primera vez descarga el dataset `cats_vs_dogs` (unos 790 MB) y lo guarda en el volumen `tfds-cache`. Con una GTX 1650 la ejecución completa tarda alrededor de una hora.

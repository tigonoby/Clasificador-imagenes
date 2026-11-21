#!/usr/bin/env bash
# Ejecuta un cuaderno Jupyter sin interfaz (papermill) dentro de tf-lab:2.20 con GPU.
# Uso (desde Git Bash, en cualquier carpeta):
#   bash docker/ejecutar_cuaderno.sh "Modelo_Corregido_Perros_Gatos.ipynb" "Modelo_Corregido_Perros_Gatos_ejecutado.ipynb"
# Las rutas de entrada/salida son relativas a la carpeta del proyecto (/tf/proyecto).
# El dataset de TFDS se guarda en el volumen Docker "tfds-cache".
# TF_FORCE_GPU_ALLOW_GROWTH evita que TensorFlow reserve toda la memoria de la GPU.
# El volumen "cuda-cache" guarda los kernels de CUDA compilados: en tarjetas para las que
# TensorFlow no trae binarios precompilados, la primera ejecución los compila y tarda más.
set -euo pipefail
if [ $# -lt 2 ]; then
  echo "Uso: $0 <cuaderno_entrada.ipynb> <cuaderno_salida.ipynb> [parámetros de papermill]" >&2
  exit 1
fi
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROYECTO="$(cd "$DIR" && (pwd -W 2>/dev/null || pwd))"
export MSYS_NO_PATHCONV=1
ENTRADA="$1"; SALIDA="$2"; shift 2
docker run --rm --gpus all --shm-size=2g \
  -e TF_FORCE_GPU_ALLOW_GROWTH=true \
  -e CUDA_CACHE_PATH=/cuda-cache -e CUDA_CACHE_MAXSIZE=4294967296 \
  -v cuda-cache:/cuda-cache \
  -v "${PROYECTO}":/tf/proyecto \
  -v tfds-cache:/root/tensorflow_datasets \
  -w /tf/proyecto \
  tf-lab:2.20 \
  papermill "$ENTRADA" "$SALIDA" --log-output --kernel python3 "$@"

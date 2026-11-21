#!/usr/bin/env bash
# Convierte modelos/mejor_modelo.keras a TensorFlow.js (produccion/web/modelo_tfjs/).
# Usa la imagen tf-lab:2.20 del entrenamiento (solo CPU) e instala tf_keras dentro del
# contenedor temporal, así la imagen de entrenamiento no cambia.
# Uso (Git Bash, desde cualquier carpeta):  bash produccion/convertir_tfjs.sh
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROYECTO="$(cd "$DIR" && (pwd -W 2>/dev/null || pwd))"
export MSYS_NO_PATHCONV=1
docker run --rm \
  -e CUDA_VISIBLE_DEVICES=-1 -e TF_CPP_MIN_LOG_LEVEL=2 \
  -v "${PROYECTO}":/tf/proyecto -w /tf/proyecto \
  tf-lab:2.20 \
  bash -c 'TFVER=$(python -c "import tensorflow as tf; print(tf.__version__)") && \
           echo "tensorflow==${TFVER}" > /tmp/c.txt && pip install -q --no-cache-dir -c /tmp/c.txt tf-keras==2.20.1 && \
           python produccion/convertir_tfjs.py'

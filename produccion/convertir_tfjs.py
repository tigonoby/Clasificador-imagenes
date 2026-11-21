"""Convierte modelos/mejor_modelo.keras al formato de TensorFlow.js (layers model).

En la clase el modelo se convierte con:
    tensorflowjs_converter --input_format keras perros-gatos-cnn-ad.h5 carpeta_salida

Ese convertidor lee modelos de Keras 2. TensorFlow 2.20 guarda con Keras 3, cuyo
formato de configuración es distinto, así que aquí:

1. Cargo el modelo con Keras 3.
2. Armo la misma red capa por capa con tf_keras (Keras 2) y le copio los pesos.
3. Compruebo que las dos versiones den la misma salida.
4. Escribo el model.json y los pesos de TF.js con el mismo formato que produce
   tensorflowjs.converters.save_keras_model.

Se ejecuta dentro del contenedor tf-lab:2.20 (ver convertir_tfjs.sh).
"""
import json
import os
import shutil
import sys

import numpy as np
import tensorflow as tf
import tf_keras

AQUI = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.join(AQUI, "..")
ENTRADA = os.path.join(RAIZ, "modelos", "mejor_modelo.keras")
FICHA = os.path.join(RAIZ, "modelos", "mejor_modelo.json")
SALIDA_TFJS = os.path.join(AQUI, "web", "modelo_tfjs")


def capa_keras2(capa):
    """Crea en tf_keras una capa equivalente a la capa de Keras 3 (solo los tipos del cuaderno)."""
    c = capa.get_config()
    tipo = capa.__class__.__name__
    if tipo == "Conv2D":
        return tf_keras.layers.Conv2D(c["filters"], c["kernel_size"], strides=c["strides"], padding=c["padding"],
                                      activation=c["activation"], use_bias=c["use_bias"], name=c["name"])
    if tipo == "MaxPooling2D":
        return tf_keras.layers.MaxPooling2D(c["pool_size"], strides=c["strides"], padding=c["padding"], name=c["name"])
    if tipo == "Dropout":
        return tf_keras.layers.Dropout(c["rate"], name=c["name"])
    if tipo == "Flatten":
        return tf_keras.layers.Flatten(name=c["name"])
    if tipo == "Dense":
        return tf_keras.layers.Dense(c["units"], activation=c["activation"], use_bias=c["use_bias"], name=c["name"])
    raise ValueError(f"Tipo de capa no previsto: {tipo}")


def main():
    if not os.path.exists(ENTRADA):
        sys.exit(f"No está {ENTRADA}. Primero ejecute el cuaderno corregido.")

    modelo = tf.keras.models.load_model(ENTRADA, compile=False)
    forma = modelo.input_shape[1:]
    print(f"Modelo Keras 3: {ENTRADA} | entrada {forma} | {modelo.count_params():,} parámetros")

    capas = [tf_keras.Input(shape=forma, name="entrada")] + [capa_keras2(c) for c in modelo.layers]
    modelo2 = tf_keras.Sequential(capas, name="mejor_modelo")
    for c3, c2 in zip(modelo.layers, modelo2.layers):
        c2.set_weights(c3.get_weights())

    prueba = np.random.default_rng(0).random((16, *forma), dtype=np.float32)
    diferencia = float(np.max(np.abs(modelo(prueba, training=False).numpy() - modelo2(prueba, training=False).numpy())))
    print(f"Diferencia máxima entre Keras 3 y Keras 2 con 16 imágenes al azar: {diferencia:.2e}")
    if diferencia > 1e-5:
        sys.exit("Las dos versiones no coinciden; no convierto.")

    # Formato layers-model de TF.js: topología de Keras 2 + un archivo binario con los pesos float32
    if os.path.isdir(SALIDA_TFJS):
        shutil.rmtree(SALIDA_TFJS)
    os.makedirs(SALIDA_TFJS)
    manifiesto, binario = [], bytearray()
    for peso in modelo2.weights:
        valores = peso.numpy().astype("<f4")
        manifiesto.append({"name": peso.name.split(":")[0], "shape": list(valores.shape), "dtype": "float32"})
        binario += valores.tobytes()
    nombre_bin = "group1-shard1of1.bin"
    with open(os.path.join(SALIDA_TFJS, nombre_bin), "wb") as f:
        f.write(binario)
    modelo_json = {
        "format": "layers-model",
        "generatedBy": f"keras {tf_keras.__version__}",
        "convertedBy": "produccion/convertir_tfjs.py",
        "modelTopology": json.loads(modelo2.to_json()),
        "weightsManifest": [{"paths": [nombre_bin], "weights": manifiesto}],
    }
    with open(os.path.join(SALIDA_TFJS, "model.json"), "w", encoding="utf-8") as f:
        json.dump(modelo_json, f)
    if os.path.exists(FICHA):
        shutil.copy(FICHA, os.path.join(SALIDA_TFJS, "ficha.json"))

    tamano = sum(os.path.getsize(os.path.join(SALIDA_TFJS, n)) for n in os.listdir(SALIDA_TFJS))
    print(f"TF.js listo en {SALIDA_TFJS}: {len(manifiesto)} tensores de pesos, {tamano / 1024**2:.2f} MB")


if __name__ == "__main__":
    main()

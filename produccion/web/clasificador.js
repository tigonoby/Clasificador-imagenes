// Clasificador de perros y gatos con TensorFlow.js.
// Prepara cada foto igual que produccion/clasificador.py:
//   RGB 0-255 -> escala de grises (uint8, como tf.image.rgb_to_grayscale)
//   -> 100x100 bilineal con half_pixel_centers (como tf.image.resize) -> dividir entre 255.
// El gris y la reducción se calculan en JavaScript con aritmética float32 para que el
// resultado no dependa de la precisión de la GPU del navegador.
(function () {
  const TAMANO = 100;
  const CLASES = ['gato', 'perro'];
  const f = Math.fround;
  const PESOS = [0.2989, 0.5870, 0.1140].map(f);
  const INV255 = f(1 / 255);

  async function leerFoto(blob) {
    // La orientación EXIF se respeta (la foto se ve derecha), igual que en la API.
    try {
      return await createImageBitmap(blob, { colorSpaceConversion: 'none' });
    } catch (e) {
      return await createImageBitmap(blob);
    }
  }

  function pixeles(foto) {
    const lienzo = typeof OffscreenCanvas !== 'undefined'
      ? new OffscreenCanvas(foto.width, foto.height)
      : Object.assign(document.createElement('canvas'), { width: foto.width, height: foto.height });
    const ctx = lienzo.getContext('2d', { willReadFrequently: true });
    ctx.drawImage(foto, 0, 0);
    return ctx.getImageData(0, 0, foto.width, foto.height).data;
  }

  // tf.image.rgb_to_grayscale sobre uint8: pasa a float (x/255), suma ponderada y vuelve a uint8 truncando x*255.5
  function gris(rgba, n) {
    const g = new Float32Array(n);
    for (let i = 0, j = 0; i < n; i++, j += 4) {
      const v = f(f(f(f(rgba[j] * INV255) * PESOS[0]) + f(f(rgba[j + 1] * INV255) * PESOS[1])) + f(f(rgba[j + 2] * INV255) * PESOS[2]));
      g[i] = Math.min(255, Math.trunc(f(v * 255.5)));
    }
    return g;
  }

  // tf.image.resize bilineal (half_pixel_centers=True, sin antialias) y luego /255
  function reducir(g, alto, ancho) {
    const salida = new Float32Array(TAMANO * TAMANO);
    const escalaY = f(alto / TAMANO), escalaX = f(ancho / TAMANO);
    const ejeX = [];
    for (let x = 0; x < TAMANO; x++) {
      const entrada = f(f(f(x + 0.5) * escalaX) - 0.5);
      const piso = Math.floor(entrada);
      ejeX.push([Math.max(piso, 0), Math.min(Math.ceil(entrada), ancho - 1), f(entrada - piso)]);
    }
    for (let y = 0; y < TAMANO; y++) {
      const entrada = f(f(f(y + 0.5) * escalaY) - 0.5);
      const piso = Math.floor(entrada);
      const arriba = Math.max(piso, 0) * ancho, abajo = Math.min(Math.ceil(entrada), alto - 1) * ancho;
      const ly = f(entrada - piso);
      for (let x = 0; x < TAMANO; x++) {
        const [izq, der, lx] = ejeX[x];
        const sup = f(g[arriba + izq] + f(f(g[arriba + der] - g[arriba + izq]) * lx));
        const inf = f(g[abajo + izq] + f(f(g[abajo + der] - g[abajo + izq]) * lx));
        salida[y * TAMANO + x] = f(f(sup + f(f(inf - sup) * ly)) / 255);
      }
    }
    return salida;
  }

  async function preparar(blob) {
    const foto = await leerFoto(blob);
    try {
      const datos = reducir(gris(pixeles(foto), foto.width * foto.height), foto.height, foto.width);
      return { datos, ancho: foto.width, alto: foto.height };
    } finally {
      if (foto.close) foto.close();
    }
  }

  async function cargarModelo(ruta) {
    await tf.ready();
    const modelo = await tf.loadLayersModel(ruta);
    const prueba = tf.zeros([1, TAMANO, TAMANO, 1]);
    const salida = modelo.predict(prueba);
    const forma = salida.shape.join('x');
    await salida.data();
    tf.dispose([prueba, salida]);
    if (forma !== '1x1') throw new Error('El modelo devuelve ' + forma + ' y se esperaba 1x1');
    return modelo;
  }

  async function clasificar(modelo, blob) {
    const t0 = performance.now();
    const { datos } = await preparar(blob);
    const t1 = performance.now();
    const x = tf.tensor4d(datos, [1, TAMANO, TAMANO, 1]);
    let p;
    try {
      const y = modelo.predict(x);
      p = (await y.data())[0];
      y.dispose();
    } finally {
      x.dispose();
    }
    const t2 = performance.now();
    const clase = CLASES[p >= 0.5 ? 1 : 0];
    return {
      clase,
      probabilidad_perro: p,
      confianza: clase === 'perro' ? p : 1 - p,
      ms_preparar: t1 - t0,
      ms_modelo: t2 - t1,
      ms_total: t2 - t0,
    };
  }

  window.ClasificadorPerrosGatos = { TAMANO, CLASES, preparar, cargarModelo, clasificar };
})();

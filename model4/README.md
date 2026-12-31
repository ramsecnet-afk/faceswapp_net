# C2 · prueba pareada de composición

Ejecutar con GPU y los archivos de la ejecución E3. Las rutas se pasan por CLI (`--root`, `--target-video`, `--pretrained-dir`, `--arc-root`); `model3` y `e4` se añaden automáticamente al `PYTHONPATH` desde el script. Elegir una ruta de salida nueva en cada ejecución.

```bash
python model4/c2_experiment.py --out ./model4/paired/nueva_corrida \
  --root ./data --target-video ./data/inputs/target.mp4 \
  --pretrained-dir ./pretrained --arc-root ./models/insightface
python -m pytest -q model3 model4/test_c2.py
```

`model4/test_c2.py` lee `model4/paired/diagnostico.json`; copia ahí el diagnóstico de la corrida que quieras validar.

Los resultados privados se guardaron en `resultados/rwyek7agno1aai/c2_pareado/`. Las columnas de las hojas son: canción, A, C, C2a, C2b y C2ab. `c2_detalle.png` amplía las filas 2, 3, 6, 10 y 12. El tiempo de cada fila es el índice `s` más 0,5 segundos. `c2/` conserva el piloto anterior de cinco columnas.

La comparación pareada congela la corrección de luminosidad de C y descuenta solo el aporte oral de dos máscaras calculadas juntas. Usar C2b como candidata para evaluar movimiento. La prueba de 13 fotogramas no establece una versión final. Informe agregado en `auditoria_tecnica/`.

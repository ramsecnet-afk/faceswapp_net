# E4 · ejecución aislada

Procesar solo con autorización y en GPU/RunPod. Desde la raíz del repositorio usar `PYTHONPATH=model3:e4:e5` y pasar las rutas con las opciones comunes: `--root`, `--pretrained-dir`, `--arc-root`, `--target-video`, `--crop-root` e `--inputs-dir`. Los valores por defecto son relativos al repositorio (`inputs/`, `pretrained/`, `models/insightface`).

## Orden en un entorno nuevo

Usar un directorio privado `version4/` vacío. Conservar los resultados existentes. La auditoría y la selección crean archivos de uso único. Estos comandos documentan el protocolo; requieren autorización del gasto de cada ejecución.

```bash
PYTHONPATH=model3:e4:e5 python -m pytest -q -p no:cacheprovider model3 e4
PYTHONPATH=model3:e4:e5 python e4/expressions.py --root ./data --crop-root ./data/inputs/crops
PYTHONPATH=model3:e4:e5 python e4/tight.py E3 --root ./data --target-video ./data/inputs/target.mp4 --pretrained-dir ./pretrained
PYTHONPATH=model3:e4:e5 python e4/train_e4.py --out ./data/version4/E4 --weights ./data/controlled/weights.json --crop-root ./data/inputs/crops --arc-root ./models/insightface --pretrained-dir ./pretrained
PYTHONPATH=model3:e4:e5 python e4/tight.py E4 --root ./data --target-video ./data/inputs/target.mp4 --pretrained-dir ./pretrained
PYTHONPATH=model3:e4:e5 python e4/evaluate.py --root ./data --target-video ./data/inputs/target.mp4 --arc-root ./models/insightface
PYTHONPATH=model3:e4:e5 python e4/benchmark22.py --root ./data --crop-root ./data/inputs/crops
```

`e4/train_e4.py` es un módulo histórico congelado por SHA-256 y conserva la interfaz de pod (`CROP_ROOT`/`ARC_ROOT` y rutas `pretrained/`); los demás entrypoints aceptan las opciones CLI indicadas.

La selección de E4 comprueba que las 20 validaciones están completas, fija el máximo entre estados directos y EMA, y registra su huella antes de evaluar. Las variantes comparten caché adaptativa y segmentación oral. La prueba de eficiencia usa redes separadas; no reemplaza pesos ni genera una salida de 512 para entrega.

Para medir generalización, `e4/unseen.py` exige una segunda grabación autorizada en `version4/unseen/target.mp4` y un directorio de salida `version4/unseen/e4` aún inexistente. Confirmar antes que sea otra sesión de grabación de la misma persona destino. El script mide inferencia sin audio y sin exportar fotogramas. La evaluación externa sigue pendiente.

## Resultado y trazabilidad

- `resultados/rwyek7agno1aai/version4/`: videos, métricas, hojas de comparación, pesos, registros y manifiestos privados. Columnas de ambas hojas: canción, C anterior, E3 ajustado, E4 ajustado.
- `critical.png`: primeros cinco renglones, segundo 33; siguientes cinco, segundo 139. Desplazamientos de 0, 10, 15, 20 y 29 cuadros. La correlación global de apertura y la razón de cierre labial emplean denominadores distintos.
- `E3_tight.mp4` es la recomendación para esta toma. `E4_tight.mp4` conserva el experimento de expresión. El paso 697 dio la mejor validación de E4. Cierre ocular parcial, cierre de labios sin resolver y 11 pasos con pérdida de D menor de 0,25. No escalar el entrenamiento con recortes de 256 remuestreados como si fueran detalle nativo.
- El informe de mediciones y límites está en `auditoria_tecnica/`.

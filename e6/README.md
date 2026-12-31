# E6 · refinamiento de fidelidad sobre E5

Etapa G. Continúa entrenando desde el **EMA del mejor E5** (época 28, paso 1932) para mejorar la fidelidad de identidad y los detalles finos sin perder los gestos ganados. E5 y sus resultados permanecen intactos en `version5/`.

## Cambios respecto de E5

- **Más entrenamiento:** hasta 35 épocas adicionales de 69 pasos (máximo 2.415 pasos), mínimo 15 y paciencia 8; LR coseno de 1,2×10⁻⁴ a 6×10⁻⁶ para G y de 6×10⁻⁵ a 3×10⁻⁶ para D.
- **Detalle regional:** pérdida de gradiente Sobel horizontal y vertical de luminancia en ojos, cejas y boca, calibrada al 30 % de la norma de gradiente de identidad (E5 usaba solo Sobel vertical al 20 %).
- **Fidelidad:** pesos de identidad 4,0 (E5 3,3) y DINOv2 2,4 (E5 2,25); resto de pesos tomados de `controlled/weights.json`.
- **Arranque:** generador y EMA desde `version5/model/checkpoints/best.pt`; discriminador y estado de Adam D desde `version5/model/checkpoints/latest.pt`; optimizador G nuevo. D se actualiza desde el primer paso.
- **Selección:** mismo monitor fijo de 52 instantes por conjunto que E5; `version6/selection.json` registra `improved_over_e5`. Solo se renderiza E6 si supera la línea base.

## Archivos

- `train_refine.py`: entrenamiento G, pérdida regional, LR coseno, EMA continuado, checkpoints `version6/model/checkpoints/{best,latest}.pt`, métricas y selección.
- `render_refine.py`: render 1→2 (`song`) y 2→1 (`reverse`) con pesos G y manifiestos en `version6/final/`.
- `evaluate_refine.py`: evaluación pareada privada para G (canción y video 1, sin imágenes del video 1).
- `review_refine.py`: hoja `version6/final/review_refine.png` con columnas original, E3_tight, E5 y G (solo canción).
- `test_refine.py`: pruebas de pérdida regional, LR coseno, EMA continuado y pesos.

## Comandos (con `PYTHONPATH=model3:e4:e5` y rutas por CLI)

```bash
export PYTHONPATH=model3:e4:e5
# Pasar --root, --target-video, --pretrained-dir, --arc-root y --crop-root en cada script
python -m pytest -q -p no:cacheprovider e6/test_refine.py
python e6/train_refine.py
python e6/render_refine.py song
python e6/evaluate_refine.py song
python e6/review_refine.py
```

## Estado y verificación

- Pruebas locales/remotas de E6: 4 pasaron; Ruff y Pyright sin errores. `e5/test_joint.py` (6 pruebas) y la base de E4 también pasan.
- **Resultado final: descartado.** Parada temprana en la época 15 (1.035 pasos), mejor EMA época 1 con **0,708803**, por debajo de E5 (0,709754). El monitor mostró que el detalle regional con ratio 0,30 y DINO 2,4 aumentó la similitud con el destino (forward_target 0,1914→0,2099; reverse_source 0,1249→0,1389) y redujo el margen; se guardó solo como experimento y no se renderizó.
- La siguiente versión E7 (`../e7/`) prueba un ajuste más conservador: LR bajo, pesos de E5, expresión vertical y dirección 1→2 prioritaria.
- Resultados privados: `resultados/`.

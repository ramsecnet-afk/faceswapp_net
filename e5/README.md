# E5 · entrenamiento final bidireccional con todo el material

Etapa F del modelo. Usa todos los recortes disponibles (549 origen, 378 destino) sin reserva, en ambas direcciones: destino→origen (1→2, canción con cara de la fuente) y origen→destino (2→1, video 1 con cara de la canción). No escribe en `model3`, `e4` ni `version4`.

## Archivos

- `prepare_all.py`: prepara máscaras adaptativas, regiones faciales y auditoría de todos los recortes. Guarda `version5/all_data.npz` y `version5/audit_all.json`. No exporta imágenes.
- `train_joint.py`: entrenamiento F desde cero con arquitectura `e4/architecture22.py` (atención y SSIM corregidas), BF16, profesores congelados AdaFace y DINOv2, y pérdida de gradiente regional Sobel en ojos, cejas y labios. Semilla 20261231, lote 8, 69 pasos/época, hasta 60 épocas, mínimo 12 y paciencia 10. El discriminador empieza a actualizarse en el paso 65. Guarda checkpoints, `metrics.json`, `selection.json`, progreso por steps/epochs y vectores de identidad.
- `render_final.py song`: aplica el mejor checkpoint a la canción usando la caché adaptativa y la máscara oral de `version4/oral.npz` ya verificada. Conserva el AAC original.
- `render_final.py reverse`: aplica el mejor checkpoint al video 1 con seguimiento adaptativo (detección, FaceLandmarker, Sapiens2, máscara C2b-tight y composición LAB). Conserva el AAC original. No exporta recortes ni imágenes.
- `evaluate_final.py song|reverse`: evaluación pareada privada. `song` escribe `evaluation_song.json`; `reverse` escribe `evaluation_reverse.json` y `reverse_rows.npz` (sin imágenes).
- `review_sheet.py`: hoja PNG de revisión con 13 instantes y columnas original, C, E3_tight y F. Solo usa fotogramas de la canción.
- `test_joint.py`: pruebas de índices de monitoreo, calibración de gradiente, alineación al voltear, parada temprana, atenuación oral y comando FFmpeg.

## Comandos

Todas las rutas se pasan por CLI (o se dejan en los valores por defecto relativos al repositorio): `--root`, `--pretrained-dir`, `--arc-root`, `--target-video`, `--crop-root`.

```bash
export PYTHONPATH=model3:e4:e5
python -m pytest -q -p no:cacheprovider e5/test_joint.py

# Solo en un directorio versión vacío; cada script usa modo exclusivo
python e5/prepare_all.py --root ./data --crop-root ./data/inputs/crops --pretrained-dir ./pretrained
python e5/train_joint.py  # módulo congelado: ver nota siguiente
python e5/render_final.py song --root ./data --target-video ./data/inputs/target.mp4 --arc-root ./models/insightface --pretrained-dir ./pretrained
python e5/render_final.py reverse --root ./data --target-video ./data/inputs/target.mp4 --arc-root ./models/insightface --pretrained-dir ./pretrained
python e5/evaluate_final.py song --root ./data --target-video ./data/inputs/target.mp4 --arc-root ./models/insightface --pretrained-dir ./pretrained
python e5/evaluate_final.py reverse --root ./data --target-video ./data/inputs/target.mp4 --arc-root ./models/insightface --pretrained-dir ./pretrained
```

`e5/train_joint.py` está congelado por SHA-256 para reproducibilidad de auditoría; su interfaz original de pod usa `CROP_ROOT`, `ARC_ROOT` y las rutas `pretrained/`. Los entrypoints de render/evaluación usan `--root`, `--pretrained-dir`, `--arc-root` y `--target-video`.

## Resultado verificado

- Auditoría de datos: 549/549 máscaras origen y 378/378 destino no vacías; regiones en 540/549 y 370/378 (17 recortes sin malla usan solo máscara semántica).
- Entrenamiento: **38 épocas**, 2.622 pasos, parada temprana; mejor **EMA época 28, paso 1932, puntuación 0,709754**. Discriminador: 2.557 actualizaciones, 0 pérdidas < 0,25 (mínimo 1,195). Checkpoint `version5/model/checkpoints/best.pt` (SHA-256 `581bb730…bdfe3`).
- Render 1→2: `version5/final/video1_to_2.mp4`, 4.624 fotogramas, 1920×1080, 30 fps, AAC copiado idéntico al original (`evaluation_song.json`, hash de paquetes `1a172d49…29a4`). Sin fotogramas omitidos.
- Evaluación 1→2 (`evaluation_song.json`): E5 mejoró ojos/cejas y cierres (22/26 oculares, 24/24 labiales) pero el margen FaceNet bajó a 0,1611 frente a 0,2791 de E3_tight; el residuo temporal subió a 1,91 frente a 1,61. Detalle completo en `auditoria_tecnica/`.
- Render 2→1: `version5/final/video2_to_1.mp4`, 21.591 fotogramas, 1280×720, 30000/1001 fps, 18.036 fotogramas aplicados y 3.555 sin cambio; 17.217 con malla. Se corrigió el inicio de 0 a 0,066 s por remux sin recodificar y se verificó igualdad de pistas, tiempos y AAC. Hash final `82a5c2a8…e9790`.
- Evaluación inversa respaldada: 11.513 mediciones de puntos faciales y 11.601 pares de flujo. El umbral de cobertura bajó del 90 % al 50 % tras el primer intento. Resultados exploratorios con posible sesgo de selección.

## Límites

- El monitor de selección es una muestra fija de entrenamiento, no una reserva independiente; todos los recortes se usaron para entrenar. No demuestra generalización a otra toma.
- La evaluación 1→2 reutiliza instantes ya inspeccionados y referencias de particiones antiguas; sirve para comparar variantes, no como evaluación externa.
- La dirección 2→1 se evalúa con prototipos fijos antiguos y no debe mostrar recortes del video 1.
- Los resultados privados se respaldan bajo `resultados/`; los paquetes de auditoría se anonimizan aparte.

# E9 · entrenamiento bidireccional en L4

**Cierre de entrenamiento:** 26 épocas, 1.794 pasos consecutivos, 449 activaciones DINO. Parada tras 10 épocas sin mejora. EMA 16 seleccionada (0,628807 en validación interna). En `resultados/` (local, no versionado) se verificaron diez hashes; ambos checkpoints se cargaron y el historial de `latest.pt` coincide con `metrics.json`.

La carpeta `version9/` contiene datos privados en tiempo de ejecución. No publicar cuadros, vectores, pesos ni índices individuales.

## Preparación

Partir del entorno de pruebas descrito en `auditoria_tecnica/l4/README.md`. Añadir al `PYTHONPATH` `model3:e4:e5` y obtener los profesores en un directorio `--pretrained-dir` (por defecto `./pretrained`): Sapiens2 0.4B en `pretrained/seg`, FaceLandmarker v1 en `pretrained/face_landmarker.task`, AdaFace en `pretrained/adaface` y DINOv2 en `pretrained/dinov2-large`. Los hashes de referencia de Sapiens2 y FaceLandmarker son `b85fdb50b7d6123a967d5ee4a505e222baff8d2f7ad6bbf353578c1a61dfbac9` y `64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`.

Los insumos para E9 (`source.mp4`, `target.mp4`, `version5/video1_to_2.mp4`, `version8/video1_to_2.mp4` y `models/buffalo_l/w600k_r50.onnx`) se colocan en `inputs/e9` o en el directorio que pases con `--inputs-dir`; los recortes `source/` y `target/` en `inputs/crops` o `--crop-root`. El manifiesto `auditoria_tecnica/manifiesto_reanudacion.json` fija los hashes esperados de datos y videos.

```bash
export PYTHONPATH=model3:e4:e5:auditoria_tecnica/p0:e9
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8

# Preparar máscaras/auditoría para E9 en un directorio de trabajo nuevo
python -c 'import prepare_all as p; p.OUT = p.ROOT / "version9"; p.main()' \
  --root /datos/faceswapp --crop-root /datos/inputs/crops --pretrained-dir ./pretrained

python e9/train.py --inputs-dir ./inputs/e9 --crop-root ./inputs/crops \
  --pretrained-dir ./pretrained --epochs 26 --deadline 1798750000
python e9/compare_song.py --inputs-dir ./inputs/e9 --crop-root ./inputs/crops
```

`e9/train.py` reanuda `checkpoints/latest.pt` si existe. El límite de épocas y el plazo son opcionales; sin ellos usa el máximo histórico. El límite temporal se comprueba entre pasos y no apaga el pod. Ante interrupción abrupta, comprobar que el log no avance más allá del checkpoint antes de concatenar series.

`e5/train_joint.py` y el código de auditoría en `auditoria_tecnica/p0/runtime_p0.py` conservan los SHA-256 históricos; `e9/train.py` configura sus rutas globales desde las opciones CLI (`--inputs-dir`, `--crop-root`, `--pretrained-dir`).

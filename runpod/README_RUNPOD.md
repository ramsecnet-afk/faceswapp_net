# RunPod — Faceswapp Net

Objetivo: ejecutar el cómputo pesado en RunPod (GPU) o en una máquina con GPU y
mantener los resultados en local. Las rutas y tarifas se configuran por CLI o en
`configs/config.yaml`; no hay rutas locales fijas ni variables de entorno
personales.

## Arquitectura general

```
Local / pod                         RunPod o GPU local
-------------------                 ----------------------------
inputs/people/*.jpg   --tar/ssh-->  /workspace/in/people
inputs/video.mp4      --tar/ssh-->  /workspace/in/video.mp4
código del repo       --tar/ssh-->  /workspace/faceswapp_net
                                    remote_pipeline.sh:
                                      - organizer + aligned_augmenter
                                      - entrenamiento opcional
                                      - batch_persons (swap por persona)
                                      - review_video
outputs/              <--tar-------  /workspace/out/faceswapp_net_results.tar.gz
```

## Scripts incluidos

### Pipeline remoto (`remote_pipeline.sh`)

```bash
bash runpod/remote_pipeline.sh \
  --in-dir /workspace/in \
  --out-dir /workspace/out \
  --project-dir /workspace/faceswapp_net
```

Detecta `in/people` e `in/video.mp4` o, si no existen, usa `inputs/people` e
`inputs/video.mp4` del proyecto. Pasa las rutas explícitamente a los scripts
Python (`--people-dir`, `--output-dir`, `--dataset-dir`, `--video`,
`--weights-dir`).

### Handlers serverless

- `runpod/handler.py`: modos `swap`, `prepare_dataset`, `train`.
- `runpod/handler_full.py`: pipeline completo (`full_pipeline`, `prepare_dataset`,
  `swap`, `batch`, `train`) con manifest de resultados.
- Ambos leen `configs/config.yaml` (o `--config archivo.yaml` al invocarse como
  script), rechazan `video_url`/`people_url` y usan las rutas configuradas en
  `base_paths`. En un pod, edita el YAML para apuntar `output_root`,
  `dataset_root`, `weights_dir` y `video_input` a `/runpod-volume/outputs` o al
  volumen montado que uses.

Docker:

```bash
docker build -f runpod/Dockerfile -t faceswapp-net:latest .
docker run --gpus all -v "$PWD/inputs:/workspace/inputs" -v "$PWD/outputs:/workspace/outputs" faceswapp-net:latest
```

### Lanzador de pods (`runpod_faceswap.py`)

Está **suspendido intencionalmente** mediante una excepción al importarse, para
evitar creación accidental de pods facturables. Conserva `--kill` y `--status`,
y acepta `--people-dir` y `--video-input` para cuando se reactive con
autorización explícita y control de gasto revisado.

### FaceFusion (`facefusion_swap.sh`)

```bash
bash runpod/facefusion_swap.sh --mode preview \
  --source ./inputs/source.jpg \
  --target ./inputs/target.mp4 \
  --output-dir ./outputs/facefusion
```

Acepta `preview` o `full`, `--output-name`, `--facefusion-dir` y
`--facefusion-tag`. Requiere GPU CUDA y clona FaceFusion en la carpeta indicada.

## Configuración

`configs/config.yaml` define `base_paths` con rutas relativas a la raíz del
repositorio (`./inputs/people`, `./inputs/video.mp4`, `./outputs`,
`./outputs/dataset`, `./outputs/weights`) y parámetros de video, aumento y
presupuesto. Cualquier ruta puede sobrescribirse con argumentos de línea de
comandos; no se usan variables de entorno locales.

## Costos y seguridad

- `runpod/cost_estimator.py --frames 4620 --fps 30 --budget 2` estima costos.
- Antes de crear recursos facturables: confirmar tarifa y saldo en vivo y pedir
  autorización explícita.
- Mantener las descargas remotas deshabilitadas y el lanzador suspendido.
- No versionar credenciales, pesos, videos, imágenes ni resultados privados.

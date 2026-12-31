# Faceswapp Net — índice del proyecto

Pipeline de intercambio facial en PyTorch con entrenamiento propio, render de
video y evaluación. El cómputo pesado se ejecuta en RunPod o GPU local; este
repositorio contiene código, configuración y documentación sin datos privados.

- Guía de uso y CLI: [`README.md`](README.md)
- Reglas operativas para agentes: [`AGENTS.md`](AGENTS.md)
- Auditoría técnica y resultados históricos: [`auditoria_tecnica/`](auditoria_tecnica/)
- Último estado de experimentos: [`e9/CIERRE_E9_E10.md`](e9/CIERRE_E9_E10.md)

## Configuración portable

`configs/config.yaml` usa rutas relativas a la raíz del repositorio y puede
sobrescribirse por línea de comandos (`--config`, `--video`, `--output-dir`,
`--dataset-dir`, `--weights-dir`, `--arc-root`, `--pretrained-dir`,
`--target-video`, `--crop-root`). No se requieren rutas locales ni variables de
entorno.

Directorios por defecto:

- `inputs/people/<persona>/` — fotos originales por persona.
- `inputs/video.mp4` — video de entrada.
- `inputs/crops/{source,target}/` — recortes alineados para investigación.
- `pretrained/` — profesores y modelos auxiliares.
- `models/insightface/` — modelos de InsightFace (`buffalo_l`, inswapper).
- `outputs/` — resultados locales (ignorado por Git).

## Mapa de carpetas

- `dataset_tools/`: organizador, aumento y rembg.
- `video_pipeline/`: procesadores, tracker, configuración y pruebas sin GPU.
- `model/`: SimSwapAE y entrenamiento histórico.
- `model3/`, `model4/`: experimentos E0-E3 y C2.
- `e4/`–`e9/`, `e10/`: experimentos de investigación con profesores congelados.
- `runpod/`: handlers, Dockerfile, pipeline remoto y lanzador suspendido.
- `scripts/`: entradas CLI para preparar dataset, procesar y revisar videos.
- `auditoria_tecnica/`: informes, pruebas y manifiestos de auditoría.

## Comandos de referencia

```bash
python scripts/prepare_dataset.py --people-dir ./inputs/people --output-dir ./outputs/dataset
python scripts/process_video.py --person "persona ejemplo" --video ./inputs/video.mp4 \
  --dataset-dir ./outputs/dataset --weights-dir ./outputs/weights --output-dir ./outputs
python scripts/review_video.py ./outputs/output_swapped.mp4
python3 -B -m unittest discover -s runpod -p 'test_*.py'
python3 -B -m unittest discover -s video_pipeline -p 'test_*.py'
```

Los scripts de investigación aceptan las opciones comunes `--root`,
`--pretrained-dir`, `--arc-root`, `--target-video`, `--crop-root` e
`--inputs-dir`. Consulta `README.md` y los README de cada carpeta.

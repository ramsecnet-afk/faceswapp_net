# Faceswapp Net

Pipeline de intercambio facial en Python/PyTorch con entrenamiento propio,
render de video y utilidades de evaluación. Todo el cómputo pesado está pensado
para ejecutarse en RunPod o en una máquina con GPU; el repositorio incluye la
configuración, el código y documentación técnica, sin datos privados ni pesos.

## Estructura

```
configs/config.yaml          Configuración general con rutas relativas
dataset_tools/               Organización, aumento y fondo removido del dataset
video_pipeline/              Procesamiento y evaluación de videos
model/                       Modelo SimSwapAE, entrenamiento y comparación
model3/ model4/              Experimentos históricos E0-E4/C2
e4/ e5/ e6/ e7/ e8/ e9/ e10/ Experimentos de investigación y auditoría
runpod/                      Handlers serverless, Dockerfile y scripts de pod
scripts/                     Entradas CLI para preparar dataset, procesar y revisar
auditoria_tecnica/           Informes y pruebas de auditoría (histórico)
project_config.py            Utilidades de configuración y resolución de rutas
```

## Inicio rápido

Todos los scripts aceptan `--help`. Las rutas por defecto son relativas a la
raíz del repositorio (`./inputs`, `./outputs`, `./pretrained`, `./models`) y
cualquier ruta puede pasarse por línea de comandos para no depender de rutas
locales ni de variables de entorno.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r runpod/requirements.txt

# 1) Organizar fotos por persona y aumentar el dataset
python scripts/prepare_dataset.py \
  --people-dir ./inputs/people \
  --output-dir ./outputs/dataset \
  --target 200

# 2) Procesar un video con una persona del dataset
python scripts/process_video.py \
  --person "persona ejemplo" \
  --video ./inputs/video.mp4 \
  --dataset-dir ./outputs/dataset \
  --weights-dir ./outputs/weights \
  --output-dir ./outputs \
  --arc-root ./models/insightface

# 3) Revisar el resultado
python scripts/review_video.py ./outputs/output_swapped.mp4 \
  --output-json ./outputs/review.json \
  --arc-root ./models/insightface
```

El archivo `configs/config.yaml` contiene las rutas y parámetros generales.
Puedes editarlo o pasar `--config otra_config.yaml` a los scripts que lo
admiten. Los valores relativos de `base_paths` se resuelven respecto a la raíz
del repositorio.

### Herramientas individuales

```bash
python dataset_tools/organizer.py --people-dir ./inputs/people --output-dir ./outputs/dataset
python dataset_tools/augmenter.py --dataset-dir ./outputs/dataset --target 200
python dataset_tools/aligned_augmenter.py --dataset-dir ./outputs/dataset --target 200
python video_pipeline/processor_aligned.py "persona ejemplo" \
  --video ./inputs/video.mp4 --dataset-dir ./outputs/dataset \
  --weights-dir ./outputs/weights --output-dir ./outputs
python video_pipeline/batch_persons.py \
  --video ./inputs/video.mp4 --dataset-dir ./outputs/dataset \
  --people-dir ./inputs/people --weights-dir ./outputs/weights --output-dir ./outputs
```

El primer script crea la estructura `outputs/dataset/<persona>/{raw,face_crop,
face_aligned_512,face_aligned_112,augmented,png_no_bg}`. El modelo inswapper se
descarga automáticamente en la carpeta `--weights-dir` si falta.

## RunPod

- `runpod/remote_pipeline.sh` ejecuta el pipeline completo dentro de un pod o
  máquina con GPU. Acepta `--in-dir`, `--out-dir` y `--project-dir`.
- `runpod/handler.py` y `runpod/handler_full.py` son handlers serverless; leen
  `configs/config.yaml` (o `--config` al invocarse como script) y rechazan
  descargas remotas.
- `runpod/runpod_faceswap.py` es el lanzador histórico de pods. Por seguridad
  está suspendido de forma intencional mediante una excepción al importarse.
  No eliminarlo sin revisar antes credenciales, tarifas y control de gasto.
- `runpod/facefusion_swap.sh` es una alternativa con FaceFusion; acepta
  `--mode preview|full`, `--source`, `--target`, `--output-dir`, etc.

Nunca se crean recursos facturables automáticamente. Consulta tarifas y saldo
vigentes y obtén autorización explícita antes de lanzar cómputo en la nube.

## Experimentos de investigación (GPU)

Los scripts de `e4/` a `e9/` requieren modelos preentrenados como profesores
(AdaFace, DINOv2, Sapiens2, FaceLandmarker) y datos privados autorizados. Sus
opciones comunes de rutas son:

```bash
--root DIR              # raíz de datos y versiones (por defecto: repositorio)
--pretrained-dir DIR    # carpeta con adaface/, dinov2-large/, seg/ y face_landmarker.task
--arc-root DIR          # modelos insightface (por defecto: ./models/insightface)
--target-video MP4      # video destino autorizado
--crop-root DIR         # recortes source/ y target/
--inputs-dir DIR        # insumos adicionales
```

Ejemplo orientativo:

```bash
PYTHONPATH=model3:e4:e5 python e5/render_final.py song \
  --root /datos/faceswapp --pretrained-dir /modelos/pretrained \
  --arc-root /modelos/insightface --target-video /datos/target.mp4 \
  --out ./outputs/video1_to_2.mp4
```

Las carpetas `resultados/`, `input_faces_gabbie/`, `inputs/`, `outputs/`,
`runpod/logs/`, pesos, videos, imágenes y checkpoints están ignoradas por Git.
Constan en `auditoria_tecnica/` los informes y resultados agregados de la
auditoría técnica.

### Integridad histórica

Los módulos fijados por SHA-256 en `auditoria_tecnica/p0/runtime_p0.py`
(`model3/hybrid_faceswap.py`, `model3/review_video.py`,
`e4/architecture22.py`, `e4/train_e4.py`, `e5/train_joint.py`) se conservan sin
cambios para reproducibilidad de la auditoría. Los entrypoints portables
configuran sus rutas globales con las opciones anteriores. `model3/review_video.py`
conserva una ruta histórica de ejemplo en su función de evaluación original; no
se usa desde los entrypoints portables.

## Pruebas

Pruebas locales sin red, GPU ni dependencias pesadas:

```bash
python3 -B -m unittest discover -s runpod -p 'test_*.py'
python3 -B -m unittest discover -s video_pipeline -p 'test_*.py'
```

Las pruebas de los experimentos y de auditoría requieren el entorno GPU
descrito en `auditoria_tecnica/` y datos autorizados.

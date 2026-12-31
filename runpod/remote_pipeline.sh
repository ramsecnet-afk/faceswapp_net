#!/bin/bash
# Pipeline de procesamiento completo en un pod RunPod o máquina con GPU.
# Los directorios de entrada/salida pueden pasarse con --in-dir y --out-dir.
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
IN_DIR="${IN_DIR:-/workspace/in}"
OUT_DIR="${OUT_DIR:-/workspace/out}"

while [ "$#" -gt 0 ]; do
  case "$1" in
    --in-dir) IN_DIR="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --project-dir) PROJECT_DIR="$2"; shift 2 ;;
    -h|--help)
      echo "Uso: bash runpod/remote_pipeline.sh [--in-dir DIR] [--out-dir DIR] [--project-dir DIR]"
      exit 0
      ;;
    *) echo "Opción desconocida: $1" >&2; exit 2 ;;
  esac
done

echo "=== Faceswapp Net Full Pipeline ==="
echo "GPU:"
nvidia-smi || echo "no nvidia-smi"
echo "Python:"
python3 --version

cd "$PROJECT_DIR"

echo "Instalando deps..."
pip install --quiet --upgrade pip
pip install --quiet onnxruntime-gpu insightface==0.7.3 rembg[gpu] opencv-python-headless Pillow imagehash tqdm pyyaml albumentations torch torchvision --index-url https://download.pytorch.org/whl/cu121 2>&1 | tail -n 10
pip install --quiet gfpgan basicsr facexlib realesrgan 2>&1 | tail -n 5 || echo "gfpgan optional falló, continuando"

python3 -c "from insightface.app import FaceAnalysis; app=FaceAnalysis(name='buffalo_l', providers=['CUDAExecutionProvider']); app.prepare(ctx_id=0, det_size=(640,640)); print('buffalo_l ok')"
python3 -c "from rembg import new_session; new_session('u2net'); print('rembg u2net ok')" || true

mkdir -p outputs/weights outputs/dataset outputs/tb_logs

if [ -d "$IN_DIR/people" ]; then
  PEOPLE_DIR="$IN_DIR/people"
else
  PEOPLE_DIR="$PROJECT_DIR/inputs/people"
fi
if [ -f "$IN_DIR/video.mp4" ]; then
  VIDEO_PATH="$IN_DIR/video.mp4"
else
  VIDEO_PATH="$PROJECT_DIR/inputs/video.mp4"
fi
echo "Personas: $PEOPLE_DIR"
echo "Video: $VIDEO_PATH"

echo "=== Paso 1: Organización con landmarks y alineación (GPU) ==="
python3 dataset_tools/organizer.py --people-dir "$PEOPLE_DIR" --output-dir outputs/dataset --size 512 2>&1 | tee outputs/organizer.log

echo "=== Paso 2: Augmentación por persona (alineada) ==="
python3 dataset_tools/aligned_augmenter.py --dataset-dir outputs/dataset 2>&1 | tee outputs/aligned_augmenter.log

echo "=== Paso 3: Validación dataset ==="
python3 - <<'PY'
import json, pathlib
root = pathlib.Path("outputs/dataset")
stats = {}
for d in sorted(root.iterdir()):
    if not d.is_dir():
        continue
    stats[d.name] = {
        "raw": len(list((d/"raw").glob("*"))),
        "face_crop": len(list((d/"face_crop").glob("*"))),
        "aligned_512": len(list((d/"face_aligned_512").glob("*"))),
        "aligned_112": len(list((d/"face_aligned_112").glob("*"))),
        "augmented": len(list((d/"augmented").glob("*"))),
        "png_no_bg": len(list((d/"png_no_bg").glob("*"))),
        "debug": len(list((d/"debug_landmarks").glob("*"))),
    }
print(json.dumps(stats, indent=2))
with open(root / "dataset_aligned_stats.json", "w") as f:
    json.dump(stats, f, indent=2)
PY

echo "=== Paso 4: Entrenamiento con video por step/epoch ==="
python3 model/train_with_video.py --dataset-dir outputs/dataset --output-dir outputs 2>&1 | tee outputs/train_video.log || \
python3 model/train.py --dataset-dir outputs/dataset --weights-dir outputs/weights 2>&1 | tee outputs/train.log || echo "train opcional falló, continuando"

echo "=== Paso 5: Procesamiento video por cada persona (batch) ==="
python3 video_pipeline/batch_persons.py --dataset-dir outputs/dataset --people-dir "$PEOPLE_DIR" --video "$VIDEO_PATH" --output-dir outputs --weights-dir outputs/weights 2>&1 | tee outputs/batch_videos.log

echo "=== Paso 5b: Fallback single video si batch falló ==="
if ! ls outputs/swapped_*.mp4 >/dev/null 2>&1; then
  FIRST_PERSON="$(ls -1 outputs/dataset 2>/dev/null | head -n 1 || true)"
  if [ -n "$FIRST_PERSON" ]; then
    python3 video_pipeline/processor_aligned.py "$FIRST_PERSON" --video "$VIDEO_PATH" --dataset-dir outputs/dataset --output-dir outputs --weights-dir outputs/weights 2>&1 | tee outputs/video_process.log || \
    python3 video_pipeline/processor.py "$FIRST_PERSON" --video "$VIDEO_PATH" --dataset-dir outputs/dataset --output-dir outputs --weights-dir outputs/weights 2>&1 | tee outputs/video_process.log
  fi
fi

echo "=== Paso 6: Review videos ==="
for mp4 in outputs/swapped_*.mp4; do
  if [ -f "$mp4" ]; then
    echo "Review $mp4"
    python3 scripts/review_video.py "$mp4" 2>&1 | tee -a outputs/review_batch.log || true
  fi
done

echo "=== Paso 7: TensorBoard logs finales ==="
ls -R outputs/tb_logs | head -n 100
ls -lh outputs/*.mp4 outputs/*.json 2>/dev/null | head -n 20 || true

echo "=== Empaquetando resultados para descarga ==="
mkdir -p "$OUT_DIR"
cp -r outputs "$OUT_DIR/" 2>/dev/null || true
tar -czf "$OUT_DIR/faceswapp_net_results.tar.gz" -C "$PROJECT_DIR" outputs 2>/dev/null || true
ls -lh "$OUT_DIR/"
echo "Archivos finales:"
ls -lh "$OUT_DIR"/outputs/*.mp4 2>/dev/null || true
echo "--- training videos ---"
ls -lh "$OUT_DIR"/outputs/training*.mp4 2>/dev/null || true
echo "--- swapped per persona ---"
ls -lh "$OUT_DIR"/outputs/swapped*.mp4 2>/dev/null || true
echo "--- tb_logs ---"
ls -R "$OUT_DIR"/outputs/tb_logs 2>/dev/null | head -n 80 || true

echo "FULL_PIPELINE_DONE"

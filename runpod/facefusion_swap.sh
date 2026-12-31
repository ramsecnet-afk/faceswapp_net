#!/bin/bash
# Ejecuta FaceFusion (face_swapper + face_enhancer) en un pod o máquina con GPU.
#
# Uso:
#   bash runpod/facefusion_swap.sh --mode preview \
#       --source ./inputs/source.jpg --target ./inputs/target.mp4 --output-dir ./outputs/facefusion
set -euo pipefail

MODE="preview"
JOB_DIR="$(pwd)/facefusion_job"
SOURCE=""
TARGET=""
OUTPUT_DIR=""
OUTPUT_NAME=""
FACE_FUSION_DIR="$(pwd)/.facefusion"
FACE_FUSION_TAG="3.10.1"

while [ "$#" -gt 0 ]; do
  case "$1" in
    preview|full) MODE="$1"; shift ;;
    --mode) MODE="$2"; shift 2 ;;
    --job-dir) JOB_DIR="$2"; shift 2 ;;
    --source) SOURCE="$2"; shift 2 ;;
    --target) TARGET="$2"; shift 2 ;;
    --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
    --output-name) OUTPUT_NAME="$2"; shift 2 ;;
    --facefusion-dir) FACE_FUSION_DIR="$2"; shift 2 ;;
    --facefusion-tag) FACE_FUSION_TAG="$2"; shift 2 ;;
    -h|--help)
      echo "Uso: bash runpod/facefusion_swap.sh [preview|full] --source IMG --target MP4 [--output-dir DIR] [--job-dir DIR] [--output-name NAME]"
      exit 0
      ;;
    *) echo "Argumento desconocido: $1" >&2; exit 2 ;;
  esac
done

SOURCE="${SOURCE:-$JOB_DIR/source.jpg}"
TARGET="${TARGET:-$JOB_DIR/target.mp4}"
OUTPUT_DIR="${OUTPUT_DIR:-$JOB_DIR/results}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export PIP_BREAK_SYSTEM_PACKAGES=1

mkdir -p "$OUTPUT_DIR"
if [ ! -s "$SOURCE" ] || [ ! -s "$TARGET" ]; then
  echo "Faltan insumos: source=$SOURCE target=$TARGET" >&2
  exit 2
fi

if [ ! -d "$FACE_FUSION_DIR" ]; then
  git clone --depth 1 --branch "$FACE_FUSION_TAG" \
    https://github.com/facefusion/facefusion.git "$FACE_FUSION_DIR"
fi
cd "$FACE_FUSION_DIR"
if [ ! -f "$FACE_FUSION_DIR/.facefusion_ready" ]; then
  python -m pip install --quiet --upgrade pip wheel
  grep -v '^onnxruntime==' requirements.txt > /tmp/facefusion-requirements.txt
  python -m pip install --quiet -r /tmp/facefusion-requirements.txt onnxruntime-gpu==1.32.0
  python -c "import onnxruntime as c, cv2, numpy as n; print('deps', c.__version__, c.get_available_providers(), cv2.__version__, n.__version__)"
  touch "$FACE_FUSION_DIR/.facefusion_ready"
fi

if [ "$MODE" = preview ]; then
  OUTPUT="${OUTPUT_NAME:-$OUTPUT_DIR/preview_10s.mp4}"
  EXTRA=(--trim-frame-start 0 --trim-frame-end 300 --output-video-preset veryfast)
elif [ "$MODE" = full ]; then
  OUTPUT="${OUTPUT_NAME:-$OUTPUT_DIR/swap_full.mp4}"
  EXTRA=(--output-video-preset veryfast)
else
  echo "Modo desconocido: $MODE" >&2
  exit 2
fi

python facefusion.py headless-run \
  --source-paths "$SOURCE" \
  --target-path "$TARGET" \
  --output-path "$OUTPUT" \
  --processors face_swapper face_enhancer \
  --face-detector-model retinaface \
  --face-detector-size 640x640 \
  --face-selector-mode one \
  --face-selector-order large-small \
  --face-swapper-model inswapper_128_fp16 \
  --face-enhancer-model gfpgan_1.4 \
  --face-enhancer-blend 80 \
  --face-enhancer-weight 0.5 \
  --face-mask-types box \
  --face-mask-blur 0.3 \
  --execution-providers cuda \
  --execution-thread-count 4 \
  --output-video-encoder libx264 \
  --output-video-quality 92 \
  --output-audio-encoder aac \
  --output-audio-quality 100 \
  --output-audio-volume 100 \
  --temp-frame-format jpeg \
  "${EXTRA[@]}" \
  --log-level info

echo "OUTPUT=$OUTPUT"

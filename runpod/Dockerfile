FROM runpod/pytorch:2.2.0-py3.10-cuda12.1.1-devel-ubuntu22.04

WORKDIR /workspace

# System deps
RUN apt-get update && apt-get install -y \
    ffmpeg libgl1 libglib2.0-0 libsm6 libxext6 \
    && rm -rf /var/lib/apt/lists/*

# Python deps
COPY runpod/requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir insightface onnxruntime-gpu rembg[gpu] gfpgan albumentations torchmetrics tensorboard tqdm pyyaml imagehash Pillow opencv-python-headless

# Pre-download weights (opcional, cache en imagen para ahorrar tiempo)
RUN mkdir -p /workspace/weights && \
    python3 -c "from rembg import new_session; new_session('u2net')" || true

COPY . /workspace

# Handler serverless
CMD ["python3","-u","runpod/handler.py"]

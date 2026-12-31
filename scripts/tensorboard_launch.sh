#!/bin/bash
# Lanzar tensorboard para ver estadísticas
LOGDIR="./outputs/tb_logs"
echo "TensorBoard en http://localhost:6006 logdir $LOGDIR"
tensorboard --logdir "$LOGDIR" --host 0.0.0.0 --port 6006

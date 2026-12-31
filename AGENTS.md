# Faceswapp Net

## Operación y verificación

- Procesar material audiovisual solo en Runpod o GPU autorizada; localmente, transferir y consultar resultados. Para cómputo nuevo, confirmar tarifa y saldo en vivo y obtener autorización explícita antes de crear recursos. Los topes históricos de gasto y el cierre del pod están documentados en `e9/CIERRE_E9_E10.md` y `auditoria_tecnica/ESTADO_CIERRE_20261231.md`.
- `runpod/runpod_faceswap.py` está suspendido intencionalmente y `runpod/handler{,_full}.py` no deben habilitarse en producción sin revisar presupuesto y seguridad. La comprobación local sin red ni GPU es `python3 -B -m unittest discover -s runpod -p 'test_*.py'`; la del pipeline de video es `python3 -B -m unittest discover -s video_pipeline -p 'test_*.py'`.
- Las rutas se configuran en `configs/config.yaml` o con `argparse` (`--config`, `--video`, `--dataset-dir`, `--weights-dir`, `--arc-root`, `--pretrained-dir`, `--crop-root`, `--target-video`, `--root`). Evitar volver a introducir rutas locales fijas o variables de entorno personales en el código. En scripts de investigación, `PYTHONPATH=model3:e4:e5` (y `auditoria_tecnica/p0:e9` para E9); seguir el README de cada carpeta.

## Entradas y resultados

- E9 es el último entrenamiento (`e9/train.py`); para render usar la EMA seleccionada en `best.pt`, y para reanudar usar `latest.pt`. `e9/render.py` y `e9/compare_song.py` verifican la salida por separado. E10 (`e10/bench.py`) mide inferencia sintética, no rendimiento del render completo.
- E5 comparte arquitectura y utilidades con `e4/` y `model3/`. En una corrida nueva, `e5/prepare_all.py` genera `version5/all_data.npz` para `train_joint.py`; después, `render_final.py` y `evaluate_final.py` reciben `song` o `reverse`. Usar el `PYTHONPATH` y las rutas de modelos configuradas por CLI. En el híbrido histórico de `model/`, el criterio invertido eligió la primera época como `best.pt`; el video de referencia usó `latest.pt`. Para esa base, comparar con `model/compare_checkpoints.py` y evaluar el compuesto con `model/review_video.py`.
- Separar corridas en `resultados/`, conservar manifiestos y hashes, y verificar el audio copiado contra el original. No usar `outputs/tb_logs` simulados ni videos de prueba como evidencia. No inferir generalización a partir de la misma toma.
- Cinco módulos históricos están fijados por SHA-256 en `auditoria_tecnica/p0/runtime_p0.py` (`model3/hybrid_faceswap.py`, `model3/review_video.py`, `e4/architecture22.py`, `e4/train_e4.py`, `e5/train_joint.py`). No modificarlos sin una estrategia explícita de compatibilidad y verificación.

## Material privado

- Para evaluaciones nuevas, usar identidades sintéticas o material con autorización documentada. No visualizar ni mostrar videos o recortes privados de origen; las hojas de revisión solo usan cuadros del destino permitido.
- Para ampliar datasets o entrenar con fotos, exigir 200 originales web distintos y verificados por persona antes de aumentar, con meta de 1000 imágenes totales. Registrar procedencia y separar candidatos; referencias locales, duplicados y variantes no cuentan para los 200. No enviar fotos a buscadores.
- Auditoría externa: solo código con rutas y nombres anonimizados, métricas agregadas y pruebas. Excluir historiales, credenciales, audiovisuales, recortes, embeddings y pesos.

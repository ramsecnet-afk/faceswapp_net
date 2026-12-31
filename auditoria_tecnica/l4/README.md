# Reinicio con actualizaciones sintéticas · L4 · 31 dic 2026

En `ilmc3p8pk8ss8q` se usó Python 3.12.3, entorno `venv2` con paquetes del sistema, 13 versiones directas y seis hashes verificados por `runtime_p0`. Inventario: [l4-packages.txt](l4-packages.txt). `pip check` indica que `nixl==1.5.2` pide `nixl-cu12`; la imagen trae `nixl-cu13==1.5.2`. No se sustituyó CUDA. Falta una instalación aislada con hashes de ruedas.

## Profesores

Los hashes de los pesos coinciden con los publicados en las revisiones descargadas ([registro](teachers.sha256)). No se dispone de hashes históricos para probar equivalencia con el pod anterior.

- [DINOv2-large](https://huggingface.co/facebook/dinov2-large/tree/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c): `config.json` y `model.safetensors`.
- [AdaFace ViT Base KPRPE WebFace12M](https://huggingface.co/minchul/cvlface_adaface_vit_base_kprpe_webface12m/tree/daefd5012d369588bd214fbaf4cc6b1d286e7066): `models/**/*.py` salvo `setup.py`, `pretrained_model/model.yaml` y `model.pt`. Aplicar `adaface-no-autoinstall.patch` con `patch -p0` desde la raíz del profesor. La instalación automática de RPE cambiaba el directorio y rompía la carga relativa. Se usa la alternativa integrada. Revisar condiciones del conjunto de entrenamiento antes de uso adicional.

## Evidencia

- [P0](suite.log): 16/16. [Video](video.log): 5/5. [Informe](synthetic_report.json): 80 procesados y 10 omitidos, AAC idéntico y diferencia máxima de tiempos 0 s.
- [Reinicio](replay2.log): 1/1. [Continuo](continuous.json) y [restaurado](restored.json) idénticos salvo PID. Semilla 20261231, lote 2 por sentido. Ocho actualizaciones Adam de G y D, EMA y checkpoint tras tres. Los cinco pasos siguientes reproducen índices, pérdidas, gradientes y hashes de G/D/EMA y ambos Adam. Errores de ablación DINO: 1,28014e-5 y 9,85205e-6.
- El diagnóstico original falló la nueva prueba con `0 == 3` actualizaciones. El primer intento con actualizaciones en posiciones 1–8 encontró `adv` nula por la rampa de `e4/train_e4.py:299`. Para probar ambas redes activas se eligieron posiciones 197–204. Son ocho actualizaciones desde pesos aleatorios. Quedan pendientes el calentamiento real, la selección, las particiones y el entrenamiento E9.

## Repetición en Runpod

Desde una carpeta nueva bajo `/workspace/custom_swap`, copiar `trainer.py`, `runtime_p0.py`, `continuation.py`, `contracts.py` y `constraints-pod*.txt` de `auditoria_tecnica/p0`, más `updates.patch` y `test_updates.py` de esta carpeta. Con las fuentes históricas y profesores en sus rutas de P0:

```sh
patch --batch --fuzz=0 -p0 < updates.patch
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
../venv2/bin/python -m pytest test_updates.py -q
```

Conservar P0 sin parche para sus pruebas originales. No se transfirieron datos privados de entrenamiento ni se generaron imágenes de personas.

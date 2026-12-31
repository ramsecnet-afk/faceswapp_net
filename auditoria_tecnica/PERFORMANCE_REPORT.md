# Rendimiento con tensores sintéticos

**En inferencia de una imagen 256², FP32 registró 3,433 ms y autocast BF16 3,684 ms de mediana.** Para esa carga, el ensayo no permite recomendar BF16 por velocidad. El resultado histórico de entrenamiento con lote 8 mide otra operación.

## Entorno observado

NVIDIA RTX PRO 4000 Blackwell, 25.153.044.480 bytes de VRAM visibles; CUDA 13.2, cuDNN 92600, torch 2.15.0+cu132, Python 3.12.3. CPU AMD EPYC 7443 24-Core Processor. Afinidad de 48 CPU lógicas, cuota del contenedor `765000/100000` equivalente a 7,65 CPU, RAM limitada a 24.000.000.000 bytes; el host informó 134.906.814.464 bytes. Dos hilos de PyTorch. No se deduce exclusividad del dispositivo.

## Protocolo y resultados

`CODE_METRICS.json → synthetic.bench` incluye las 15 muestras por caso. Semilla 20261231, pesos aleatorios en modo evaluación, `inference_mode`, lote 1 y entradas ya residentes en GPU. Ocho calentamientos, 15 bloques de diez invocaciones, reloj de pared y sincronización CUDA al terminar cada bloque. En cada caso se reinicia el contador de pico, no el proceso. Cada muestra es un promedio por llamada; el intervalo es mínimo–máximo de esos promedios.

| Caso | Mediana ms | Intervalo ms | CPU proceso % | RSS final MiB | Pico asignado MiB | Incremento MiB | Reservado final MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| G 256 FP32 | 3,433 | 3,248–3,627 | 97,1 | 1.675 | 201,5 | 102,3 | 276 |
| G 256 BF16 | 3,684 | 3,260–4,332 | 97,8 | 1.912 | 193,5 | 94,3 | 276 |
| D 176 BF16 | 1,859 | 1,799–2,369 | 98,4 | 1.964 | 137,8 | 38,6 | 276 |
| G 512 BF16 | 9,299 | 9,012–9,576 | 96,8 | 1.972 | 478,3 | 376,1 | 592 |
| Producto 2048² FP32 | 0,899 | 0,886–0,913 | 103,4 | 1.972 | 166,2 | 48,0 | 592 |
| Mismo producto y lectura escalar | 0,924 | 0,915–1,223 | 96,8 | 1.972 | 166,2 | 48,0 | 592 |

CPU: 100 % representa un núcleo lógico. RSS incluye bibliotecas y asignaciones persistentes. El incremento corresponde al pico de tensores respecto a la base después del calentamiento. La memoria reservada por el asignador puede permanecer disponible para reutilización. Estas diferencias no demuestran una fuga.

En 19 lecturas de `nvidia-smi` durante la serie, utilización GPU mínima/mediana/máxima de 3/96/99 %, memoria global 628/946/946 MiB y potencia 23,73/109,30/145,93 W. Son muestras globales del dispositivo. El intervalo de sondeo incluye 150 ms más la duración del comando. No se asignan a un bloque particular.

## Hallazgos medidos y límites

| ID · prioridad · estado | Archivo, línea y símbolo | Descripción y evidencia | Impacto | Recomendación | Verificación |
|---|---|---|---|---|---|
| P01 · P2 · medido | `e4/architecture22.py:141–155`, `Generator.forward` | Al duplicar el lado con BF16 el tiempo mediano pasó de 3,684 a 9,299 ms y el incremento de memoria de 94,3 a 376,1 MiB. | 2,52× de latencia y 3,99× de memoria incremental en este ensayo. | Presupuestar por resolución y lote; medir calidad con entradas nativas antes de elegir. | Repetir en orden alterno con procesos limpios y formas idénticas por caso. |
| P02 · P2 · medido | `e4/architecture22.py:114–119,146–147`, `Generator.forward` | En una segunda pasada BF16/256, los mayores tiempos medianos entre hijos directos fueron `up512` 0,530 ms y `attention` 0,516 ms. `fuse64` dio 0,390 ms. | Candidatos para perfilado; los MAC por sí solos no predicen tiempo. | Inspeccionar interpolación, convolución y atención por operador antes de cambiar arquitectura. | Comparar eventos con una traza sin hooks. Medir tiempo completo tras cada cambio. |
| P03 · P2 · medido | `e4/benchmark22.py:17–59`, `measure`; `e4/architecture22.py:141`, `Generator.forward` | Histórico: FP32 187,911 y BF16 125,197 ms/paso con lote 8, optimizadores y gradientes. Ahora BF16 tardó 7,3 % más en inferencia 256/B1 con intervalos solapados. | Transferir la ventaja histórica a inferencia sería injustificado. | Publicar líneas base por modo, lote y precisión. | Medir órdenes aleatorios, varias semillas y diferencias numéricas pareadas. |
| P04 · P1 · pendiente de medición | `e5/train_joint.py:317–322,440–485,604`, `main`; `e5/render_final.py:94–152`, `render_song` | Se registran tiempo agregado y diagnósticos. No hay desglose simultáneo de transferencias, profesores, cálculo de normas, inferencia, composición y codificación. | Se desconoce el cuello de botella del pipeline real. | Instrumentar fases separadas y medir esperas del decodificador y codificador con un clip sintético. | Contrastar tiempo extremo a extremo frente a fases solapadas, throughput, p50/p95 y máximos de RAM/VRAM. |

Para P02 se usaron eventos CUDA antes y después de cada hijo directo, con 12 calentamientos, cinco iteraciones instrumentadas descartadas y 30 medidas. Los hooks añaden trabajo y las concatenaciones entre módulos quedan fuera. No se suman medianas para estimar el total. La lectura escalar de H11 usa un producto matricial genérico como control; no reproduce el coste de las pérdidas. Quedan sin medir el backward completo, la carga sostenida de una época y los picos de modelos auxiliares. El benchmark histórico `resultados/rwyek7agno1aai/version4/benchmark22.json` se consultó sin volver a ejecutarlo.

## Reproducción sin entrenamiento

En una copia temporal del código, con `CODE_METRICS.json` en la raíz y `model`, `model3`, `model4`, `e4`–`e8` presentes, extraer los programas incluidos en el JSON. Ejecutar en el pod con el entorno base. `bench.py` instancia pesos aleatorios, evalúa la conectividad de pérdidas sintéticas y realiza los microbenchmarks. `events.py` mide módulos. `tests.py` sirve al informe de pruebas. No invocar `e4/benchmark22.py`: el histórico contiene pasos de optimizador.

```bash
PY=/workspace/custom_swap/venv2/bin/python
export PYTHONPATH="$PWD/model3:$PWD/e4:$PWD/e5:/workspace/pretrained/adaface"
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
"$PY" - <<'PY'
from pathlib import Path
import json
scripts = json.loads(Path("CODE_METRICS.json").read_text())["synthetic"]["scripts"]
for filename in ("bench.py", "events.py", "tests.py"):
    with Path(filename).open("x") as output:
        output.write(scripts[filename])
PY
"$PY" bench.py
"$PY" events.py > events.json
```

Los resultados nuevos se escriben en `bench.json` y `events.json` de esa copia. Los tiempos dependen del dispositivo, versión y carga. `scan.py`, también incorporado en el JSON, es el generador del inventario: necesita los archivos auxiliares de la comparación, llamadas y métricas históricas; no interviene en la repetición de los microbenchmarks.

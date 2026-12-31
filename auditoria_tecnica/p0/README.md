# P0 · Verificación de gradientes y métricas

31 dic 2026. Extensión del [informe técnico](../AUDITORIA_TECNICA.md). La corrección está aislada en `contracts.py`; ningún entrenador histórico la importa. Los 78 archivos del inventario original conservaron su SHA-256. No se entrenó ni se cargaron checkpoints de participantes.

## Entorno del diagnóstico

`runtime_p0.py:21–57` valida cinco fuentes históricas y `controlled/weights.json` por SHA-256, comprueba los módulos ya cargados y limita la precedencia de `model3`, `e4` y `e5` al momento de importarlos. Las utilidades `FloatHead` y `norm` quedan compartidas entre el ensayo y el entrenador. `constraints-pod.txt` fija 13 versiones visibles en el pod; `constraints-pod-full.txt` enumera 236 nombres normalizados con versiones resueltas por `importlib.metadata` (incluye metadata duplicada de `pip` y `flatbuffers` entre capas del entorno). Faltan hashes de ruedas y una prueba de instalación limpia. Las rutas de los profesores y el código histórico siguen siendo las del pod. `continuation.py:39–47` rechaza índices pendientes negativos, repetidos, fuera de rango o con tipo o dimensión incorrectos antes de cargar pesos; las seis pruebas adversariales inicialmente fallaron contra el código previo.

Los resultados de cada fase corresponden a su revisión. Para repetir con la revisión actual, usar todos los archivos `.py`, `constraints-pod.txt`, `constraints-pod-full.txt` y `coverage.ini` de esta carpeta, sin copiar JSON previos. El benchmark de remuestreo está separado en [benchmarks](../benchmarks/README.md). Las referencias de línea y conteos de pruebas históricos se conservan por fase. Véanse las instrucciones al final.

## Reinicio entre procesos · entrenador de diagnóstico

`trainer.py:91` integra ambas direcciones, la pérdida del crítico con salidas separadas del generador, las nueve pérdidas de G y la retropropagación completa. Se ejecuta con tensores sintéticos, redes G/D aleatorias, EMA inicial, profesores congelados y BF16 con `final_conv` FP32. No ejecuta `optimizer.step()` ni actualizaciones EMA. Los estados de Adam son artificiales, con momentos en el primer parámetro de cada red. Los números 199–201 representan posiciones del calendario, no iteraciones de entrenamiento acumuladas.

`test_restart.py:11` inicia dos procesos por configuración. El primero prepara el estado en 199, guarda y sigue; el segundo arranca con otra semilla y restaura antes de 200. Se comparan pesos y buffers por SHA-256, índices, muestras aleatorias, pérdidas, normas y hashes de los gradientes completos antes del recorte. DINO interviene en 200 y se omite en 201.

| Semilla / lote por sentido | Norma DINO en última convolución | Error de ablación | Pasos reproducidos exactamente |
|---|---:|---:|---:|
| 20261231 / 2 | 0,224208 | 2,0145e−5 | 2/2 |
| 37 / 4 | 0,333778 | 9,7541e−6 | 2/2 |

El [control inicial](restart_baseline.json), sin las medidas deterministas suficientes, mostró variación de la norma global de G de hasta 5,465e−5 en términos relativos. `torch.use_deterministic_algorithms(True)` señaló que `upsample_bilinear2d_aa_backward_out_cuda` no tenía implementación determinista en este entorno. `ReplayAda` (`trainer.py:29`) realiza los dos remuestreos antialias de la vista de identidad en la CPU del pod y mantiene la red en CUDA. Se añadieron algoritmos deterministas y `CUBLAS_WORKSPACE_CONFIG=:4096:8`. Con esa combinación, una primera pasada del reinicio coincidió exactamente; está preservada en [restart_strict.json](restart_strict.json).

Al ampliar la suite, la coincidencia no fue estable. El [primer fallo conservado](first_failure.json) mostró diferencias de hash y de norma global de G con una variación relativa de 9,93e−6, mientras las pérdidas y las normas de la última capa coincidían. Una prueba posterior que forzó atención con backend matemático también falló en la misma comprobación. Finalmente se desactivó el paralelismo multihilo de Autograd durante la ejecución (`trainer.py:192`, `set_multithreading_enabled(False)`): pasó la suite completa y las dos configuraciones coincidieron exactamente, incluidos los hashes de G y D en el [informe final](restart.json). No se aisló el mecanismo interno de la variación; el arreglo probado cambia serialización y coste. `restart_strict.json` documenta la fase previa y no la reproducibilidad final.

Resultado actual: **16 pruebas aprobadas en 50,80 s** sin instrumentación; 16 aprobadas en 86,73 s con cobertura completa. Pyright y Ruff F/B/I/E4/E7/E9 sin hallazgos. Quedan por comprobar estados aprendidos de Adam, una trayectoria de optimización y la variación entre configuraciones, que cambian semilla y lote a la vez.

### Cobertura

La [cobertura completa](coverage_full.json) terminó con `coverage 7.16.2` instalado solo en una carpeta temporal del pod: 16 pruebas en 86,73 s, **72,07 %** combinado (281/395 sentencias, 70/92 ramas). Se combinaron cinco archivos, incluidos los procesos hijos de reinicio.

| Archivo | Sentencias | Ramas | Cobertura combinada |
|---|---:|---:|---:|
| `trainer.py` | 153 | 22 | 98,29 % |
| `runtime_p0.py` | 44 | 14 | 96,55 % |
| `continuation.py` | 35 | 14 | 95,92 % |
| `contracts.py` | 56 | 28 | 90,48 % |
| `probe.py` | 95 | 10 | 0 % (no invocado por pytest) |
| `compare.py` | 12 | 4 | 0 % (script manual) |

La primera medición unitaria, con 14 pruebas (`-k "not restart"`), dio 36 % y quedó en [coverage_unit.json](coverage_unit.json); incluía `trainer.py`, `probe.py` y `compare.py` en 0 %. El benchmark independiente [resize.py](../benchmarks/resize.py) midió 2,29–12,97 ms adicionales por vista en CPU frente a GPU en configuraciones acotadas; no es coste del paso completo. El benchmark [serializado](../benchmarks/README.md) se describe aparte.

Repetición de la cobertura completa: copiar todos los `.py` actuales y `coverage.ini`, exportar `DIAG_ROOT` al directorio, `COVERAGE_RCFILE=$DIAG_ROOT/coverage.ini`, `PYTHONPATH=$DIAG_ROOT/tools` y `COVERAGE_FILE=$PWD/.coverage.full`, activar `P0_COVERAGE=1` y ejecutar `"$PY" -m coverage run -m pytest -q -p no:cacheprovider`; después `coverage combine`, `coverage json -o coverage_full.json` y `coverage report`.

## Continuación · precisión mixta y restauración

`continuation.py:13` integra la rama corregida en el ensayo independiente con el calendario E5: cada cuarto paso y hasta dos ejemplos por dirección. Se comprueba que el paso 201 omite el cálculo y que el 200 propaga por ambas ramas. `runtime_p0.py:64`, `FloatHead`, permite ejecutar `final_conv` completo en FP32 IEEE dentro del generador bajo autocast BF16. `compare.py` compara tres políticas con la misma semilla y rampa. Las pérdidas y los profesores se evalúan fuera del autocast de G y D.

| Política | Error relativo de suma | Error relativo de ablación DINO | Norma DINO |
|---|---:|---:|---:|
| FP32 | 4,640e−7 | 2,164e−5 | 0,289669 |
| BF16 | 2,992e−3 | 0,148274 | 0,290248 |
| BF16 con `final_conv` FP32 | 5,103e−7 | 2,253e−5 | 0,290435 |

[Ensayo inicial](precision.json) y [repetición tras ajustes de tipos](precision_final.json). Las nueve contribuciones se mantuvieron finitas y distintas de cero. Los límites de referencia FP32 se mantuvieron en 1e−4 y 1e−3. BF16 los superó. El error mide la diferencia entre la resta de dos gradientes totales y la contribución aislada dentro de cada modo. No mide distancia entre modelos, calidad visual ni error en capas anteriores. Usar la salida FP32 como control para esta capa. Quedan pendientes otras semillas, lotes y mediciones de coste.

`test_continuation.py:25` guarda y restaura dos `Stream` de E5 con sobrantes, RNG Python/NumPy/PyTorch CPU y CUDA, tres módulos lineales que representan G/D/EMA, estado Adam construido y metadatos. Tras avanzar ocho lotes y alterar estados, recuperó exactamente los índices y pérdidas de los ocho lotes en el mismo proceso. No hubo pasos de optimizador. Faltan reinicio en otro proceso y verificación de una trayectoria con estados reales.

`"$R/venv2/bin/python" compare.py` crea `precision.json`. Resultado de esta fase: 7 pruebas aprobadas, Pyright sin errores ni advertencias y Ruff F/B/E4/E7/E9 limpio. Ruff I informó diferencias de orden de imports en cuatro archivos al tratar la copia temporal como raíz.

## P0.1 · Pérdida perceptual

**Problema reproducido:** `e5/train_joint.py:426–435`, `e6/train_refine.py:313–320` y `e7/train_fidelity.py:311–318` evaluaban las predicciones dentro de `no_grad`. El escalar permanece en el total, pero no aporta derivada a G.

**Cambio probado:** `contracts.py:10`, `paired_gram`, exige profesor congelado y en evaluación. Solo las referencias se calculan dentro de `no_grad`. La predicción concatenada conserva el grafo. Cada rama se empareja con su referencia antes de ponderar. `test_contracts.py:20` verifica el caso 70:30 mediante diferencias finitas centrales en FP64 con profesor sintético, `eps=1e-6`, `atol=1e-6`, `rtol=1e-4`. También comprueba la ausencia de gradientes en referencias y profesor.

En el ensayo CUDA con DINOv2 ViT-L/14 real, el escalar ponderado por dirección 50:50, antes de multiplicar por 2,25, fue **0,0650208741** tanto en el control desconectado como en la variante diferenciable. Las normas de la derivada ponderada respecto de las imágenes generadas fueron 0,00300112 y 0,00267976. Cero parámetros congelados acumularon gradientes.

## P0.2 · Aporte de cada término

`probe.py:15`, `check`, ejecuta G y D aleatorios de `architecture22`, AdaFace y DINO congelados, lote de dos tensores RGB sintéticos de 256² por dirección, semilla 20261231, máscaras geométricas y rampa adversarial en el paso teórico 200. Se usa la receta E5 en FP32, sin optimizadores. El ensayo recompone las fórmulas en código separado; no ejecuta `train_joint.main`. Para expresión se mantiene fijo el coeficiente calculado a partir de las normas, como en E5.

| Término | Peso | Norma ponderada respecto de `G.final_conv[1].weight` |
|---|---:|---:|
| Adversarial | 0,12 | 0,045516 |
| Fondo L1 | 1,853359 | 1,159468 |
| SSIM | 0,825 | 0,240261 |
| Color | 5,442347 | 2,776098 |
| Baja frecuencia | 1,094026 | 3,149936 |
| Identidad | 3,3 | 6,327218 |
| Expresión | 11,383853 | 1,265444 |
| Reconstrucción propia | 5 | 3,215944 |
| DINO | 2,25 | 0,289669 |

Las nueve derivadas fueron finitas y no nulas. `contracts.py:34`, `gradients`, distingue desconexión, cero y no finitud. Solo recibe términos activos. En este ensayo todos estuvieron presentes. Una norma cero puede ser legítima para una máscara vacía o una rampa inactiva. Las normas no se suman como escalares; se comparan los vectores.

| Comprobación | Umbral original | Ensayo 1 | Réplica |
|---|---:|---:|---:|
| `‖g_total − Σg_i‖ / ‖g_total‖` | < 1e−4 | 4,641e−7 | 4,641e−7 |
| `‖g_total − g_sin_DINO − g_DINO‖ / ‖g_DINO‖` | < 1e−3 | 2,161e−5 | 2,172e−5 |

`probe.py:95–109` calcula los controles sobre un único grafo y fija el peso DINO a cero en la ablación. Dos procesos independientes pasaron. Diferencia máxima entre normas individuales: 4,02e−9. La réplica fue numéricamente cercana; no se afirma identidad bit a bit. [Resultado del primer ensayo aceptado](probe.json).

### Controles fallidos conservados

1. **D aleatorio recién construido en evaluación** (`e4/architecture22.py:158–166`, `PatchDiscriminator`; `probe.py:54–63`). Norma adversarial aproximada 6,75×10⁷ frente a 0,289 de DINO; error relativo de ablación 26,37. Al restar gradientes grandes se perdió precisión. Se inicializaron los vectores de normalización espectral con cuatro pasadas sin gradientes en la instancia temporal, siguiendo la secuencia real/falsa de `e5/train_joint.py:342–349`. No se actualizaron pesos. Este problema del montaje no demuestra un fallo en el entrenamiento histórico.
2. **Convolución TF32 con D inicializado.** Error de suma 4,55e−5 y de ablación 1,866e−3, superior al límite. El pod informó `cudnn.conv.fp32_precision=tf32`. Se cambió solo esta opción a `ieee` dentro del proceso de prueba y se mantuvieron ambos límites. Para futuras regresiones, usar el control IEEE y medir BF16 por separado. No se ha establecido una tolerancia para BF16.

## P0.3 · Métricas con denominadores explícitos

`contracts.py:55`, `paired_metrics`, exige longitudes iguales y un eje temporal previamente alineado. Devuelve la intersección finita, el total, los índices válidos, los positivos y negativos originales, MAE, correlación, sensibilidad y tasa de falsos cierres. Devuelve `None` para denominador cero o correlación constante y rechaza una intersección vacía. `test_contracts.py:63,75` comprueba pérdidas de observaciones diferentes en cada variante y los casos indefinidos.

Para cada checkpoint seleccionado históricamente se recalculó `forward_source − 0,5 × (forward_target + self_forward + background_forward)` con `history[best_epoch−1].monitor[best_kind]` en `resultados/*/version{5,6,7,8}/metrics.json`. La expresión se muestra aparte porque el score la omite. El monitor registra 104 ejemplos, 52 por sentido.

| Modelo | Época EMA | Puntuación 1→2 ↑ | Error de expresión frontal ↓ |
|---|---:|---:|---:|
| E5 | 28 | 0,707740 | 0,019835 |
| E6 | 1 | 0,707231 | 0,019372 |
| E7 | 1 | 0,704494 | 0,019840 |
| E8 | 15 | 0,766363 | 0,028743 |

E8 obtiene la mayor puntuación y el mayor error de expresión. Estos datos proceden de sondas de entrenamiento. La misma fórmula no iguala los criterios de selección originales ni acredita generalización.

El archivo `version5/reverse_rows.npz` (SHA-256 `b2a5bfe5…`) sí conserva filas por índice para la dirección inversa: `ratios` 21.591×2×5, `flows` 11.601×2, 120 filas ArcFace y 41 FaceNet. Recalculé los 17 campos numéricos derivables de ambos modelos y coincidieron exactamente con `evaluation_reverse.json` (error máximo 0); `freezes` no se deriva de esas matrices. Hay 11.513 filas finitas de puntos faciales y 11.601 pares de flujo. [Comprobación](reverse_rows_check.json).

En cambio, los dos `evaluation_song.json` de E5 y E8 solo almacenan resúmenes, media oral, cierres agregados y seis instantes críticos; no guardan las filas por fotograma ni los índices válidos de las 154 muestras ArcFace y 52 FaceNet. E8 tampoco tiene evaluación inversa. Por tanto, no se pueden recalcular desde el archivo las métricas pareadas E5/E8 sobre los mismos índices. Hace falta conservar filas por fotograma en una evaluación futura o repetirla sobre material autorizado; no se ejecutó un nuevo render para esta comprobación.

## Repetición en el pod

Usar una carpeta temporal nueva con el conjunto de archivos indicado al principio; `probe.json` se crea en modo exclusivo. Se requieren los profesores ya disponibles en `/workspace/pretrained/`, `controlled/weights.json` y el entorno base del pod. No usar `python -O`, que omite las aserciones.

```bash
export R=/workspace/custom_swap
unset PYTHONPATH
export OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
"$R/venv2/bin/python" -m pytest -q -p no:cacheprovider
"$R/venv2/bin/python" probe.py
```

Resultado: cinco pruebas aprobadas en el pod y Ruff limpio. Se observó un aviso de importación obsoleta de `timm.models.layers` al cargar AdaFace. Los ensayos utilizan GPU NVIDIA RTX PRO 4000 Blackwell y torch 2.15.0+cu132. La evidencia alcanza una semilla, una capa de G y dos direcciones sintéticas; no mide fidelidad visual.

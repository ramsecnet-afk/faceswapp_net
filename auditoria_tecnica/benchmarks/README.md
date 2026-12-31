# Benchmarks sintéticos

Extensión del [informe de rendimiento](../PERFORMANCE_REPORT.md). Las pruebas usan entradas aleatorias, sin pesos de participantes; no evalúan reconocimiento facial ni una época.

## Remuestreo antialias: CPU frente a CUDA

`resize.py` ejecuta dos interpolaciones bilineales antialias (224 → tamaño de vista → 112) y una pérdida sintética con retropropagación. Compara la operación completa en GPU con mover la vista a CPU, volver a GPU y calcular la misma derivada.

## Resultados

RTX PRO 4000 Blackwell, torch 2.15.0+cu132, FP32, semilla 37, dos hilos. Para cada combinación de lote por sentido (2, 4, 8) y lado (80, 96, 128, 160) se hicieron 26 rondas pareadas alternando el orden; se descartaron seis de calentamiento de cada serie. Cada muestra usa reloj de pared y `torch.cuda.synchronize()` después de la pérdida y la derivada. El JSON contiene ambas series.

| Entradas | Discrepancias fuera de tolerancia | Error relativo máximo de gradiente | Mediana GPU | Mediana con ida a CPU | Incremento pareado mediano |
|---|---:|---:|---:|---:|---:|
| `randn` sin acotar | 4/752.640 elementos, 3 filas | 8,58e−6 | 0,279–0,307 ms | 2,577–15,079 ms | 2,284–14,795 ms |
| `tanh(randn)`, RGB en rango | 0/752.640 elementos | 8,56e−6 | 0,271–0,318 ms | 2,560–13,585 ms | 2,289–12,974 ms |

La tolerancia de comparación de salida fue `rtol=1e-4`, `atol=1e-5`; la de derivada, error relativo absoluto menor que `1e-4`. El caso sin acotar superó la tolerancia de salida en 4 elementos de 12 configuraciones; tres filas tuvieron discrepancias de tolerancia, con hasta dos elementos. No se afirma identidad bit a bit. En el caso acotado, el incremento pareado es 8,5–40,8 veces la mediana de GPU; describe solo esta operación de vista de identidad, no el coste del entrenamiento. Con lotes de 8 y lado 160, el coste de ida y vuelta fue 13,0–14,8 ms. El resultado respalda medir antes de adoptar el remuestreo CPU como opción general.

## Serialización de Autograd

`serialized_autograd.py` ejecuta 12 parejas alternando el orden de `Trainer.step(200)` con y sin `torch.autograd.grad_mode.set_multithreading_enabled(False)`, después de seis calentamientos por modo. Se programaron 200 pasos de calendario con lote 2 por sentido, 0 actualizaciones de optimizador y sincronización CUDA antes y después de cada paso. RTX PRO 4000 Blackwell, torch 2.15.0+cu132, BF16 con `final_conv` FP32 y dos hilos. [Resultado](serialized_autograd.json).

| Modo | Mediana | Rango | Desviación estándar |
|---|---:|---:|---:|
| Autograd predeterminado | 752,458 ms | 719,622–787,325 | 18,306 ms |
| Autograd serializado | 736,523 ms | 719,427–769,810 | 14,838 ms |

La mediana de las diferencias pareadas (serializado − predeterminado) fue **−7,73 ms** (−1,0 %), con rango −36,6 a +22,8 ms. No se detectó aumento de tiempo en este ensayo; la dispersión y la variación entre ejecuciones no permiten atribuir una mejora a la serialización ni afirmar rendimiento idéntico. El paso incluye profesores, remuestreo CPU y ambos retropropagaciones, por lo que este resultado no extrapola a un entrenamiento completo.

## Repetición

En el pod, copiar `resize.py` a una carpeta temporal y ejecutar `OMP_NUM_THREADS=2 /workspace/custom_swap/venv2/bin/python resize.py`. Crea `resize.json` en modo exclusivo. No usa modelos entrenados ni requiere los archivos de `p0/`.

Para el segundo benchmark, copiar las carpetas `p0/` y `benchmarks/` conservando su parentesco, con `constraints-pod.txt` y los archivos Python de `p0/`. Desde la carpeta padre ejecutar `OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 /workspace/custom_swap/venv2/bin/python benchmarks/serialized_autograd.py`; requiere `/workspace/pretrained/` y `controlled/weights.json`. Crea `serialized_autograd.json` en el directorio de trabajo.

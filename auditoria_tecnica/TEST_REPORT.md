# Pruebas y límites de cobertura

**63 pruebas aprobadas en siete procesos, cero fallos, una advertencia.** Se ejecutaron en el pod sobre una copia de las fuentes locales verificada por SHA-256, con datos sintéticos. No se ejecutaron bucles de entrenamiento. Las pruebas que usan `backward()` verifican derivadas sin actualizar modelos.

| Carpeta | Aprobadas | Tiempo pytest | Funciones de implementación observadas / inventariadas |
|---|---:|---:|---:|
| model | 10 | 3,50 s | 12/84 |
| model3 | 27 | 4,82 s | 34/86 |
| e4 | 9 | 13,43 s | 12/83 |
| e5 | 7 | 6,41 s | 7/36 |
| e6 | 4 | 6,27 s | 4/23 |
| e7 | 3 | 6,27 s | 3/23 |
| e8 | 3 | 6,54 s | 2/21 |

Hay 77 definiciones de prueba en 17 archivos. Se excluyeron diez pruebas auxiliares de `runpod/` fuera del alcance solicitado, dos de `model4/test_c2.py:13,20` dependientes del JSON de una ejecución real y dos de su copia archivada. `model` y `model3` repiten nombres e intenciones; 63 casos ejecutados no equivalen a 63 comportamientos distintos.

**Alcance observado:** 74/356 definiciones (20,8 %) en siete carpetas. `sys.setprofile` registró entradas de función desde preparación hasta cierre de cada caso; se cruzaron archivo, primera línea incluyendo decoradores y nombre. Se excluyeron funciones de archivos de prueba. El indicador no mide líneas, ramas ni calidad de aserciones. No incluye importaciones durante colección ni los microbenchmarks. `observed_in_pytest=null` denota fuera del alcance; `false`, sin entrada registrada. `CODE_METRICS.json → modules` contiene cada símbolo y líneas de aserción.

## Evidencia por contrato

| Archivo y prueba | Evidencia | Límite y verificación siguiente |
|---|---|---|
| `model3/test_hybrid.py:14,25`, `test_features_backpropagate_only_to_generated_image`, `test_discriminator_learns_from_fake_without_training_generator` | Aíslan los grafos de características y crítico. | No atraviesan el bloque DINO real de E5. Reproducir H01 y H02 en los puntos de ensamblaje. |
| `model3/test_controlled.py:13,129,216`, `test_split_gaps_and_full_batches`, `test_selection_uses_validation_only_and_requires_completion`, `test_render_binding_and_coverage` | Verifican separación por índice, selección y asociación del render histórico. | H03: el protocolo posterior cambia el conjunto de selección. Verificar por toma. |
| `e4/test_scale.py:4,19`, `test_attention_has_single_residual`, `test_nonnegative_variance` | Comprueban residual y varianza; el ensayo nuevo dio SSIM idéntico 1,0. | H09: parametrizar dimensiones de entrada y dtype. |
| `e5/test_joint.py:14,28,43`, `test_expression_calibration_ratio`, `test_flip_keeps_all_arrays_aligned`, `test_early_stop_requires_min_epochs_and_patience` | Verifican razón conocida, volteo común y parada. | El caso de calibración usa términos iguales. Añadir norma cero, saturación del coeficiente y valores no finitos. |
| `e5/test_joint.py:65`, `test_encoder_keeps_audio_and_sets_size` | Inspecciona opciones, mapeo de pistas y desplazamiento. | H12: no invoca el codificador. Probar clips sintéticos con sonido y error de lectura. |
| `e5/test_detail.py:6`, `test_detail_boundaries` | Sobre un escalón sintético comprueba fondo, signo, diferencia por canal y cota de cinco niveles. | No establece calidad perceptual. |
| `e6/test_refine.py:31–43`, `test_ema_continues_from_trained_base` | Pasó; advertencia reproducida al convertir `ema.weight` con gradiente a `float`. | P2: la conversión descarta el grafo en la lectura de prueba. Usar `ema.weight.detach().item()` en una revisión posterior y repetir con advertencias como errores. |
| `e7/test_fidelity.py:6`, `test_combined_score_prioritizes_forward`; `e8/test_forward.py:4,25`, `test_forward_score_formula`, `test_expression_gradient_forward` | Verifican ponderación y gradiente de expresión. | H04: el conjunto de selección y la métrica final siguen siendo contratos separados. |

## Ensayos adicionales de integración parcial

Se extrajeron mediante AST las dos primeras instrucciones del bloque `global_step % 4 == 0` de cada `main` y se ejecutaron junto a `gram_loss` real. El sustituto de DINO normaliza tokens y calcula su producto Gram; los tensores de entrada son aleatorios 4×3×8×8. Se comprobó la conexión respecto de la predicción sin invocar optimizadores. Esto reproduce el contexto de gradiente; no mide la calidad de los profesores.

| Bloque | Pérdida | `requires_grad` | Norma respecto a la entrada |
|---|---:|---|---:|
| `e5/train_joint.py:426` | 0,659805 | False | Sin grafo |
| `e6/train_refine.py:313` | 0,655526 | False | Sin grafo |
| `e7/train_fidelity.py:311` | 0,658435 | False | Sin grafo |
| `e8/train_forward.py:241` | 0,657475 | True | 0,0106483 |

H01–H02: en los registros `diagnostics` de E5/E6/E7/E8 hubo respectivamente 132/52/35/73 normas de identidad y 0/0/0/73 de DINO. El experimento dimensional H09 provocó un error esperado a 250×250 y funcionó a 256 y 512. Estos controles se cuentan aparte de pytest.

**Sin ejecución observada en pytest:** 0/9 funciones de `e5/evaluate_final.py`, 0/7 de `e5/prepare_all.py`, 0/9 de `e8/evaluate_forward.py` y 0/7 de `e8/render_forward.py`. No se verificó la cadena completa de preparación, codificación, decodificación y evaluación. Prioridades en [TECHNICAL_ROADMAP.md](TECHNICAL_ROADMAP.md).

## Repetición

El código exacto está en `CODE_METRICS.json → synthetic.scripts["tests.py"]`. En una copia temporal del árbol con ese archivo en la raíz, usar el Python del pod y el entorno descrito en [PERFORMANCE_REPORT.md](PERFORMANCE_REPORT.md). Ejecutar un proceso por carpeta: `"$PY" tests.py e5`, sustituyendo `e5` por cada fila. Se desactivaron plugins externos y caché de pytest. La advertencia se confirmó con `"$PY" -m pytest e6 -q -p no:cacheprovider`. Las pruebas C2 y la infraestructura quedan fuera de este comando.

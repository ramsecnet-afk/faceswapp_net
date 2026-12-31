# Hoja de ruta técnica

Las acciones remiten a las fichas con archivo, línea, símbolo y evidencia en [AUDITORIA_TECNICA.md](AUDITORIA_TECNICA.md) y [PERFORMANCE_REPORT.md](PERFORMANCE_REPORT.md). El inventario original conserva su fecha de corte. El trabajo posterior se registra por separado.

**Cierre 31 dic 2026:** estado completo, evidencia y pendientes en [ESTADO_CIERRE_20261231.md](ESTADO_CIERRE_20261231.md). Runpod: pod `rwyek7agno1aai` **terminado**, sin pods/endpoints/clusters activos. PC local sin cambios. Plan y manifiesto para mañana: [PLAN_ENTRENAMIENTO_20260101.md](PLAN_ENTRENAMIENTO_20260101.md), [manifiesto_reanudacion.json](manifiesto_reanudacion.json).

## Seguimiento técnico · 31 dic 2026

| Prioridad | Estado | Entrega y criterio pendiente |
|---|---|---|
| P0.1 · Autograd | Verificado en diagnóstico | [Prueba DINO](p0/README.md) por diferencias finitas y ensayos CUDA con profesores reales. |
| P0.2 · Pérdidas | Verificado en diagnóstico | Nueve contribuciones en paso activo y ocho en inactivo, dos pares de semilla y lote. |
| P0.4–5 · Precisión e integración | Verificado en diagnóstico | [Entrenador independiente](p0/trainer.py) con BF16, salida FP32 y retropropagación de G y D sin actualizaciones. |
| P0.3 · Métricas | Parcial | [Filas inversas](p0/reverse_rows_check.json) reproducen 17 campos; faltan filas por fotograma para comparar E5/E8 en 1→2. |
| P1.1 · Modularidad | Parcial | `p0/runtime_p0.py` centraliza carga y utilidades; `continuation.py` valida estados. Duplicación histórica intacta. |
| P1.2 · Entorno | Parcial | `constraints-pod.txt` fija 13 directas y `constraints-pod-full.txt` enumera 236 versiones; faltan hashes de ruedas e instalación limpia. |
| P1.3 · Estado | Verificado en diagnóstico | [Reinicio](p0/restart.json): 4 pasos y gradientes idénticos con Autograd serializado. [Cobertura](p0/coverage_full.json) 72 % total y 98 % en `trainer.py`. Falta trayectoria con estados aprendidos. |
| P2 · Rendimiento | Parcial | [Remuestreo CPU](benchmarks/README.md): 2,29–12,97 ms añadidos. [Serialización](benchmarks/README.md): sin aumento apreciable en 12 parejas (dispersión amplia). Faltan pipeline completo y entradas de mayor tamaño. |
| P2 · Video sintético | Verificado en diagnóstico | [Contrato de video](p2_video/README.md): 90 fotogramas, 10 omisiones controladas, audio AAC idéntico y limpieza ante error. `-itsoffset` no conservó el inicio de 0,2 s; `setpts` sí lo conservó. Falta validación con pipeline completo y resoluciones reales. |
| P3 · API interna | Pendiente | Documentar formas, tipos, dispositivos, errores y versiones de los contratos estabilizados. |

La valoración cualitativa inicial suma 630 puntos en 11 áreas: **57,27/100** con pesos iguales. Se conserva como opinión previa; esta prueba no recalifica el proyecto.

| Orden | Hallazgos | Trabajo propuesto | Criterio de aceptación |
|---|---|---|---|
| 1 · P0 | H01, H02 | Separar explícitamente referencia congelada y predicción diferenciable. Añadir una prueba del ensamblaje completo de pérdidas y una señal para términos desconectados. | En un par sintético disímil, pérdida perceptual finita, gradiente no nulo en salida y última capa de G, sin gradientes en el profesor. Con peso cero desaparece solo esa contribución. |
| 2 · P1 | H03–H06, H14 | Definir antes del ajuste particiones por toma, ventanas, máscaras válidas, exclusiones y criterio de selección común. Mantener controles de E3, E5 y E8 separados de la nueva versión. | Diferencia vacía entre índices comparados, intersección vacía entre particiones de datos, cobertura publicada por dirección, métricas recalculables y selección ajena a prueba. Una toma insuficiente queda como exploratoria. |
| 3 · P1 | H07, H08, H13 | Congelar manifiesto de fuentes e importaciones, versiones, hardware, semillas y estados de muestreo. Explicitar requisitos de dtype y dispositivo. | Una segunda instalación reproduce el ensayo sintético; restaurar el estado reproduce índices y resultados dentro de tolerancias fijadas antes de medir. |
| 4 · P1 | P04, H12 | Probar la cadena de video con una secuencia sintética que incluya movimiento, oclusión, pérdida de seguimiento, audio y desfase inicial. Simular una lectura fallida. | Se preservan cantidad y tiempos de fotogramas, hash de audio y cierre de recursos. Se reportan errores y omisiones por separado. |
| 5 · P2 | H09, H10 | Extraer primero el contrato de forma, cálculo de métricas y construcción del comando de codificación. Mantener adaptadores para diferencias de versión. | Pruebas de regresión para entradas regulares e irregulares, máscaras vacías, correlación indefinida y secuencias sin cierres. Igualdad de resultados de referencia o cambio documentado. |
| 6 · P2 | H11, P01–P03 | Comparar FP32 y autocast por lote, resolución y etapa. Medir impacto de lecturas escalares, activaciones retenidas y composición. | Repeticiones pareadas con dispersión, picos de memoria y calidad equivalente. Aceptar una optimización solo si mejora la métrica objetivo de extremo a extremo. |

## Diseño de la siguiente comparación científica

1. Mantener constantes arquitectura, lotes, datos, calendario, evaluación y semillas pareadas. Separar el efecto del gradiente DINO del efecto de entrenar una o dos direcciones. Incluir un control de peso cero. No usar E8 como única ablación de DINO.
2. Elegir una métrica primaria de identidad, límites de no inferioridad de expresión y estabilidad, y una regla de cobertura antes de ver resultados. Informar cierres recuperados y falsos cierres, errores de apertura, residuo temporal y cobertura. Separar fotogramas procesados de fotogramas medibles.
3. Repetir con varias semillas y secuencias independientes. Calcular diferencias pareadas e intervalos por toma; usar bloques para la dependencia temporal interna. Si hay una sola toma, restringir la conclusión a ella.
4. Para detalle, comparar resolución nativa y remuestreada bajo igual compresión. Medir textura en regiones estables y parpadeo temporal. Mantener el realce de contraste como condición de posprocesamiento identificable, separada de la capacidad aprendida del generador.

**Decisión técnica:** exigir la prueba de conectividad H01/H02 antes de comparar versiones. Los resultados históricos conservan el objetivo que ejecutaron.

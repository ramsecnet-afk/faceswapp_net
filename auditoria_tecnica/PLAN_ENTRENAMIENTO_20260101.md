# Plan de reanudación y entrenamiento — 2026-01-01

Estado al escribir: Runpod **terminado** (`terminate` 204; cero pods, endpoints y clusters). No hay cómputo activo. Los datos principales están en la PC; los profesores externos, `venv2`, checkpoints descartados de E6/E7 y `vdetail01` se perdieron con el disco remoto.

## 1. Qué hay y qué falta

### Disponible localmente

- Código y documentación en la raíz del repositorio.
- Recortes de entrenamiento en una carpeta privada local: **549 JPG fuente y 378 JPG destino**, más JSON de procedencia. El manifiesto incluye 550/379 archivos totales contando esos JSON.
- Video fuente y video destino de la canción en archivos privados autorizados. No visualizar el primero.
- Resultados privados locales (3,7 GB): E0–E5, E8, E4, controles, videos, métricas, evaluaciones y checkpoints seleccionados.
- `buffalo_l` en la carpeta de modelos de InsightFace configurada (`--arc-root`).
- Entorno fijado en `requirements.pod.lock` y `auditoria_tecnica/p0/constraints-pod-full.txt` (hay diferencias menores entre ambos; revisar antes de instalar).
- Evidencia de auditoría, `p0`, `benchmarks`, `p2_video` y manifiesto `manifiesto_reanudacion.json`.

### No disponible tras terminar el pod

- `/workspace/pretrained/adaface`, `/workspace/pretrained/dinov2-large` y demás profesores/segmentadores.
- `venv2` (reconstruible desde los locks; no se probó instalación limpia).
- Checkpoints de E6/E7 y cualquier render experimental `vdetail01`; eran descartados o no evaluados.
- Archivos temporales de pruebas.

### Condiciones antes de crear un pod nuevo

1. El usuario debe autorizar el gasto del día y confirmar la tarifa por hora y saldo en vivo. Presupuesto histórico máximo: USD 5 total; no crear/ampliar sin confirmación.
2. No destruir E5–E8 locales; el entrenamiento nuevo debe ir a un directorio nuevo, por ejemplo `version9/`.
3. No visualizar `a.mp4` ni recortes privados. Mantener el audio original en cualquier render.
4. No iniciar entrenamiento hasta pasar las comprobaciones sintéticas de la sección 3.

## 2. Preparación del pod y del entorno

- Crear un pod nuevo cuando esté autorizado; transferir solo lo necesario desde la PC: código local, `input_faces_gabbie`, `requirements.pod.lock`, manifiesto de auditoría y videos de entrada. No subir pesos/historiales/credenciales a servicios externos.
- Instalar el entorno en `/workspace/custom_swap/venv2`, fijar versiones y registrar `pip freeze` + versión de CUDA/cuDNN/torch. Probar `import torch`, `cv2`, `insightface`, `transformers`, `mediapipe` y `torch.cuda.is_available()`.
- Recuperar y verificar por SHA-256 los profesores necesarios: AdaFace, DINOv2-large, segmentador Sapiens2 y FaceLandmarker, además de `buffalo_l`. Registrar fuente, versión y licencia; no inventar URLs.
- Verificar la integridad de datos con `manifiesto_reanudacion.json` (árboles de `input_faces_gabbie` y hash de videos).

## 3. Comprobaciones obligatorias antes de optimizar pesos

En una copia nueva del código, con los profesores cargados y congelados:

1. Ejecutar las **16 pruebas** de `auditoria_tecnica/p0` y las **5** de `p2_video` (sintéticas, sin entrenar).
2. Verificar que DINO esté conectado: pérdida finita, gradiente no nulo respecto de la predicción y del último peso de G; parámetros del profesor sin gradiente. No usar `torch.no_grad()` alrededor de la predicción.
3. Confirmar que las nueve pérdidas tienen diagnóstico individual (programada/conectada/finita/norma), incluida DINO en pasos activos.
4. Implementar en el entrenador nuevo, antes de entrenar:
   - `final_conv` en FP32 IEEE bajo autocast BF16 (`runtime_p0.FloatHead` o equivalente) y validar la tolerancia de ablación;
   - `torch.use_deterministic_algorithms(True)`, `CUBLAS_WORKSPACE_CONFIG=:4096:8` y remuestreo antialias de identidad en CPU del pod (`ReplayAda`) si se exige repetición estricta;
   - serialización de Autograd si se mantiene la reproducibilidad exacta; registrar que puede afectar tiempos y medir antes de adoptarla;
   - checkpoint completo: G, D, EMA, optimizadores, índices pendientes de ambos `Stream`, RNG Python/NumPy/PyTorch CPU/CUDA, paso, mejor puntuación y metadatos;
   - guardar manifiesto de datos, particiones, pesos, seed, versiones y hashes de código.
5. Verificar `encode_frames`/`audio_hash` con audio sintético y offset; no reutilizar el patrón `-itsoffset` sobre `rawvideo` (en el ensayo no conservó 0.2 s); usar `setpts=PTS+offset/TB` y comprobar el `start_time` real.
6. Probar un paso de entrenamiento **falso**: forward/backward con actualización de un optimizer sobre datos sintéticos, guardar, reiniciar en otro proceso y comprobar que los índices y estados coinciden. No hacerlo sobre datos privados hasta autorización.

## 4. Configuración base para la primera corrida (E9)

Tomar como punto de partida la receta E5, sin modificar E5–E8:

- Arquitectura: `architecture22.Generator` (14.256.739 parámetros) y `MultiScaleDiscriminator` (5.529.474).
- Entrada 256², lote 8, 69 pasos/época, seed `20261231`.
- Presupuesto de épocas propuesto: `MAX_EPOCHS=60`, `MIN_EPOCHS=12`, `PATIENCE=10`, `MIN_DELTA=1e-5`; parada real según la regla, no garantizar duración.
- Pesos E5 en `resultados/rwyek7agno1aai/controlled/weights.json` (mapear a `controlled/weights.json` en el pod): `l1=1.853359`, `ssim=0.825`, `color=5.442347`, `adv=0.12`, `id=3.3`, `self=5.0`, `dino=2.25`, `lowfreq=1.094026`. Expresión adaptativa `EXPR_RATIO=0.20`; rampa adversarial y calendario DINO cada 4 pasos.
- Para render/evaluación subir también `controlled/adaptive.npz` y `controlled/adaptive.origin.json` locales, y los videos/recortes con tree hash del manifiesto.
- Precision: BF16 con salida FP32; comprobar que los gradientes no se vuelvan NaN/Inf.
- Datos: crear **partición explícita** antes de la primera época. Reservar filas de validación por ventanas temporales disjuntas y guardar `splits.json`; las 52 sondas históricas usaban los mismos tensores de entrenamiento y no acreditan generalización. Si solo se dispone de la misma canción, informar el resultado como validación interna, no como generalización a otra toma.
- Log por paso/época: todas las pérdidas, normas por término, `dino_active`, gradient/clip norms, cobertura de máscaras, tiempo y memoria. Escribir una sola línea JSON por evento para que sea auditable.

Nombre de salida nuevo: `version9/` (o `version9_<fecha>/`), con `checkpoints/best.pt`, `checkpoints/latest.pt`, `metrics.json`, `selection.json`, `manifest.json`. Nunca sobrescribir `version5/`.

### Orden de experimentos si el tiempo y el presupuesto alcanzan

1. **E9 corregido bidireccional:** misma receta E5 con DINO realmente conectado y salida FP32; es la comparación principal frente a E5 habitual.
2. **E10 frontal:** solo tras cerrar E9 y con nueva autorización de gasto, repetir el especialista E8 con la misma corrección y misma partición. Sin E10 no atribuir al DINO el efecto propio de entrenar una dirección.
3. No comparar scores con fórmulas distintas: recalcular E5 y E9 con la misma función y los mismos índices; publicar por separado el error de expresión que el score no incluye.

### 4.1. Controles de separación y reinicio propuestos para E9

**Estado: especificación pendiente de implementación en Runpod.** En `e5/train_joint.py:237–265` las sondas, los centros ArcFace y los vectores AdaFace parten de los conjuntos completos. Las líneas 286–287 crean ambos flujos con esos mismos tamaños. Separar solo los lotes dejaría información de validación en los vectores de identidad.

1. Antes de calcular promedios, vincular cada recorte con el hash del video, índice original, marca temporal y hash del recorte. Si falta procedencia, bloquear la partición temporal. No deducir tiempo por orden alfabético.
2. Propuesta inicial por video: reservar el último 15 % de la duración para validación y excluir del entrenamiento el segundo anterior al corte. Registrar límites, unidades y conteos reales en `splits.json`. Excluir de entrenamiento copias idénticas de validación y variantes del mismo fotograma. Fallar si queda una partición vacía o hay solapamiento.
3. Calcular centros, vectores y estadísticas adaptativas exclusivamente con entrenamiento. Verificar procedencia de los parámetros históricos antes de reutilizarlos. Conservar por separado máscaras e índices de cada conjunto. Usar validación para selección y parada temprana; identificarla como validación interna. Los 69 pasos son un presupuesto fijo, con posible repetición de muestras.
4. Prueba sintética de aislamiento: cambiar únicamente los valores de validación manteniendo la asignación. Deben permanecer idénticos los centros, vectores, estadísticas de entrenamiento y primer lote con semilla fija. Verificar por separado que cambiar el hash de partición invalida la reanudación.
5. Prueba sintética de reinicio: comparar ocho actualizaciones continuas con dos procesos que sumen ocho. Interrumpir justo antes de una activación DINO, tras comprobar que Adam y EMA ya cambiaron. Comparar índices, calendario, pérdidas y hashes de tensores de G, D, EMA y ambos optimizadores en cada paso restante. Incluir contador de paciencia, mejor puntuación y estado de cualquier calendario en el checkpoint. Ante discrepancia, registrar el primer campo y paso divergentes y bloquear entrenamiento real.

## 5. Evaluación con resultados claros y reproducibles

**Dos informes separados.** Evaluar E9 en su reserva temporal. Comparar históricos sobre el video común como análisis descriptivo: los modelos previos pudieron ver esa reserva. Para atribuir cambios a DINO hace falta un control con idéntica partición, precisión y receta, cambiando solo la conexión de DINO.

**Contrato de filas.** Una fila por índice original y modelo, incluso ante omisión. Guardar dirección, hash del video de referencia, índice, PTS y base temporal, estado, motivo de exclusión y mediciones por métrica. Rechazar claves duplicadas y desfases. Alinear por clave antes de llamar a `p0/contracts.py:55–82`, que empareja por posición. Para movimiento exigir pares consecutivos válidos, sin saltar huecos. En 1→2 comparar E5/E8/E9; en 2→1 solo E5/E9. Si falta una fila histórica, volver a medir el render disponible; si falta el render, declarar la comparación pendiente.

**Caso de aceptación sintético.** Con umbral 0,2, referencia `[0.1, 0.4, 0.1, 0.5]`, A `[0.1, null, 0.3, 0.1]` y B `[0.3, 0.4, 0.1, 0.5]`, exigir índices comunes `[0, 2, 3]`, cobertura 3/4, dos cierres y una apertura. Ambos recuperan 1/2 cierres; falsos cierres A 1/1 y B 0/1. Solo el par 2→3 es temporalmente válido. Si el denominador es cero, informar `null`.

- Renderizar 1→2 y 2→1 en salidas nuevas, conservando el audio por copia del flujo AAC; verificar `audio_hash` exacto, número de fotogramas, fps, `start_time` y timestamps.
- Guardar **filas por fotograma** (ratios/features, flujos, muestras de identidad con sus índices) en NPZ, no solo resúmenes agregados. Esto cierra el pendiente P0.3.
- Evaluar con denominadores explícitos: fotogramas totales, medibles, excluidos y cobertura; cierres recuperados y falsos cierres por separado.
- Reportar similitudes como diferencias de similitud entre representaciones, nunca como porcentaje de realismo.
- Comparar E5, E8 y E9 sobre la misma intersección de índices y la misma fórmula; mostrar componentes, no solo el máximo. Si no hay repeticiones por semilla ni toma independiente, no afirmar significación estadística.
- Entregar JSON + Markdown con hashes SHA-256 de pesos, código, manifold de datos, videos y resultados; enlazar cada afirmación a un archivo o comando reproducible.

## 6. Check-list ejecutable para mañana

- [ ] Confirmar tarifa, saldo y autorización explícita de gasto.
- [ ] Crear pod nuevo y verificar GPU/CUDA/driver.
- [ ] Instalar entorno fijado y registrar versiones.
- [ ] Descargar y verificar profesores; registrar procedencia/licencias.
- [ ] Transferir y verificar datos con el manifiesto.
- [ ] Pasar 16 + 5 pruebas sintéticas y la prueba de reinicio real.
- [ ] Implementar y probar corrección DINO, FP32 final, diagnósticos y guardado completo en E9.
- [ ] Crear `splits.json`; confirmar que validación no comparte índices con entrenamiento.
- [ ] Entrenar E9 en `version9/` con log JSON; vigilar NaN y divergencia.
- [ ] Evaluar y guardar filas por fotograma; renderizar con audio verificado.
- [ ] Comparar bajo fórmula e índices comunes; documentar límites.
- [ ] Guardar resultados locales y **terminar el pod** al acabar.

## 7. Archivos de referencia

- [Estado de cierre](ESTADO_CIERRE_20261231.md)
- [Manifiesto de datos y artefactos](manifiesto_reanudacion.json)
- [Verificación P0](p0/README.md), [contratos](p0/contracts.py), [entrenador diagnóstico](p0/trainer.py)
- [Video sintético](p2_video/README.md)
- [Rendimiento](benchmarks/README.md)
- [Hoja de ruta](TECHNICAL_ROADMAP.md)
- [LEEME del proyecto](../LEEME.md)

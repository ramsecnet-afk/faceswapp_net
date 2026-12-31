# Cierre técnico y traspaso — 31 de diciembre de 2026

## Infraestructura

- **Runpod:** el único pod activo, `rwyek7agno1aai` (RTX PRO 4000 Blackwell, EU-RO-1), fue detenido con `stop` y después **terminado** con `terminate` a indicación explícita del usuario. Respuesta `204`; `list-pods` devolvió cero pods y `list-endpoints`/`list-clusters` cero recursos. El disco remoto de 50 GB fue eliminado.
- **PC local:** no se apagó ni se modificó.
- **Cómputo:** no se inició ningún entrenamiento ni paso de optimizador. No se consultó facturación durante este cierre.

Para reanudar cómputo mañana hará falta crear un pod nuevo con autorización explícita y confirmar tarifa y saldo; no existe cómputo activo.

## Contenido remoto no conservado

Al terminar el pod se eliminó su disco. No se encendió para inventariarlo; según los registros locales:

- **A salvo en local:** resultados, videos, métricas, evaluaciones y checkpoints seleccionados de E0–E5 y E8 (3,7 GB en `resultados/rwyek7agno1aai/`); código local, `input_faces_gabbie` (549 JPG fuente y 378 JPG destino), videos de entrada, `buffalo_l`, vectores de identidad, manifiestos y los entregables de auditoría.
- **Perdido con el pod:** checkpoints descartados de E6/E7 (locales solo había métricas y selección), la variante experimental `vdetail01` (no evaluada ni respaldada), los profesores `/workspace/pretrained/{adaface,dinov2-large}` y otros modelos auxiliares, el entorno `venv2` y archivos temporales de trabajo/pruebas.
- **Reconstrucción:** los profesores y el entorno deben recuperarse/instalarse en un pod nuevo; los hashes de datos base están en [manifiesto_reanudacion.json](manifiesto_reanudacion.json). El plan de trabajo está en [PLAN_ENTRENAMIENTO_20260101.md](PLAN_ENTRENAMIENTO_20260101.md).

## Entregables y evidencia disponible

### 1. Auditoría técnica original

Los siete entregables están en `auditoria_tecnica/`:

- [AUDITORIA_TECNICA.md](AUDITORIA_TECNICA.md): H01–H14, ecuaciones, evidencia y límites.
- [ARCHITECTURE.md](ARCHITECTURE.md): redes, dependencias, parámetros y entorno.
- [CODE_METRICS.json](CODE_METRICS.json): inventario AST, complejidad, duplicación, pruebas y mediciones.
- [DEPENDENCY_MATRIX.json](DEPENDENCY_MATRIX.json): versiones e imports locales/remotos.
- [TEST_REPORT.md](TEST_REPORT.md): 63 pruebas sintéticas aprobadas y límites de cobertura.
- [PERFORMANCE_REPORT.md](PERFORMANCE_REPORT.md): microbenchmarks, GPU, CPU y memoria.
- [TECHNICAL_ROADMAP.md](TECHNICAL_ROADMAP.md): prioridades y seguimiento.

Inventario base verificado: 78 archivos Python, 16.290 líneas físicas, 57 clases, 555 funciones; 67 funciones con complejidad superior a 10 y 54 grupos de duplicación. Los 78 hashes de los archivos originales se volvieron a comprobar al cierre.

Hallazgos principales conservados:

- **H01:** en E5–E7 la predicción DINO se evaluaba dentro de `torch.no_grad()`; el escalar se registraba pero no aportaba gradiente al generador. E8 sí conservaba la conexión. Evidencia histórica: 0 diagnósticos DINO en E5/E6/E7 frente a 132/52/35 de identidad; E8, 73 de ambos.
- **H09:** el generador falló con una entrada sintética 250×250 por concatenación de dimensiones; 256 y 512 funcionaron.
- **H14:** una copia histórica llamada `best` usaba un criterio invertido; se documentó la diferencia.
- E5–E8 permanecen intactos. No se generó una versión E9 corregida ni se entrenó con la corrección.

### 2. Corrección matemática aislada y entrenador de diagnóstico

Carpeta [p0/](p0/README.md):

- `contracts.py`: verificador de conexión de gradientes, pérdida Gram emparejada y métricas pareadas con denominadores explícitos.
- `continuation.py`: calendario DINO y guardado/restauración de estados; rechaza índices pendientes inválidos.
- `runtime_p0.py`: comprueba SHA-256 de cinco fuentes históricas y `weights.json`, orígenes de módulos y versiones directas.
- `trainer.py`: entrenador sintético de G/D con nueve pérdidas, DINO y AdaFace congelados, sin actualizaciones de pesos.
- `test_contracts.py`, `test_continuation.py`, `test_runtime.py`, `test_restart.py`: **16 pruebas aprobadas** en 50,80 s sin instrumentación.

Resultados reproducidos:

- La pérdida DINO corregida conservó el mismo escalar que la fórmula histórica y produjo gradiente finito y no nulo respecto de la predicción; los profesores quedaron congelados.
- Las nueve pérdidas tuvieron contribuciones finitas; suma y ablación DINO se comprobaron en dos procesos.
- **BF16 sin corrección de salida:** error de ablación 0,148274, fuera del límite 1e−3. **BF16 con `final_conv` FP32 IEEE:** 2,253e−5, dentro del límite. FP32 de referencia: 2,164e−5.
- Reinicio entre procesos: 2 pares semilla/lote por sentido, 4 pasos con hashes de gradientes de G y D idénticos. Requirió algoritmos deterministas, remuestreo antialias de identidad en CPU, `CUBLAS_WORKSPACE_CONFIG=:4096:8` y serializar Autograd. La primera coincidencia estricta no fue estable al ampliar la suite; el fallo se conserva en `first_failure.json`.
- Cobertura completa: **72,07 %** (16 pruebas, 86,73 s), `trainer.py` 98,29 %, `runtime_p0.py` 96,55 %, `continuation.py` 95,92 %, `contracts.py` 90,48 %. `probe.py` y `compare.py` quedaron al 0 % en pytest porque se ejecutan como scripts.
- `reverse_rows.npz` de E5 permitió recalcular 17 campos con error máximo 0 (11.513 puntos faciales, 11.601 pares de flujo). Los JSON 1→2 de E5/E8 no guardan filas por fotograma ni índices válidos; E8 no tiene evaluación inversa. No hay métricas pareadas E5/E8 reproducibles desde el archivo.

### 3. Benchmarks

Carpeta [benchmarks/](benchmarks/README.md):

- Remuestreo antialias CPU frente a CUDA: en el caso RGB acotado, 2,29–12,97 ms añadidos por vista; 0 discrepancias en 752.640 elementos; error relativo máximo de gradiente 8,56e−6.
- Serialización de Autograd en `Trainer.step(200)`: medianas 752,46 ms sin serializar y 736,52 ms serializado; diferencia mediana −7,73 ms, con dispersión amplia. No muestra coste apreciable en ese paso sintético, no prueba rendimiento de entrenamiento completo.

### 4. Video sintético

Carpeta [p2_video/](p2_video/README.md):

- 5/5 pruebas aprobadas en 1,15 s; Pyright y Ruff limpios.
- Clip de 90 fotogramas, 160×120, 30 fps; 80 procesados, 10 omitidos (5 oclusiones y 5 pérdidas de seguimiento), 0 errores.
- Audio AAC conservado byte a byte como flujo de paquetes; inicio de audio 0,0 s y video 0,2 s; timestamps de video sin diferencia máxima; limpieza de capturas, FFmpeg y archivos parciales ante error.
- Hallazgo: `-itsoffset` antes de `rawvideo` no conservó el inicio de 0,2 s de la salida (0,0 s); `setpts=PTS+0.2/TB` sí lo conservó. No se estableció que el `VIDEO1` real tuviera un inicio distinto de cero.

### 5. Entorno

- `p0/constraints-pod.txt`: 13 versiones directas.
- `p0/constraints-pod-full.txt`: 236 nombres normalizados con versiones resueltas por `importlib.metadata`.
- Faltan hashes de ruedas, lock reproducible e instalación limpia verificada.

## Pendientes

- [ ] **P0.3 · Métricas pareadas 1→2:** conservar filas por fotograma e índices válidos en una evaluación futura o repetirla con material autorizado; E8 no tiene inversa.
- [ ] **Corrección con entrenamiento real:** no se ha ejecutado E9 ni una comparación controlada de calidad con la pérdida DINO conectada. Mientras no se autorice entrenamiento, la corrección queda verificada solo matemáticamente en diagnóstico.
- [ ] **P1.1 · Modularización:** extraer utilidades duplicadas (54 grupos) y eliminar ambigüedad de módulos homónimos sin alterar E5–E8.
- [ ] **P1.2 · Entorno reproducible:** hashes de ruedas, lock y prueba de instalación limpia.
- [ ] **P1.3 · Estados aprendidos:** verificar restauración entre procesos con Adam y EMA entrenados reales; los estados actuales son artificiales y sin pasos de optimizador.
- [ ] **P1.4 · Cobertura de scripts:** incorporar `probe.py` y `compare.py` a pruebas o justificar su exclusión; ampliar cobertura del proyecto histórico (la observación funcional previa fue 20,8 % de 356 funciones).
- [ ] **P2.1 · Pipeline completo:** medir preparación, transferencias, profesores, render, codificación, p50/p95 y picos de RAM/VRAM; el ensayo de video es 160×120 y sintético, no el render real.
- [ ] **P2.2 · Entradas y material:** validar resoluciones nativas (incluida la limitación 250×250), textura a 512 y una secuencia independiente autorizada de 15–30 s si se quiere generalización.
- [ ] **P2.3 · Offset histórico:** verificar los `start_time` reales de los videos fuente antes de afirmar impacto; la ruta directa histórica no pasa `start_time` al codificador.
- [ ] **P3 · APIs internas:** documentar formas, dispositivos, errores y versiones de los contratos estabilizados.
- [ ] **Fase anterior en pausa:** extracción ZIP y handlers/lanzador quedaron sin comprobación final; mantener el lanzador suspendido y no mezclar con esta auditoría.
- [ ] **Consentimiento y validación:** el usuario confirmó consentimiento y validación, pero los artefactos no fueron examinados; no se afirma independencia experimental ni generalización.

## Próxima acción recomendada

Seguir [PLAN_ENTRENAMIENTO_20260101.md](PLAN_ENTRENAMIENTO_20260101.md): confirmar tarifa/saldo y autorización, crear pod nuevo, reinstalar entorno y profesores, pasar las 21 pruebas sintéticas, integrar y probar la corrección DINO en un entrenador nuevo, crear particiones explícitas y entrenar E9 sin tocar E5–E8. Sin autorización de entrenamiento, continuar por P1/P2 locales y no crear recursos.

## Integridad

- Los 78 archivos del inventario original conservan su SHA-256.
- Las pruebas y benchmarks nuevos usaron exclusivamente tensores, audio y video sintéticos.
- No se ejecutó `optimizer.step()` ni se actualizaron pesos.
- No se visualizó material audiovisual de participantes.

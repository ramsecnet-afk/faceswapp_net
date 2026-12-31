# Video sintético: contrato de lectura, audio y recursos

Extensión de [pruebas](../TEST_REPORT.md) y de la [hoja de ruta](../TECHNICAL_ROADMAP.md), punto 4. Se ejecutó en el pod existente, sin material real, sin modelos ni entrenamiento.

## Prueba integral

`make_source` genera 90 fotogramas de 160×120 a 30 fps con un objetivo amarillo en movimiento. Un rectángulo negro lo ocluye en los fotogramas 30–34 y desaparece por pérdida de seguimiento en los 60–64. El audio AAC es un tono sintético de 440 Hz, 48 kHz, mono y 3,2 s; el video empieza en 0,2 s y el audio en 0,0 s.

`run_synthetic.py` procesa solo los 80 fotogramas visibles con una marca sintética y reutiliza el audio original. [Informe reproducible](synthetic_report.json):

| Comprobación | Resultado |
|---|---:|
| Fotogramas escritos | 90/90 |
| Procesados / omitidos / errores | 80 / 10 / 0 |
| Oclusiones y pérdidas omitidas | 5 y 5 |
| Inicio y duración del video | 0,2 s y 3,0 s |
| Inicio y duración del audio | 0,0 s y 3,2 s |
| Diferencia máxima de timestamps de video | 0,0 s |
| Hash SHA-256 del flujo de paquetes AAC | Idéntico: `cf366472…` |
| Marcas en procesados / ausencia en omitidos | 80 / 10 |

Las pruebas de `test_video.py` cubren además la liberación de todas las capturas ante fallo de lectura o apertura, el cierre del codificador y eliminación del parcial ante un fotograma de forma inválida, y el rechazo de sobrescritura. **5/5 pruebas, Pyright 0 errores y Ruff F/B/I/E4/E7/E9 limpio.**

## Hallazgo confirmado

El patrón histórico de `encoder_command` en `e5/render_final.py:70–81` y sus copias usa `-itsoffset` antes de una entrada `rawvideo`. En el ensayo, la misma entrada de 0,2 s produjo salida con video en **0,0 s**; el filtro `setpts=PTS+0.2/TB` conservó **0,2 s**. [Evidencia](synthetic_report.json), bloque `offset_experiment`. La corrección está en `video_contracts.py:112–127`.

Esto afecta al contrato de entradas con `start_time` positivo. No se comprobó que el `VIDEO1` real tuviera un inicio distinto de cero, por lo que no se afirma una alteración en los renders históricos. La ruta directa además no pasa `start_time` al codificador (`e5/render_final.py:118`).

## Límites y repetición

El ensayo prueba el contrato de lectura, omisión, codificación, timestamps y audio comprimido. El detector es un umbral de color sintético, no un detector facial; no mide calidad de sustitución, sincronía labial ni rendimiento. La conexión `encode_frames` no recibe rutas de participantes.

En una carpeta temporal del pod, copiar los cuatro `.py`, `test_video.py` y `run_synthetic.py` y ejecutar:

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /workspace/custom_swap/venv2/bin/python -m pytest -q -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 /workspace/custom_swap/venv2/bin/python run_synthetic.py /tmp/video-report-nuevo
```

Requiere `ffmpeg`, `ffprobe`, OpenCV y NumPy del entorno del pod. No modifica E5–E8 ni los archivos del inventario original.

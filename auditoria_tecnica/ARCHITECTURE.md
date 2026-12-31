# Arquitectura y reproducibilidad

Anexo de [AUDITORIA_TECNICA.md](AUDITORIA_TECNICA.md), hallazgos H01–H14. Las cifras describen el árbol al corte de la auditoría.

## Mapa del sistema

| Área | Papel y componentes | Relación con la línea actual |
|---|---|---|
| `dataset_tools/`, `scripts/`, `video_pipeline/`, `runpod/` | Preparación histórica, procesamiento por lotes y puntos de entrada auxiliares. | Inventario estático. Los scripts de E5 no invocan estos handlers. |
| `model/` | `model/faceswap_torch.py:85` contiene `SimSwapAE`; `InsightFaceSwap:107` es un adaptador. `model/hybrid_faceswap.py:102` define el generador híbrido. | Referencia histórica. El código V1 archivado difiere de este árbol. |
| `model3/` | `prepare_control.main:14`, `train_hybrid.main:382`, `review_video.select:133`, `apply_hybrid_swap.py`. | E0–E3 y utilidades reutilizadas. E0 usa AdaFace sin la alineación de E1; E2 introduce máscaras; E3 añade pesos ajustados, rampa y EMA (`model3/train_hybrid.py:392–412,449,472,529`). |
| `model4/`, `e4/` | Composición C2, regiones, evaluación, arquitectura y profesores. | Experimento de mezcla y base compartida. `e4/architecture22.py` elimina la segunda suma de tokens de `model3/hybrid_faceswap.py:99` y acota varianzas. |
| `e5/` | Preparación completa, entrenamiento conjunto, render y evaluación en dos direcciones. | Referencia bidireccional. `detail_luma:85` es una variante posterior opcional, excluida de las métricas históricas. |
| `e6/`, `e7/`, `e8/` | Refinamiento regional, ajuste ponderado y especialista frontal. | E6/E7 parten del estado E5. E8 inicializa un G separado. Comparten arquitectura y parte del protocolo; H01 y H04 delimitan la comparación. |
| `resultados/` | Seis copias Python históricas y artefactos por ejecución. | Las copias se cuentan por ruta y se excluyen de la detección de duplicados estructurales. |

```text
model3.train_hybrid.metadata + e4.expressions + e4.c2_experiment
    → e5.prepare_all → máscaras y regiones
recortes + máscaras + regiones + pesos de control
    → e5.train_joint.load_arrays → Stream / make_flip
    → architecture22.Generator / MultiScaleDiscriminator
    ↔ train_e4.AdaFaceTeacher / DinoTeacher / pérdidas / EMA
    → train_joint.monitor + review_video.prototype → selección raw/EMA
    → render_final.load_generator → render_song / render_reverse
    → evaluate_final.verify_manifest → medidas geométricas, temporales e identidad
```

Las flechas representan datos y llamadas. La matriz JSON registra cada importación con línea y candidatos. `review_video`, `train_hybrid` y `c2_experiment` tienen implementaciones homónimas. La resolución depende del directorio y de `PYTHONPATH`; `e5/train_joint.py:15–44` y `e5/evaluate_final.py:15–29` muestran la dependencia. La ejecución de pytest se separó por carpeta para evitar que dos módulos homónimos compartieran la misma entrada de `sys.modules`.

## Inventario de código

78 archivos Python, 16.290 líneas físicas, 57 clases, 555 funciones o métodos, incluidas definiciones anidadas y pruebas. `CODE_METRICS.json → modules[ruta]` contiene SHA-256, clases, bases, nombres cualificados, líneas inicial y final, complejidad y observación durante las pruebas. Se analizaron los `.py` de primer nivel de las carpetas del proyecto y las copias Python bajo `resultados/`. Se excluyeron entornos y cachés.

La complejidad ciclomática estimada empieza en 1. Se suma una decisión por condicional, ternaria, bucle, manejador de excepción, generador de comprensión, filtro y caso no comodín, más una por enlace booleano. No se suman `assert` ni cuerpos anidados al contenedor. Hay **67 definiciones con valor >10**. Ejemplos: `model3/review_video.py:279` (57), `e5/evaluate_final.py:307` (49), `e4/train_e4.py:401` (48). El conteo es reproducible mediante `synthetic.scripts["scan.py"]`; no equivale a una medición de tiempo.

Se detectaron **54 grupos con 137 definiciones** de al menos seis líneas e igual AST, incluidos nombre, literales y decoradores. Esta regla omite divergencias pequeñas. `temporal` aparece cinco veces; `media`, `verify_manifest`, `video_start`, `encoder_command` y `render_reverse`, cuatro veces cada uno. La composición y el cálculo de métricas son candidatos a extracción antes que los bucles de entrenamiento, cuyas divergencias pueden ser deliberadas (H10).

## Redes y operaciones

Instanciación aleatoria, sin pesos aprendidos. Los recuentos suman `numel()` de parámetros registrados, excluyendo buffers, optimizadores y EMA.

| Implementación | Parámetros | Contrato |
|---|---:|---|
| `model/faceswap_torch.py:85`, `SimSwapAE` | 9.862.403 | Entrada documentada RGB 128², atributo 256×32×32, identidad 512, inyección afín por canal y decodificador residual. |
| `model/hybrid_faceswap.py:102`, `model3/hybrid_faceswap.py:104`, `e4/architecture22.py:104`, `Generator` | 14.256.739 cada uno | Para `embedding_dim=512`, RGB 256², identidad B×512. Igual recuento no implica igualdad de operaciones. |
| `e4/architecture22.py:182`, `MultiScaleDiscriminator` | 5.529.474 | Dos PatchGAN independientes con normalización espectral. Entrada central 176²; segunda escala 88². Logits B×1×20×20 y B×1×9×9 comprobados. |
| `e4/architecture22.py:28`, `IdentityEncoder` | 1.806.754 | Configuración por defecto de 256 dimensiones y dos clases. E5 emplea prototipos AdaFace de 512. |

G procesa RGB en [−1,1]. `ConvAct` usa Conv2d, GroupNorm y GELU. Las cuatro reducciones producen C×H×W de 64×128², 128×64², 256×32² y 512×16². El cuello concatena un token de identidad con 256 espaciales y opera con ocho cabezas de 64. Es autoatención conjunta: Q, K y V reciben la misma secuencia. Se descarta el token de identidad después de la primera normalización. En 512² la longitud pasa a 1.025 y la parte cuadrática crece unas 15,9 veces.

El decodificador interpola bilinealmente y concatena saltos a 32², 64² y 128². `FiLMBlock.forward:69` implementa `h=GN(x)·(1+tanh(Wγz+bγ))+Wβz+bβ`, `y=x+Conv₂(GELU(Conv₁(h)))`. Los canales fusionados son 512, 256 y 128; el bloque final usa 32 a resolución completa, seguido de proyección a RGB y tanh. H09 documenta la restricción espacial.

El coste estimado por muestra es **27.087.504.384 MAC de G** y **1.802.625.024 MAC de D**. Conv/Linear: elementos de salida × pesos por salida. Atención: `B(4NC²+2N²C)`, 337.118.208 MAC para 257 tokens. Se excluyen sesgos, normalización, activaciones, softmax, interpolación, pérdidas, profesores y retropropagación. Desglose por capa en `synthetic.macs`. No es una lectura de instrucciones ejecutadas por el dispositivo.

`e4/train_e4.py:52–145` define dos profesores: AdaFace normaliza identidad y DINO reescala a 224², omite tokens especiales y construye matrices 256×256. E5 configura capas tempranas 5 y 9 (`e5/train_joint.py:273`). Se congelan parámetros y se mueven los módulos con sus buffers al dispositivo. El control de autograd de H01 evalúa el contexto exterior con un sustituto diferenciable. No se instanciaron los profesores reales para contarlos.

## Entornos y repetición

`DEPENDENCY_MATRIX.json`: local `.venv`, Python 3.14.4, 95 distribuciones; pod `venv2`, Python 3.12.3, 236. Tras normalizar nombres: 17 versiones iguales, 36 diferentes, 183 solo en el pod, 42 solo locales. Se usó `venv2` sin la superposición temporal de actualizaciones. El inventario describe lo visible, no prueba que se importara todo ni fija las ruedas exactas.

| Componente | Local | Pod base | Evidencia |
|---|---|---|---|
| torch | Ausente | 2.15.0+cu132 | Importado; CUDA 13.2 y cuDNN 92600 |
| NumPy | 1.26.4 | 2.5.5 | Importado en el pod |
| opencv-python-headless | 4.11.0.86 | 5.1.0.95 | `cv2` informó 5.1.0 |
| Pillow | 12.1.1 | 11.3.0 | Importado en el pod |
| InsightFace / MediaPipe | Ausentes | 0.7.3 / 1.5.0 | Importados; sin ejecutar reconocimiento |
| Transformers / torchvision / onnxruntime-gpu | Ausentes | 5.27.1 / 0.29.2+cu132 / 1.32.0 | Inventario; sin inferencia de profesores |
| pytest | Ausente | 9.2.0 | Ejecutado en el pod |

Se compararon 78 rutas locales con 59 archivos de `model`, `model2`, `model3`, `model4`, `model4_paired`, `e4`–`e8` y `vdetail01/e5` del pod. 41 coinciden por ruta y hash, cinco difieren y 32 carecen de homólogo en ese alcance. Estas últimas no implican ausencia en todo el servidor. Las cinco diferencias se explican por coincidencias de contenido: `e5/render_final.py` con `vdetail01/e5/`; `model/{apply_hybrid_swap,hybrid_faceswap,train_hybrid}.py` con `model2/`; `model4/c2_experiment.py` con `e4/`. Las pruebas usaron una copia temporal verificada del árbol local. Las comparaciones actuales no certifican retrospectivamente el momento de cada entrenamiento.

E5–E8: semilla 20261231, lote 8 y 69 pasos por época. `e4/train_e4.py:45–49` inicializa Python, NumPy, PyTorch y CUDA. `e5/train_joint.py:218–220` desactiva autotuning de cuDNN y solicita algoritmos deterministas de cuDNN. Esto no acredita repetición bit a bit de todo el pipeline. `Stream` concatena permutaciones y arrastra sobrantes: 552 posiciones por época y grupo no equivalen a una visita única a cada uno de los 549/378 ejemplos.

| Etapa | LR inicial G / D | Mín. / máx. / paciencia | Protocolo |
|---|---|---|---|
| E5 | 2e−4 / 8e−5 | 12 / 60 / 10 | Adam (0,5; 0,999), expresión vertical 0,20 |
| E6 | 1,2e−4 / 6e−5 | 15 / 35 / 8 | Coseno, expresión x+y 0,30, identidad 4,0 |
| E7 | 4e−5 / 4e−5 | 10 / 24 / 6 | Coseno, expresión vertical 0,20, identidad 3,6 |
| E8 | 2e−4 / 8e−5 | 8 / 24 / 6 | Especialista frontal, identidad 3,3 |

Referencias: constantes de `e5/train_joint.py:49–58`, `e6/train_refine.py:55–82`, `e7/train_fidelity.py:55–85`, `e8/train_forward.py:55–73` y métricas agregadas en `CODE_METRICS.json → experiments`. El estado necesario para una continuación exacta se detalla en H07.

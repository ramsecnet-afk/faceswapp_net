# Auditoría técnica y científica de faceswap_yeshua

31 de diciembre de 2026 · Código local, comparación con el pod y ensayos sintéticos. Las referencias parten de la raíz del proyecto.

**La pérdida perceptual DINO no aportó gradiente al generador en el código de E5, E6 y E7.** Se computaba un valor distinto de cero y se sumaba al total. La llamada sobre la predicción estaba dentro de `torch.no_grad()`. En E8 la rama sí conserva el gradiente. Esto cambia la interpretación de las comparaciones, especialmente del aumento del peso perceptual en E6.

La auditoría reprodujo las fórmulas de selección de 168 candidatos, ejecutó 63 pruebas y midió inferencia con pesos aleatorios. No entrenó, cargó pesos faciales ni modificó modelos. Las cifras de video proceden de registros anteriores. El render de detalle iniciado antes de la auditoría se excluye de la comparación.

## Cómo leer la evidencia

- [Arquitectura y dependencias](ARCHITECTURE.md) · [Inventario por símbolo, experimentos y mediciones](CODE_METRICS.json) · [Matriz de entornos y hashes](DEPENDENCY_MATRIX.json).
- [Pruebas y alcance](TEST_REPORT.md) · [Rendimiento](PERFORMANCE_REPORT.md) · [Orden de verificación](TECHNICAL_ROADMAP.md).
- P0 altera la interpretación del objetivo; P1 afecta comparabilidad o reproducibilidad; P2 delimita robustez, mantenimiento o rendimiento. Cada fila siguiente es un hallazgo. Las otras secciones y anexos detallan las evidencias por ID.

## Hallazgos

| ID · prioridad · estado | Archivo, línea y símbolo | Descripción y evidencia | Impacto | Recomendación | Método de verificación |
|---|---|---|---|---|---|
| H01 · P0 · confirmado | `e5/train_joint.py:426–436`, `e6/train_refine.py:313–320`, `e7/train_fidelity.py:311–318`, `main`; control `e8/train_forward.py:241–244` | La rama de predicción entra en `no_grad` en E5–E7. El ensayo con los bloques originales dio `requires_grad=False` en las tres y `True` en E8. | El peso DINO cambia el escalar registrado, sin derivada directa respecto a G en E5–E7. No se puede atribuir el resultado de E6 al aumento de 2,25 a 2,4. | En una revisión posterior congelar el profesor y calcular sin grafo solo las referencias. Versionar la corrección como cambio del objetivo. | Exigir gradiente finito y no nulo hasta la salida de G para un par distinto; parámetros del profesor sin gradiente. Repetir con profesor real congelado. |
| H02 · P1 · confirmado | `e4/train_e4.py:332–346`, `diagnose`; `e5/train_joint.py:460–465`, `main` | `if v.requires_grad` omite términos desconectados. En E5 hay 656 pasos con pérdida DINO y 0 registros de su norma frente a 132 de identidad. | Un escalar válido oculta una rama inactiva. | Registrar para cada término si está programado, conectado, finito y su norma, distinguiendo ausencia de cero. | Inyectar un término desconectado en un paso activo; el control debe señalar su nombre. |
| H03 · P1 · confirmado | `e5/train_joint.py:178–205,228–238,605`, `load_arrays`, `main`; `e5/evaluate_final.py:158–171`, `evaluate_song` | Se cargan todos los recortes; las sondas salen de los mismos tensores. Evaluación y prototipos reutilizan ventanas antiguas. | El monitor permite selección interna. La etiqueta histórica `test` no certifica independencia para E5–E8. | Reservar tomas completas antes de extraer y cerrar el protocolo antes de comparar. | Verificar disjunción de secuencias, intervalos y duplicados; publicar resultados por toma. |
| H04 · P1 · confirmado | `e5/train_joint.py:154–158`, `monitor`; `e7/train_fidelity.py:72–79`, `combined_score`; `e8/train_forward.py:67–70`, `forward_score` | Los objetivos ponderan direcciones de forma distinta y omiten la expresión medida. Las 168 puntuaciones se reconstruyen con error máximo 1,12×10⁻¹⁶. | Ordenar por el máximo de cada experimento mezcla criterios. E8 perdió cierres críticos pese al máximo frontal. | Recalcular todos con una regla común y umbrales explícitos de expresión. | Evaluar sobre los mismos índices válidos y publicar componentes, cobertura y descartes. |
| H05 · P1 · confirmado | `e5/evaluate_final.py:456–505`, `evaluate_reverse` | 11.513/21.591 fotogramas medibles. El historial documenta el cambio posterior de 90 % a 50 %; el código actual verifica 50 %. | Riesgo de selección de tramos favorables. El sentido del sesgo es desconocido. | Conservar el fallo del criterio original y estratificar por pose, oclusión y aplicación de la máscara. | Incluir también omitidos en el denominador; predefinir mínimos y comprobarlos en otra secuencia. |
| H06 · P1 · confirmado | `e5/evaluate_final.py:111–136,251–279`, `closure`, `evaluate_song` | `samples` cuenta cierres originales; `median` usa todos los pares completos de la ventana. La selección conjunta depende de las salidas incluidas. | La mediana no describe exclusivamente cierres. Dos pasadas con igual n pueden cubrir índices distintos. | Separar `median_window` y `median_closed`, añadir falsos cierres y guardar identificadores de fotogramas válidos. | Ensayo con una secuencia sintética que mezcle aperturas, cierres y ausencias; comprobar intersección por índice. |
| H07 · P1 · confirmado | `e5/train_joint.py:71–84,533–553`, `Stream.next`, `main` | El archivo de continuación conserva G, D, EMA y optimizadores; no serializa `pending` ni estados RNG junto a ellos. | La semilla inicial por sí sola no reconstruye la secuencia tras interrupción. | Guardar estados de muestreo, RNG y selección con versión de esquema. | Comparar índices y pérdidas de una secuencia sintética continua con otra interrumpida y restaurada. |
| H08 · P1 · confirmado | `e5/render_final.py:84–94`, `detail_luma`, `render_song`; `model3/review_video.py:279`, `evaluate` | Cinco rutas comunes difieren; el render local coincide con la copia de detalle del pod. Tres módulos locales de `model` coinciden con `model2` remoto. | El nombre de carpeta no basta para identificar el ejecutable. | Registrar hashes de código e importaciones efectivas antes de cada ejecución. | Contrastar `matching_pod_paths`, `__file__` y hash registrado; rechazar divergencias inesperadas. |
| H09 · P2 · confirmado | `e4/architecture22.py:141–155`, `Generator.forward` | A 250×250 la concatenación recibió 30 y 31 antes de alcanzar la interpolación final. 256 y 512 funcionaron. | Una dimensión admitida por el constructor puede fallar en inferencia. | Declarar tamaños compatibles o alinear antes de concatenar. | Probar tamaños pares, impares y rectangulares, con política explícita de error o recorte. |
| H10 · P2 · confirmado | `model3/review_video.py:279`, `evaluate`; `e5/evaluate_final.py:307`, `evaluate_reverse`; `e5/render_final.py:70`, `encoder_command` | Complejidades 57 y 49; cuatro copias AST de `encoder_command`. | Cambios de protocolo pueden divergir entre versiones. | Extraer medición y serialización conservando adaptadores por etapa. | Comparar JSON y metadatos antes/después con fixtures deterministas y tolerancias explícitas. |
| H11 · P2 · hipótesis de coste | `e5/train_joint.py:61–68,354,440–473`, `calibrate_expression`, `main` | Conversión de escalares CUDA a Python y recorridos de autograd retenidos. El control matricial con lectura escalar subió de 0,899 a 0,924 ms. | Posibles esperas del host. El control no cuantifica el coste real del entrenamiento. | Perfilar por separado sincronización, calibración y escritura antes de optimizar. | Trazas CPU/CUDA pareadas con y sin lectura inmediata, conservando pesos y salidas. |
| H12 · P2 · confirmado | `e5/evaluate_final.py:172–249`, `evaluate_song`; `e5/render_final.py:94–152`, `render_song` | La liberación explícita de capturas está después del bucle; hay excepciones previas. | No se garantiza liberación inmediata en rutas de fallo. No se demostró fuga acumulada. | Encapsular la vida de capturas en `try/finally`. | Simular lectura fallida y exigir cierre de todas las capturas y del codificador. |
| H13 · P2 · confirmado | `e5/train_joint.py:49,306`, `main`; `e5/render_final.py:196–203`, `render_reverse` | Existe selección CPU/CUDA y además autocast CUDA y tensores explícitamente CUDA. Las dependencias del entorno local difieren. | La ejecución CPU integral no está acreditada. | Declarar dispositivos y precisiones por etapa y validar al iniciar. | Prueba de contrato de dispositivo, dtype y forma antes de procesar datos. |
| H14 · P1 · histórico | `resultados/rwyek7agno1aai/v1/train_hybrid.py:276–278`, `main`; `model/train_hybrid.py:316–319`, `main` | V1 minimizaba coseno − 0,1·L1. La versión posterior usa `is_better` para maximizar. | El artefacto histórico llamado `best` no equivale al máximo de ese criterio. | Etiquetar las referencias por hash, época y criterio. | Recalcular el máximo y contrastarlo con `model/test_hybrid.py:46`, `test_maximize_validation`. |

## Objetivo matemático implementado

Para un fotograma objetivo `x`, código normalizado `z` y salida `y=G(x,z)`, E5 promedia las dos direcciones. `M(v,w)` expande la máscara por canal, calcula `Σ(vw)/max(Σw,10⁻⁴)` por muestra y promedia solo áreas mayores que 10⁻⁴. Si ninguna es válida devuelve cero (`e4/train_e4.py:291–296`). `m` denota máscara facial.

| Término E5 | Definición o reducción | Peso |
|---|---|---:|
| Fondo | `M(abs(y−x),1−m)` | 1,853359 |
| SSIM | `M(1−SSIM,1−MaxPool7(m))` | 0,825 |
| Color | `M(SmoothL1β(chroma(y),chroma(x)),1−m)` con β=0,035 | 5,442347 |
| Baja frecuencia | `M(abs(AvgPool16(y−x)),AvgPool16(m))` | 1,094026 |
| Identidad | Media de `1−⟨AdaFace(vista(y)),z⟩` | 3,3 |
| Reconstrucción propia | `L1 + 0,2·(1−media SSIM)` en un lote mixto | 5 |
| Adversarial | `−media D(y) · clip((paso−80)/120,0,1)` | 0,12 |
| DINO | Media entre capas de `L1(Ty Tyᵀ,Tx Txᵀ)` para tokens normalizados, cada cuarto paso | 2,25 nominal; H01 |
| Expresión | `M(abs(Ky ∗ luminancia(y−x)),región)`; Sobel vertical dividido por 8 | Adaptativo |

Fuentes: `e5/train_joint.py:338–442`, `e4/train_e4.py:127–145,307–312`, `version5/metrics.json` → `weights`. La referencia Gram es la estructura de la toma que conduce el gesto. `λexpr=clip(0,2·‖∇W(3,3 Lid)‖/max(‖∇W Lexpr‖,10⁻⁸),0,100)`; `W` es la capa de salida. Las normas se separan del grafo. La proporción se refiere a esa capa antes de recortar gradientes, no a toda la red. E6 combina ejes y sube la razón a 0,30.

`SSIM=((2μxμy+C1)(2cov+C2))/((μx²+μy²+C1)(σx²+σy²+C2))`. Ventana uniforme 7×7, bordes sin contar relleno, FP32 tras mapear a [0,1], varianzas truncadas a cero, `C1=0,01²`, `C2=0,03²`. Es una métrica espacial pese al nombre `stft_ssim_map` (`e4/architecture22.py:197–220`). El ensayo idéntico dio 1,0.

El discriminador usa `media_escalas(E[max(0,1−D(real))]+E[max(0,1+D(fake))])`. En E5 las predicciones se separan para entrenar D; para G se congela D y se conserva el camino a la entrada. D se actualiza desde el paso 65; la rampa de G es positiva después del 80. Recorte de norma D/G: 2/1. EMA: `θ̄←dθ̄+(1−d)θ`, `d=min(0,999,(1+t)/(10+t))`; copia de buffers. Véanse `e4/architecture22.py:223–234`, `e5/train_joint.py:342–376,465–470` y `e4/train_e4.py:323–329`.

## Qué se puede comparar

Para cada sentido `S = cos_deseado − 0,5·(cos_opuesto + L1_propia + L1_fondo)`. Se usa ArcFace en el monitor. E5/E6 promedian 50:50; E7 usa 70:30 y E8 solo el directo. La expresión se registra por separado. Se recalcularon candidatos raw y EMA desde `history`, sin inferencia adicional.

| Etapa | Épocas / pasos | Mejor EMA · época | Objetivo de selección | Candidatos comprobados | Pasos DINO / diagnósticos de gradiente DINO |
|---|---:|---:|---:|---:|---:|
| E5 | 38 / 2.622 | 28 | 0,709754 | 76 | 656 / 0 |
| E6 | 15 / 1.035 | 1 | 0,708803 | 30 | 259 / 0 |
| E7 | 10 / 690 | 1 | 0,706072 | 20 | 173 / 0 |
| E8 | 21 / 1.449 | 15 | 0,766363 | 42 | 363 / 73 |

En E0–E3, `model3/train_hybrid.py:230–235` separa bloques con dos márgenes de 16 y `round(0,15·(n−32))` ejemplos para validación y prueba respectivamente. `model3/review_video.py:86–107,133–168` selecciona por validación. La separación temporal dentro de una toma no demuestra transferencia a otras. E5 usa 549 y 378 recortes, con monitor de 52 por grupo. La validación comunicada por el usuario se consigna como antecedente. Los artefactos revisados no identifican otra toma independiente para estas mediciones.

### Video 1→2: resultados registrados

| Variante | Margen FaceNet | MAE apertura | MAE ocular | Cierres labiales / 24 | Oculares / 26 |
|---|---:|---:|---:|---:|---:|
| E3_tight | 0,2791 | 0,01946 | 0,07768 | 0 | 0 |
| E5 | 0,1611 | 0,01989 | 0,04252 | 24 | 22 |
| E8 | 0,2620 | 0,03694 | 0,06261 | 0 | 9 |

Fuentes: `resultados/rwyek7agno1aai/version{5,8}/evaluation_song.json`, claves `summary`, `lips_33`, `eyes_139`. E5 y E8 corresponden a pasadas distintas con controles comunes. Cada pasada tuvo 4.546 filas completas de 4.624, 52 muestras FaceNet y 154 ArcFace. El margen medio FaceNet es `media(cos_fuente−cos_destino)`. En 2→1 se invierte el signo de la diferencia para favorecer la identidad deseada. Son diferencias de similitud entre representaciones. No miden un porcentaje de realismo.

`e4/expressions.py:30–41` calcula EAR por ojo como dos distancias verticales sobre dos veces el ancho; MAR divide la separación 13–14 por el ancho 61–291. La apertura usada para `mouth_r` y `mouth_mae` emplea distancia 33–263 en el denominador. Correlación de Pearson y MAE miden asociación y desviación absoluta respectivamente. `e5/evaluate_final.py:87–101,251–279` compensa flujo del original y calcula residuo gris absoluto en la intersección facial. El p95 del exceso usa diferencias pareadas, no diferencias entre percentiles. Los cierres a 33 y 139 s usan MAR ≤0,04 y EAR medio ≤0,16; representan sensibilidad condicional en dos ventanas.

En 2→1, `version5/evaluation_reverse.json` registra 11.601 pares de flujo, 120 muestras ArcFace y 41 FaceNet. La cobertura de puntos faciales fue 53,32 %. Los casos consecutivos comparten pose, luz y contenido; tratarlos como observaciones independientes estrecharía artificialmente los intervalos. Faltan réplicas por semilla y tomas para estimar variación entre secuencias. Para una nueva comparación, fijar antes los criterios de exclusión, muestrear por toma y por bloques temporales y estimar intervalos pareados sobre la misma intersección. No se infiere significación a partir de estas tablas.

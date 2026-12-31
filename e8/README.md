# E8 · especialista dirección 1→2 (canción con cara fuente)

Etapa S. Tras descartar E6 y E7, este entrenamiento crea un generador especializado solo en la dirección que importa para la canción (destino→origen), desde cero y con todo el material (378 recortes destino, 549 origen). El modelo bidireccional E5 se conserva para la dirección 2→1 y no se modifica.

## Diseño

- Inicialización aleatoria, semilla 20261231, arquitectura `architecture22` corregida, BF16, lote 8, 69 pasos/época, lr constante 2×10⁻⁴ para G y 8×10⁻⁵ para D.
- Pérdidas de E5/E3 controladas: pesos `controlled/weights.json` (`id` 3,3; `dino` 2,25; resto igual), máscara adaptativa para fondo y color, `lowfreq` dentro de la cara, rama autoconstrucción mixta y gramas DINOv2 del objetivo.
- Solo dirección objetivo→fuente: el falso se genera desde el recorte destino con `z_src`; el discriminador compara recortes reales de origen contra los falsos; AdaFace acerca la salida a `z_src`; D se actualiza desde el paso 65.
- Expresión vertical Sobel en ojos/cejas/boca, calibrada al 20 % del gradiente de identidad (igual que E5).
- Selección por **forward score** del monitor fijo de 52 instantes: `forward_source − 0,5·(forward_target + self_forward + background_forward)`. Línea base E5: 0,70774; E5 alcanzó 0,7304 hacia su época 10 antes de que el entrenamiento bidireccional priorizara 2→1.
- Parada: máximo 24 épocas, mínimo 8, paciencia 6.

## Archivos

- `train_forward.py`: entrenamiento S; guarda `version8/model/checkpoints/{best,latest}.pt`, `metrics.json`, `selection.json`, vectores y progreso.
- `render_forward.py`: render de la canción (`song`); también conserva la rutina inversa pero no se usa para este especialista.
- `evaluate_forward.py`: evaluación pareada privada de la canción con columnas original, C, E3 y S.
- `review_forward.py`: hoja `version8/final/review_forward.png` con columnas original, E3_tight, E5 y S (solo canción).
- `test_forward.py`: 3 pruebas de score, pesos y gradiente de expresión.

## Estado

- 21 épocas, 1.449 pasos. Selección EMA de época 15, paso 1035, puntuación 0,766363 en el monitor de entrenamiento. Se renderizó y evaluó la canción. Audio idéntico; 13 archivos contrastados por SHA-256, incluidos ambos checkpoints.
- Sobre la misma toma, margen FaceNet 0,2620 (E3_tight 0,2791; E5 0,1611). MAE de apertura 0,03694 (E5 0,01989); cierres críticos labiales 0/24 y oculares 9/26. Sin reserva independiente.
- Resultados privados: `resultados/`.

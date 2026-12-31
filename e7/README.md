# E7 · ajuste fino de fidelidad (dirección 1→2 prioritaria)

Etapa H. Nace tras descartar E6. Parte del EMA de E5 (época 28, paso 1932) y busca recuperar fidelidad de identidad sin perder los gestos aprendidos, con un ajuste más conservador y menos cómputo que E6.

## Diseño

- **Arranque:** generador y EMA de `version5/model/checkpoints/best.pt`; discriminador y Adam D de `version5/model/checkpoints/latest.pt`; optimizador G nuevo.
- **Loss:** pesos de E5 con `id` 3,6 y `dino` 2,25; expresión vertical Sobel original calibrada al 20 % del gradiente de identidad (sin gradiente horizontal ni ratio 0,30 de E6).
- **Dirección:** 0,70 para 1→2 y 0,30 para 2→1 en pérdidas del generador; el discriminador mantiene 0,5/0,5. El objetivo de selección es el mismo score ponderado 0,70/0,30 del monitor fijo de 52 instantes; el score promedio de E5 en el mismo monitor es 0,709754 y el ponderado 0,708948.
- **Ritmo:** LR coseno de 4×10⁻⁵ a 3×10⁻⁶ (factor 0,075) en G y D; hasta 24 épocas de 69 pasos, mínimo 10 y paciencia 6. Semilla 20261231, BF16.
- **Controles:** `version7/selection.json` registra `improved_over_e5`, `score`, `average_score`, pesos y SHA-256 del mejor estado. Solo se renderiza si supera a E5 en el score ponderado.

## Archivos

- `train_fidelity.py`: entrenamiento H; guarda `version7/model/checkpoints/{best,latest}.pt`, `metrics.json`, `selection.json`, vectores y progreso.
- `render_fidelity.py`: render 1→2 (`song`) y 2→1 (`reverse`) con manifiestos en `version7/final/`.
- `evaluate_fidelity.py`: evaluación pareada privada con columnas original, C, E3 y H; no exporta imágenes del video 1.
- `review_fidelity.py`: hoja `version7/final/review_fidelity.png` con columnas original, E3_tight, E5 y H (solo canción).
- `test_fidelity.py`: 3 pruebas de score ponderado, pesos/LR y pérdida vertical.

## Estado y resultado

- **Descartado.** Parada temprana en época 10 (690 pasos), mejor EMA época 1 con score ponderado **0,70607** frente a E5 0,708948. El forward score también bajó (0,7045→0,6919): continuar con Adam/LR bajo desde el EMA no recuperó identidad. No se renderizó.
- Pruebas locales/remotas: 3 pasaron; Ruff y Pyright sin errores.
- Resultados privados: `resultados/` (pendiente de copiar si se necesita).

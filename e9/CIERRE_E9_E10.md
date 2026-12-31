# Cierre E9 y prueba E10 · 31 de diciembre de 2026

**E9 es el último modelo entrenado.** La selección corresponde a EMA de la época 16. E10 mide inferencia sintética con esos pesos. Se canceló el video inverso. La L4 fue terminada (204, cero pods al cierre).

## Evidencia

- [Entrenamiento y recuperación](README.md): 456/321 recortes para entrenamiento, 93/56 para validación interna; uno excluido. Centros y vectores calculados solo con entrenamiento. Lote 8, 256², semilla 20261231. DINO conectado, salida FP32 bajo BF16. 26 épocas, 1.794 pasos consecutivos y 449 activaciones DINO. Mejor puntuación interna 0,628807; parada tras diez épocas sin mejora.
- [Pruebas L4](../auditoria_tecnica/l4/README.md): 16 P0, cinco de video, una de reinicio Adam/EMA y cuatro de E9. La cobertura histórica de P0 no mide E9.
- [Resultados privados](../resultados/ilmc3p8pk8ss8q/e9_final26/): diez archivos verificados por SHA-256 antes del render. `checkpoints/best.pt` contiene los pesos elegidos; `latest.pt` permite continuar desde la época 26. Se cargaron ambos en el pod. `song.mp4` se verificó aparte frente a `song.render.json`: 4.624 fotogramas, cero omitidos, audio y tiempos de presentación conservados.

## Comparación 1→2

[Mediciones](../resultados/ilmc3p8pk8ss8q/e9_final26/comparison.json) de [compare_song.py](compare_song.py): un instante por segundo, 151/154 válidos comunes. Cierre si apertura relativa ≤0,04. Mayor margen de identidad y menor error absoluto medio son preferibles.

| Modelo | Margen | Boca | Ojos | Cierres recuperados | Falsos cierres |
|---|---:|---:|---:|---:|---:|
| E5 | 0,4114 | 0,0318 | 0,0434 | 11/11 | 3/140 |
| E8 | 0,5270 | 0,0619 | 0,0651 | 2/11 | 0/140 |
| E9 | 0,4479 | 0,0366 | 0,0460 | 10/11 | 0/140 |

E9 mejora el margen frente a E5 y recupera más cierres que E8. E5 conserva los menores errores de apertura. Comparación descriptiva de una misma grabación, sin prueba independiente ni medición continua de sincronía.

## E10 y próximos controles

[Código](../e10/bench.py) y [mediciones](../e10/results.json): 12 configuraciones, cinco repeticiones, ocho entradas sintéticas. Mediana por imagen de 7,132 ms en FP32 lote 1 a 3,951 ms en BF16 con salida FP32, `channels_last`, lote 4 (−44,6 %). Pico de tensores 388 MiB, error absoluto medio máximo entre repeticiones 0,00185. Falta medir el render completo y la calidad sobre material autorizado.

[Propuestas](MEJORAS.md): guardar candidatos por dirección, evaluar secuencias consecutivas y una toma independiente, probar aumentación sincronizada y aislar el efecto de la compuerta espacial. Requieren autorización nueva para cómputo.

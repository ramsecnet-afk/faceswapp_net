# Auditoría técnica de `faceswap_yeshua`

Índice de consulta. El estado actual y los pendientes están en [ESTADO_CIERRE_20261231.md](ESTADO_CIERRE_20261231.md).

## Informe base

- [AUDITORIA_TECNICA.md](AUDITORIA_TECNICA.md)
- [ARCHITECTURE.md](ARCHITECTURE.md)
- [TEST_REPORT.md](TEST_REPORT.md)
- [PERFORMANCE_REPORT.md](PERFORMANCE_REPORT.md)
- [TECHNICAL_ROADMAP.md](TECHNICAL_ROADMAP.md)
- [CODE_METRICS.json](CODE_METRICS.json)
- [DEPENDENCY_MATRIX.json](DEPENDENCY_MATRIX.json)

## Trabajo posterior

- [p0/README.md](p0/README.md): gradientes DINO, nueve pérdidas, precisión mixta, entrenador diagnóstico, reinicio y cobertura.
- [benchmarks/README.md](benchmarks/README.md): remuestreo CPU/GPU y serialización de Autograd.
- [p2_video/README.md](p2_video/README.md): contrato de video sintético, audio, omisiones y limpieza de recursos.

## Estado de infraestructura

Al cierre del 31 de diciembre de 2026, el pod `rwyek7agno1aai` fue **terminado**; no hay pods, endpoints ni clusters activos. El plan para mañana está en [PLAN_ENTRENAMIENTO_20260101.md](PLAN_ENTRENAMIENTO_20260101.md) y el manifiesto local en [manifiesto_reanudacion.json](manifiesto_reanudacion.json). No se ejecutó entrenamiento nuevo.

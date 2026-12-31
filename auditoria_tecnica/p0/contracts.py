"""Contratos de auditoría independientes de los entrenadores históricos."""

import math
from statistics import correlation

import torch
from torch import Tensor, nn


def paired_gram(
    teacher: nn.Module, forward: Tensor, reverse: Tensor, target: Tensor, source: Tensor,
    forward_weight: float = 0.5,
) -> Tensor:
    """Los argumentos ya contienen el subconjunto de muestras que se quiere comparar."""
    if teacher.training or any(p.requires_grad for p in teacher.parameters()):
        raise ValueError("El profesor debe estar congelado y en evaluación")
    if not 0 <= forward_weight <= 1 or not len(forward):
        raise ValueError("Peso o lote inválido")
    if not (forward.shape == reverse.shape == source.shape == target.shape):
        raise ValueError("Lotes incompatibles")
    with torch.no_grad():
        references = list(zip(teacher(target), teacher(source), strict=True))
    predictions = teacher(torch.cat([forward, reverse]))
    losses = []
    for gram, (ref_f, ref_r) in zip(predictions, references, strict=True):
        f, r = gram.split(len(forward))
        if f.shape != ref_f.shape or r.shape != ref_r.shape:
            raise ValueError("Matrices Gram incompatibles")
        losses.append(forward_weight * (f - ref_f.detach()).abs().mean()
                      + (1 - forward_weight) * (r - ref_r.detach()).abs().mean())
    return torch.stack(losses).mean()


def gradients(terms: dict[str, Tensor], weight: Tensor) -> dict[str, Tensor | str]:
    """Diagnóstico por término activo sin acumular en .grad ni consumir el grafo."""
    result: dict[str, Tensor | str] = {}
    for name, loss in terms.items():
        if not torch.isfinite(loss):
            result[name] = "nonfinite"
            continue
        grad = None
        if loss.requires_grad:
            grad = torch.autograd.grad(loss, weight, retain_graph=True, allow_unused=True)[0]
        if grad is None:
            result[name] = "disconnected"
        elif not torch.isfinite(grad).all():
            result[name] = "nonfinite"
        elif not grad.any():
            result[name] = "zero"
        else:
            result[name] = grad.detach()
    return result


def paired_metrics(
    original: list[float | None], predictions: dict[str, list[float | None]], threshold: float
) -> dict:
    """Las listas deben compartir el mismo eje temporal antes de eliminar ausencias."""
    if not predictions or not math.isfinite(threshold):
        raise ValueError("Se requieren predicciones y umbral finito")
    rows = zip(original, *predictions.values(), strict=True)
    valid = [i for i, row in enumerate(rows) if all(v is not None and math.isfinite(v) for v in row)]
    if not valid:
        raise ValueError("Sin índices válidos comunes")
    ref = [v for i in valid if (v := original[i]) is not None]
    closed = sum(x <= threshold for x in ref)
    opened = len(valid) - closed
    models = {}
    for name, values in predictions.items():
        pred = [v for i in valid if (v := values[i]) is not None]
        pairs = list(zip(ref, pred, strict=True))
        tp = sum(x <= threshold and y <= threshold for x, y in pairs)
        fp = sum(x > threshold and y <= threshold for x, y in pairs)
        models[name] = {
            "true_closed": tp, "false_closed": fp,
            "recall": tp / closed if closed else None,
            "false_positive_rate": fp / opened if opened else None,
            "mae": math.fsum(abs(x - y) for x, y in pairs) / len(valid),
            "correlation": correlation(ref, pred) if len(set(ref)) > 1 and len(set(pred)) > 1 else None,
        }
    return {"indices": valid, "total": len(original), "valid": len(valid),
            "closed": closed, "open": opened, "models": models}

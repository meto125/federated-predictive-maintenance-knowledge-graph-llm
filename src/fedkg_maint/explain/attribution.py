"""Model evidence for explanations: Integrated Gradients (Sundararajan et al. 2017).

The baseline is the all-zeros input, which after local z-normalisation means
"every sensor at this factory's normal operating level". Attributions then
answer: which inputs moved the prediction away from a healthy-machine output?
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn


def integrated_gradients(
    model: nn.Module,
    x: torch.Tensor,
    target: Callable[[torch.Tensor], torch.Tensor],
    steps: int = 32,
) -> torch.Tensor:
    """Attribution per input element for a single example ``x`` (no batch dim).

    Completeness: attributions sum to target(x) - target(baseline), up to the
    Riemann-sum approximation error.
    """
    model.eval()
    x = x.to(next(model.parameters()).device)
    baseline = torch.zeros_like(x)
    alphas = torch.linspace(1.0 / steps, 1.0, steps, device=x.device).view(-1, *([1] * x.dim()))
    path = (baseline + alphas * (x - baseline)).requires_grad_(True)
    outputs = target(model(path))
    (grads,) = torch.autograd.grad(outputs.sum(), path)
    return ((x - baseline) * grads.mean(dim=0)).cpu()

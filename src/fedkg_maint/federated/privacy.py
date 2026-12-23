"""Privacy mechanisms on model updates (brief step 5).

1. **Client-level differential privacy (DP-FedAvg, McMahan et al. 2018).**
   Every client clips its update to L2 norm ``C`` and adds Gaussian noise so
   that the *sum* of updates carries N(0, (sigma*C)^2) per coordinate. Noise is
   added in a distributed way (each of m clients adds variance (sigma*C)^2/m),
   which is safe only together with secure aggregation, because the server then
   sees only the sum. Privacy unit: an entire factory's contribution.
2. **Rényi-DP accountant** for T rounds of the Gaussian mechanism with full
   participation (no subsampling amplification is claimed).
3. **Secure aggregation (Bonawitz et al. 2017, simplified).** Updates are
   fixed-point encoded into the ring Z_{2^64}; every client pair shares a
   pseudo-random mask that one adds and the other subtracts, so masks cancel
   in the sum and the server learns only the aggregate. Simplifications: pair
   seeds come from a trusted RNG instead of a Diffie-Hellman exchange, and
   client dropout recovery is not implemented.
4. **Loss-threshold membership inference (Yeom et al. 2018)** to measure what
   the released model still leaks about individual engines.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

# --------------------------------------------------------------------------- DP


def clip_update(delta: torch.Tensor, clip: float) -> tuple[torch.Tensor, bool]:
    """Scale ``delta`` to L2 norm at most ``clip``. Returns (clipped, was_clipped)."""
    norm = float(delta.norm())
    if norm <= clip:
        return delta, False
    return delta * (clip / norm), True


def client_noise(
    shape: torch.Size,
    noise_multiplier: float,
    clip: float,
    n_clients: int,
    generator: torch.Generator,
) -> torch.Tensor:
    """This client's share of the Gaussian noise (std sigma*C/sqrt(m))."""
    std = noise_multiplier * clip / math.sqrt(n_clients)
    return torch.randn(shape, generator=generator, dtype=torch.float64) * std


RDP_ORDERS = np.concatenate([np.linspace(1.01, 10, 300), np.linspace(10.5, 512, 400)])


def gaussian_rdp_epsilon(noise_multiplier: float, rounds: int, delta: float) -> float:
    """(epsilon, delta)-DP of ``rounds`` adaptive Gaussian mechanisms with
    sensitivity C and noise std sigma*C: RDP(alpha) = rounds * alpha / (2 sigma^2),
    converted with epsilon = min_alpha RDP(alpha) + log(1/delta) / (alpha - 1)."""
    if noise_multiplier <= 0:
        return math.inf
    rdp = rounds * RDP_ORDERS / (2.0 * noise_multiplier**2)
    return float(np.min(rdp + math.log(1.0 / delta) / (RDP_ORDERS - 1.0)))


# ---------------------------------------------------------------- Secure aggregation

FRACTION_BITS = 24
_SCALE = float(1 << FRACTION_BITS)


def encode(vector: np.ndarray) -> np.ndarray:
    """Fixed-point encode into uint64 (two's complement wrap-around = mod 2^64)."""
    return np.round(vector * _SCALE).astype(np.int64).view(np.uint64)


def decode(encoded: np.ndarray) -> np.ndarray:
    return encoded.view(np.int64).astype(np.float64) / _SCALE


def pairwise_masks(n_clients: int, size: int, seed: int) -> list[np.ndarray]:
    """Mask_i = sum_{j>i} PRG(s_ij) - sum_{j<i} PRG(s_ji) (mod 2^64); sum_i Mask_i = 0."""
    seeds = np.random.SeedSequence(seed).spawn(n_clients * n_clients)
    masks = [np.zeros(size, dtype=np.uint64) for _ in range(n_clients)]
    for i in range(n_clients):
        for j in range(i + 1, n_clients):
            rng = np.random.default_rng(seeds[i * n_clients + j])
            shared = rng.integers(
                0, np.iinfo(np.uint64).max, size=size, dtype=np.uint64, endpoint=True
            )
            masks[i] += shared  # uint64 arithmetic wraps modulo 2^64
            masks[j] -= shared
    return masks


def mask_updates(vectors: list[np.ndarray], seed: int) -> list[np.ndarray]:
    """What each client actually uploads: its encoded vector plus its mask."""
    masks = pairwise_masks(len(vectors), len(vectors[0]), seed)
    return [encode(v) + m for v, m in zip(vectors, masks, strict=True)]


def unmask_sum(masked: list[np.ndarray]) -> np.ndarray:
    """Server side: summing the masked uploads cancels the masks."""
    total = np.zeros_like(masked[0])
    for upload in masked:
        total += upload
    return decode(total)


def secure_sum(vectors: list[np.ndarray], seed: int) -> np.ndarray:
    return unmask_sum(mask_updates(vectors, seed))


# ---------------------------------------------------------------- Membership inference


def membership_inference_auc(member_losses: np.ndarray, non_member_losses: np.ndarray) -> float:
    """AUC of the attack "lower loss => member". 0.5 = no measurable leakage."""
    labels = np.concatenate([np.ones(len(member_losses)), np.zeros(len(non_member_losses))])
    scores = -np.concatenate([member_losses, non_member_losses])
    return float(roc_auc_score(labels, scores))

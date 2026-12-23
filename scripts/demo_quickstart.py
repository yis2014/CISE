"""Quickstart demonstration of CISE on multivariate oscillatory time series.

Illustrates:
1. Single-series prefix fitting, offline anomaly localization, and causal online detection.
2. Multi-entity fitting across heterogeneous initial phases and baselines (cross-entity transfer).
3. Orthogonal residual decomposition (Law residual L vs. State residual S) and constrained
   initial state recovery via ``detector.explain()``.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from cise import CISE


def _simulate_oscillator(
    length: int,
    phase: float,
    radius: float,
    offset: np.ndarray,
    rng: np.random.Generator,
    period: float = 48.0,
    noise_std: float = 0.035,
) -> np.ndarray:
    t = np.arange(length, dtype=float)
    omega = 2.0 * np.pi / period
    c1 = radius * np.cos(omega * t + phase)
    c2 = radius * np.sin(omega * t + phase)
    c3 = 0.8 * radius * np.cos(omega * t + phase + 0.6)
    c4 = 0.8 * radius * np.sin(omega * t + phase + 0.6)
    clean = np.column_stack([c1, c2, c3, c4]) + offset[None, :]
    return clean + rng.normal(0.0, noise_std, size=clean.shape)


def main() -> None:
    rng = np.random.default_rng(42)

    # 1. Generate 3 normal reference entities with different initial phases and load offsets
    sources = [
        _simulate_oscillator(720, phase=0.2, radius=1.00, offset=np.array([0.0, 0.0, 0.0, 0.0]), rng=rng),
        _simulate_oscillator(720, phase=1.9, radius=0.95, offset=np.array([1.2, -0.8, 0.5, -0.4]), rng=rng),
        _simulate_oscillator(720, phase=4.1, radius=1.05, offset=np.array([-0.9, 1.1, -0.6, 0.7]), rng=rng),
    ]

    # 2. Target unseen entity at a new initial phase & baseline, with two injected anomalies:
    #    - Interval [260, 310): cross-channel coupling break (violates shared dynamical law -> high L)
    #    - Interval [480, 530): stalled oscillation collapsed near baseline (violates state manifold -> high S)
    target_offset = np.array([0.6, -0.5, 0.3, -0.2])
    target = _simulate_oscillator(720, phase=3.0, radius=1.00, offset=target_offset, rng=rng)
    labels = np.zeros(len(target), dtype=int)

    target[260:310, 0] *= -1.0
    labels[260:310] = 1

    target[480:530] = target_offset[None, :] + rng.normal(0.0, 0.02, size=(50, 4))
    labels[480:530] = 1

    # 3. Fit CISE on CPU (no pretraining, no gradient optimization)
    detector = CISE().fit(sources)

    offline_scores = detector.score(target, causal=False)
    online_scores = detector.score(target, causal=True)

    print("Fitted CISE model summary:", {k: v for k, v in detector.metadata().items() if k != "fit_sha256"})
    print(f"Cross-entity Offline Localization AUROC : {roc_auc_score(labels, offline_scores):.4f}")
    print(f"Cross-entity Online Detection AUROC     : {roc_auc_score(labels, online_scores):.4f}")

    # 4. Inspect orthogonal Law/State residual decomposition at normal vs. anomalous endpoints
    endpoints = [200, 290, 515]
    info = detector.explain(target, endpoints)
    for idx, t_end in enumerate(endpoints):
        tag = "Normal" if labels[t_end] == 0 else ("Law-breaking" if t_end < 400 else "State-collapse")
        print(
            f"t={t_end:3d} ({tag:14s}) | Law L={info['law'][idx]:8.3f} | "
            f"State S={info['state'][idx]:8.3f} | sum(beta)={info['weights'][idx].sum():.6f}"
        )


if __name__ == "__main__":
    main()

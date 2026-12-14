"""
metrics.py — Within-lifetime learning metrics over per-trial outcomes (plan D6).

    criterion_trial(outcomes)  first trial t at which two consecutive,
                               non-overlapping windows [t, t+w) and [t+w, t+2w) both
                               reach ≥ acc (default 16/20). Returns n_trials if never.
    final_accuracy(outcomes)   mean over the last `n` trials.

Why two windows: scanning ONE trailing 20-trial window across 200 trials lets 23%
of pure-chance lifetimes "pass" somewhere; requiring the criterion to hold for 40
trials brings that to ~0.19% (simulated, tested).
"""

from __future__ import annotations

import math

import jax.numpy as jnp


def criterion_trial(outcomes: jnp.ndarray, window: int = 20, acc: float = 0.8) -> jnp.ndarray:
    n = outcomes.shape[-1]
    if n < 2 * window:
        return jnp.asarray(n, jnp.int32)
    k = math.ceil(acc * window - 1e-9)                    # 16 of 20
    c = jnp.concatenate([jnp.zeros(1), jnp.cumsum(outcomes)])
    win = c[window:] - c[:-window]                         # win[t] = sum outcomes[t:t+w]
    ok = (win[: n - 2 * window + 1] >= k) & (win[window: n - window + 1] >= k)
    return jnp.where(jnp.any(ok), jnp.argmax(ok), n).astype(jnp.int32)


def final_accuracy(outcomes: jnp.ndarray, n: int = 50) -> jnp.ndarray:
    return jnp.mean(outcomes[-n:])

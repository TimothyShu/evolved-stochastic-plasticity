"""
meta.py — per-neuron metaplasticity (Stage 3).

Each post neuron j scales its own learning step:

    η_j = η · g_j,   log g_j = clip(k_s·S − k_r·(r̄_j − ½), ±L)

    r̄_j = (R_j + ½·q0) / (Q_j + q0)          reward rate weighted by j's own activity
    R_j ← λ_r R_j + (1 − λ_r)·r·a_j           a_j = j's spike count this trial
    Q_j ← λ_r Q_j + (1 − λ_r)·a_j
    S   ← λ_s S   + (1 − λ_s)·|δ|            global surprise (EMA of |r − r̄|)

λ = exp(−1/τ) per trial; q0 = 1 spike (prior r̄_j = ½ until the neuron has fired).
Locality: a neuron uses only its own spike count and the two broadcast signals (r, δ).
All updates happen at reward events. The gain applied to the CURRENT event's δ is
computed from the state BEFORE that event's outcome is folded in, so a reward cannot
shrink the very step that credits it.

Sign of k_r is evolved: k_r > 0 is "consolidate when my firing is rewarded, explore
when it is not" (Tim's hypothesis); k_r < 0 the opposite; k_r ≈ 0 no use.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

Q0 = 1.0   # pseudo-count, spikes


class MetaState(NamedTuple):
    cnt: jnp.ndarray    # [N] spikes this trial (reset at trial start)
    R: jnp.ndarray      # [N] EMA of r·a_j
    Q: jnp.ndarray      # [N] EMA of a_j
    S: jnp.ndarray      # scalar EMA of |δ|
    gain: jnp.ndarray   # [N] step multiplier in force (set at the last reward event)


def init(n: int) -> MetaState:
    z = jnp.zeros(n, jnp.float32)
    return MetaState(cnt=z, R=z, Q=z, S=jnp.zeros((), jnp.float32), gain=jnp.ones(n, jnp.float32))


def r_bar(ms: MetaState) -> jnp.ndarray:
    return (ms.R + 0.5 * Q0) / (ms.Q + Q0)


def gain(ms: MetaState, rp, log_max: float) -> jnp.ndarray:
    return jnp.exp(jnp.clip(rp.k_s * ms.S - rp.k_r * (r_bar(ms) - 0.5), -log_max, log_max))


def on_event(ms: MetaState, event, reward, delta, rp, log_max: float) -> MetaState:
    """At a reward event: fix the gain from the pre-event state, then fold in r, |δ|, a_j."""
    g = gain(ms, rp, log_max)
    lr, ls = jnp.exp(-1.0 / rp.tau_r), jnp.exp(-1.0 / rp.tau_s)
    a = ms.cnt
    new = MetaState(cnt=ms.cnt,
                    R=lr * ms.R + (1.0 - lr) * reward * a,
                    Q=lr * ms.Q + (1.0 - lr) * a,
                    S=ls * ms.S + (1.0 - ls) * jnp.abs(delta),
                    gain=g)
    return MetaState(*(jnp.where(event, n, o) for n, o in zip(new, ms)))


def reset_trial(ms: MetaState, start) -> MetaState:
    return ms._replace(cnt=jnp.where(start, 0.0, ms.cnt))

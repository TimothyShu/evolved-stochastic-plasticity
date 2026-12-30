"""
meta.py — per-neuron metaplasticity (Stage 3). Two signals (plasticity.meta_signal):

reward_rate (v1) — step from the neuron's reward-when-active rate and global surprise:

    η_j = η · exp(clip(k_s·S − k_r·(r̄_j − ½), ±L))
    r̄_j = (R_j + ½·q0) / (Q_j + q0);  R_j ← λ_r R_j + (1−λ_r)·r·a_j;  Q_j ← λ_r Q_j + (1−λ_r)·a_j
    S   ← λ_s S + (1−λ_s)·|δ|

credit_snr (v2) — step from how reliably the neuron's own fluctuations predict reward:

    s_j  = δ · (a_j − ⟨a_j⟩)                       one trial's credit sample
    c_j  ← λ c_j + (1−λ)·s_j                       mean credit
    v_j  ← λ v_j + (1−λ)·s_j²                      credit power
    ĉ_j, v̂_j = c_j, v_j / (1 − λⁿ)                  bias correction (n = trials seen)
    ρ_j  = |ĉ_j| / (√v̂_j + ε)                      credit SNR, in [0, 1]
    ρ̃_j  = max(0, ρ_j − κ/√n_eff)                  minus the noise floor; n_eff = min(n, (1+λ)/(1−λ))
    η_j  = η · clip(ρ̃_j^γ, 0, e^L)

    ⟨a_j⟩ ← λ⟨a_j⟩ + (1−λ)·a_j  (bias-corrected the same way), λ = exp(−1/τ_c).
    With zero true covariance, ĉ_j/σ_j has SD ≈ 1/√n_eff, so κ is a z-score threshold:
    an irrelevant neuron's step is exactly 0 except on chance crossings (γ > 0).
    γ = 0 → gain ≡ 1 (off). Nothing learns on the first trial when γ > 0 (no evidence yet).

Symbols: a_j spike count of neuron j this trial; δ = r − r̄ global reward-prediction error;
r reward; λ_* = exp(−1/τ_*) per trial; L = plasticity.meta_log_gain_max.

Locality: a neuron uses only its own spike count and the broadcast r, δ. All updates
happen at reward events; the gain applied to the CURRENT event's δ is computed from the
state BEFORE that event is folded in.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp

Q0 = 1.0     # pseudo-count, spikes (reward_rate)
EPS = 1e-6   # credit_snr denominator guard


class MetaState(NamedTuple):
    cnt: jnp.ndarray    # [N] spikes this trial (reset at trial start)
    R: jnp.ndarray      # [N] EMA of r·a_j                (reward_rate)
    Q: jnp.ndarray      # [N] EMA of a_j                  (reward_rate)
    S: jnp.ndarray      # scalar EMA of |δ|               (reward_rate)
    gain: jnp.ndarray   # [N] step multiplier in force (set at the last reward event)
    abar: jnp.ndarray   # [N] EMA of a_j (uncorrected)    (credit_snr)
    c: jnp.ndarray      # [N] EMA of s_j                  (credit_snr)
    v: jnp.ndarray      # [N] EMA of s_j²                 (credit_snr)
    n: jnp.ndarray      # scalar, reward events seen      (credit_snr)


def init(n: int) -> MetaState:
    z = jnp.zeros(n, jnp.float32)
    s = jnp.zeros((), jnp.float32)
    return MetaState(cnt=z, R=z, Q=z, S=s, gain=jnp.ones(n, jnp.float32), abar=z, c=z, v=z, n=s)


# ── reward_rate (v1) ─────────────────────────────────────────────────────────

def r_bar(ms: MetaState) -> jnp.ndarray:
    return (ms.R + 0.5 * Q0) / (ms.Q + Q0)


def _gain_rate(ms, rp, log_max):
    return jnp.exp(jnp.clip(rp.k_s * ms.S - rp.k_r * (r_bar(ms) - 0.5), -log_max, log_max))


# ── credit_snr (v2) ──────────────────────────────────────────────────────────

def _lam(rp):
    return jnp.exp(-1.0 / rp.tau_c)


def credit_snr(ms: MetaState, rp):
    """(ρ_j, ρ̃_j) from the current state; both 0 before the first event."""
    lam = _lam(rp)
    corr = jnp.maximum(1.0 - lam ** ms.n, 1e-12)
    c_hat, v_hat = ms.c / corr, ms.v / corr
    rho = jnp.where(ms.n > 0, jnp.abs(c_hat) / (jnp.sqrt(v_hat) + EPS), 0.0)
    n_eff = jnp.minimum(ms.n, (1.0 + lam) / (1.0 - lam))
    floor = jnp.where(ms.n > 0, rp.kappa / jnp.sqrt(jnp.maximum(n_eff, 1.0)), jnp.inf)
    return rho, jnp.maximum(rho - floor, 0.0)


def _gain_snr(ms, rp, log_max):
    _, rt = credit_snr(ms, rp)
    return jnp.clip(jnp.power(rt, rp.gamma), 0.0, jnp.exp(log_max))


# ── shared ───────────────────────────────────────────────────────────────────

def gain(ms: MetaState, rp, log_max: float, signal: str = "reward_rate") -> jnp.ndarray:
    return _gain_snr(ms, rp, log_max) if signal == "credit_snr" else _gain_rate(ms, rp, log_max)


def on_event(ms: MetaState, event, reward, delta, rp, log_max: float,
             signal: str = "reward_rate") -> MetaState:
    """At a reward event: fix the gain from the pre-event state, then fold in this trial."""
    g = gain(ms, rp, log_max, signal)
    a = ms.cnt
    if signal == "credit_snr":
        lam = _lam(rp)
        corr = jnp.maximum(1.0 - lam ** ms.n, 1e-12)
        mean_a = jnp.where(ms.n > 0, ms.abar / corr, a)      # first trial: deviation 0
        s = delta * (a - mean_a)
        new = ms._replace(abar=lam * ms.abar + (1.0 - lam) * a,
                          c=lam * ms.c + (1.0 - lam) * s,
                          v=lam * ms.v + (1.0 - lam) * s * s,
                          n=ms.n + 1.0, gain=g)
    else:
        lr, ls = jnp.exp(-1.0 / rp.tau_r), jnp.exp(-1.0 / rp.tau_s)
        new = ms._replace(R=lr * ms.R + (1.0 - lr) * reward * a,
                          Q=lr * ms.Q + (1.0 - lr) * a,
                          S=ls * ms.S + (1.0 - ls) * jnp.abs(delta),
                          gain=g)
    return MetaState(*(jnp.where(event, nw, o) for nw, o in zip(new, ms)))


def reset_trial(ms: MetaState, start) -> MetaState:
    return ms._replace(cnt=jnp.where(start, 0.0, ms.cnt))

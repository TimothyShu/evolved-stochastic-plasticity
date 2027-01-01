"""
critic.py — A learned reward prediction, trained by closeness to the reward (Stage 3b).

Value synapses w (one per observation input channel) onto a value readout V. Each env step:

    φ ← a·φ + (1 − a)·rate/r_max       a = exp(−env_dt/critic_v_ms)      recent input, ~1 when on
    V  = Σ_i w_i φ_i / in_pop
    m  = r + γ·V − V_prev              γ = critic_x^(env_dt/move_ms)     the dopamine signal
    w ← max(0, w + μ·m·e)                                                 local: pre-trace × global m
    e ← c·γ·e + (1 − c)·φ              c = exp(−env_dt/critic_tau_ms)    closeness to the reward

m is used on e from BEFORE this step (credit goes to what preceded the change). critic_x is
the target: one move before the goal, V is driven to x times the reward response, two moves
before to x² and so on; learning stops there because m reaches 0. This is linear TD(λ) with
discount x per move. No explicit "subtract V at the reward" is needed: the place input goes
off at the goal, V falls to 0, and that fall IS the subtraction.

φ, e and V_prev reset at each trial start (like all fast state); w carries across trials.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax.numpy as jnp

from .config import ExperimentConfig


class CriticState(NamedTuple):
    w: jnp.ndarray
    phi: jnp.ndarray
    e: jnp.ndarray
    v: jnp.ndarray      # V after the last env step
    cnt: jnp.ndarray    # input spikes in the current env step


def n_inputs(cfg: ExperimentConfig) -> int:
    return cfg.n_obs * cfg.io.in_pop if cfg.neuromod.critic == "td" else 0


def init(cfg: ExperimentConfig) -> CriticState:
    z = jnp.zeros(n_inputs(cfg), jnp.float32)
    return CriticState(z, z, z, jnp.zeros((), jnp.float32), z)


def reset_trial(s: CriticState, start) -> CriticState:
    z = lambda x: jnp.where(start, 0.0, x)
    return s._replace(phi=z(s.phi), e=z(s.e), v=z(s.v))


def step(s: CriticState, reward, cfg: ExperimentConfig):
    nm, env_ms = cfg.neuromod, cfg.dt * cfg.task.substeps
    a, c = math.exp(-env_ms / nm.critic_v_ms), math.exp(-env_ms / nm.critic_tau_ms)
    g = nm.critic_x ** (env_ms / cfg.task.move_ms)
    phi = a * s.phi + (1.0 - a) * s.cnt / (cfg.io.r_max * env_ms * 1e-3)
    v = jnp.sum(s.w * phi) / cfg.io.in_pop
    m = reward + g * v - s.v
    w = jnp.maximum(s.w + nm.critic_mu * m * s.e, 0.0)
    e = c * g * s.e + (1.0 - c) * phi
    return CriticState(w, phi, e, jnp.sum(w * phi) / cfg.io.in_pop, jnp.zeros_like(s.cnt)), m

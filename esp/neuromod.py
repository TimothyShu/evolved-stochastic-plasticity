"""
neuromod.py — Produces the third factor (modulator).

    init(cfg) -> mod_state
    modulate(mod_state, reward, cfg) -> (mod_state, m)

kind "external" (Stages 1–2): m is the task reward, optionally baseline-
subtracted (δ = r − r̄, r̄ a running mean with time constant baseline_tau, in ms
of lifetime). The modulator is computed once per env step and held across that
step's neural substeps.

kind "dopamine" (Stage 3b): the network produces its own modulator. The last n_da hidden
slots are a dopamine pool; each env step

    f ← a·f + (1 − a)·rate        rate = pool spikes this env step, in Hz per neuron
    b ← c·b + (1 − c)·f           slow tonic baseline, bias-corrected by 1 − cⁿ
    m = (f − b̂) / da_ref_hz

a = exp(−env_dt/da_tau_ms), c = exp(−env_dt/da_tau_base_ms), n = env steps so far. m is
applied every env step (no event gating). Reward reaches the pool only via the grounding
channels, whose synapses plastic_mask freezes (genome.decode) — the firewall: the network
can learn what predicts reward but cannot rewrite the reward signal itself.
"""

from __future__ import annotations

import math

import jax.numpy as jnp

from .config import ExperimentConfig


def init(cfg: ExperimentConfig) -> jnp.ndarray:
    if cfg.neuromod.kind == "dopamine":
        n = 3 + {"tonic": 0, "phase": trial_steps(cfg), "external": 1}[cfg.neuromod.da_baseline]
        return jnp.zeros(n, jnp.float32)  # (filtered pool rate f, tonic baseline b, steps n[, per-phase means])
    return jnp.zeros((), jnp.float32)   # running reward baseline r̄


def trial_steps(cfg: ExperimentConfig) -> int:
    from .tasks import evidence   # local: tasks import config only
    return evidence.timing(cfg).trial


def da_slots(cfg: ExperimentConfig) -> jnp.ndarray:
    """[N] bool: the dopamine pool = the last n_da hidden slots."""
    H, n = cfg.genome.n_hidden_max, cfg.neuromod.n_da
    j = jnp.arange(cfg.n_neurons)
    return (j >= H - n) & (j < H)


def modulate_dopamine(state: jnp.ndarray, pool_spikes: jnp.ndarray, cfg: ExperimentConfig,
                      reward=0.0, event=False):
    """state (f, b, n[, …]); pool_spikes = total pool spikes in this env step. reward and event
    are used only by the da_baseline = external control."""
    nm = cfg.neuromod
    env_ms = cfg.dt * cfg.task.substeps
    rate = pool_spikes / (nm.n_da * env_ms * 1e-3)          # Hz per neuron
    a, c = math.exp(-env_ms / nm.da_tau_ms), math.exp(-env_ms / nm.da_tau_base_ms)
    f = a * state[0] + (1.0 - a) * rate
    b = c * state[1] + (1.0 - c) * f
    n = state[2] + 1.0
    b_hat = b / (1.0 - c ** n)
    if nm.da_baseline == "external":
        d, rb = math.exp(-1.0 / nm.baseline_trials), state[3]
        m = jnp.where(event, reward - rb, 0.0)
        return jnp.stack([f, b, n, jnp.where(event, d * rb + (1.0 - d) * reward, rb)]), m
    if nm.da_baseline == "phase":   # trials have a fixed length: phase = env step mod trial
        ph = jnp.mod(state[2], trial_steps(cfg)).astype(jnp.int32) + 3
        d = math.exp(-1.0 / nm.baseline_trials)
        m = (f - state[ph]) / nm.da_ref_hz
        new = state.at[ph].set(d * state[ph] + (1.0 - d) * f)
        return new.at[:3].set(jnp.stack([f, b, n])), m
    m = (f - b_hat) / nm.da_ref_hz
    return jnp.stack([f, b, n]), m


def modulate(state: jnp.ndarray, reward: jnp.ndarray, cfg: ExperimentConfig, event=None,
             decay=None):
    """event=None: per-env-step modulator (single-trial tasks; Stage 0 behaviour).
    event (bool): trial tasks — m = r − r̄ on events, 0 otherwise; r̄ updates on events.
    decay (traced scalar, trial tasks only): per-trial baseline EMA factor, overriding
    neuromod.baseline_trials — lets a meta-parameter search vmap over the baseline."""
    nm = cfg.neuromod
    if nm.kind != "external":
        raise ValueError(f"neuromod kind '{nm.kind}' not implemented before Stage 3")
    if event is not None:
        if nm.baseline_tau > 0:
            raise ValueError("trial tasks use neuromod.baseline_trials, not baseline_tau")
        if decay is not None or nm.baseline_trials > 0:
            d = decay if decay is not None else math.exp(-1.0 / nm.baseline_trials)
            m = jnp.where(event, reward - state, 0.0)
            state = jnp.where(event, d * state + (1.0 - d) * reward, state)
            return state, m
        return state, jnp.where(event, reward, 0.0)
    if decay is not None:
        raise ValueError("decay override is for trial tasks (event-gated baseline) only")
    if nm.baseline_tau > 0:
        env_dt = cfg.dt * cfg.task.substeps
        d = math.exp(-env_dt / nm.baseline_tau)
        m = reward - state
        state = d * state + (1.0 - d) * reward
        return state, m
    return state, reward

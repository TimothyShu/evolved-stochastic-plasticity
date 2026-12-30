"""
tasks/evidence.py — Evidence accumulation (Stage 1 bench; plan D3).

Bellec et al. 2020 (e-prop) structure. Each trial, in env steps of dt·substeps:

    cue period   n_cues × (cue_ms on + cue_gap_ms off); each cue's side (L/R) drawn
                 independently with p = 0.5 (so with 7 cues, 55% of trials are 4–3)
    delay        delay_ms (the Stage 1 sweep axis)
    GO           go_ms: GO population on; output spike counts summed over the window
    gap          iti_ms: reward/δ delivered at its start; next trial starts after it

Decision at the end of the GO window: output 0 = left, 1 = right; the side with
MORE output spikes over the window is the choice. Tie (incl. both silent) = wrong.
Reward 1 if the choice matches the majority side, else 0.

Observation channels (each rate-coded by io into in_pop Poisson inputs at r_max·x):
    [L cue, R cue, GO, background noise]; noise is on throughout at noise_level.

Trial interface (tasks/base.py): start of a trial at t_in_trial == 0 (the rollout
resets neuron state + traces there); end / reward event at the decision step.
Requires io.decoder = "counts" (the per-env-step action is the output spike-count
vector). n_cues must be odd so the majority is always defined; 1 cue is the
delayed-response diagnostic (curriculum 1 → 7, D3a).

Fixed-timing cue slots (task.cue_slots = S > 0): the cue period always has S slots and
only the LAST k are active (k = evidence_cues, or per trial from task.cue_schedule), so
the last-cue → GO interval is the same for every k and k is the only thing that varies.
The majority is over the active cues. cue_slots = 0 keeps the legacy timing (S = k)
bit-identically.

Delayed reward (task.reward_delay_ms = D > 0, Stage 3b): the outcome is fixed at the
decision step (that is what the trial records), but the reward — and the reward event that
an external δ fires on — arrives D later, inside the ITI. With eligibility time constants
capped well below D, a decision's trace has decayed before its reward arrives, so only a
mechanism that bridges the gap (e.g. a self-generated δ) can learn.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..config import ExperimentConfig
from .base import TrialEvents

OBS_DIM = 4   # L, R, GO, noise


class Timing(NamedTuple):
    cue: int         # env steps per cue (on)
    gap: int         # env steps between cues (off)
    cue_period: int
    delay: int
    go: int
    iti: int
    trial: int       # total env steps per trial
    go_start: int    # first GO step (index within the trial)
    go_end: int      # last GO step — the decision step


def _steps(ms: float, env_ms: float, name: str) -> int:
    n = ms / env_ms
    if abs(n - round(n)) > 1e-9:
        raise ValueError(f"task.{name} = {ms} ms is not a multiple of the env step ({env_ms} ms)")
    return int(round(n))


def n_slots(cfg: ExperimentConfig) -> int:
    return cfg.task.cue_slots or cfg.task.evidence_cues


def active_cues(trial_idx, cfg: ExperimentConfig):
    """Active cue count for a trial (traced trial index): cue_schedule's last entry with
    start ≤ trial_idx, else evidence_cues."""
    sch = cfg.task.cue_schedule
    if not sch:
        return jnp.asarray(cfg.task.evidence_cues, jnp.int32)
    k = jnp.asarray(sch[0][1], jnp.int32)
    for start, kk in sch[1:]:
        k = jnp.where(trial_idx >= start, jnp.int32(kk), k)
    return k


def reward_delay_steps(cfg: ExperimentConfig) -> int:
    d = cfg.task.reward_delay_ms
    return 0 if d <= 0 else _steps(d, cfg.dt * cfg.task.substeps, "reward_delay_ms")


def timing(cfg: ExperimentConfig) -> Timing:
    tc = cfg.task
    env_ms = cfg.dt * tc.substeps
    if tc.evidence_cues < 1 or tc.evidence_cues % 2 == 0:
        raise ValueError(f"task.evidence_cues = {tc.evidence_cues}: must be odd (majority defined)")
    cue, gap = _steps(tc.cue_ms, env_ms, "cue_ms"), _steps(tc.cue_gap_ms, env_ms, "cue_gap_ms")
    delay, go = _steps(tc.delay_ms, env_ms, "delay_ms"), _steps(tc.go_ms, env_ms, "go_ms")
    iti = _steps(tc.iti_ms, env_ms, "iti_ms")
    if cue < 1 or go < 1 or iti < 1:
        raise ValueError("cue_ms, go_ms and iti_ms must each be at least one env step")
    rd = reward_delay_steps(cfg)
    if rd and rd > iti - 2:
        raise ValueError(f"task.reward_delay_ms = {tc.reward_delay_ms}: must leave >= 2 ITI steps "
                         f"after delivery ({rd} steps vs iti {iti})")
    cue_period = n_slots(cfg) * (cue + gap)
    go_start = cue_period + delay
    return Timing(cue, gap, cue_period, delay, go, iti, go_start + go + iti, go_start, go_start + go - 1)


class EvidenceState(NamedTuple):
    t: jnp.ndarray            # env step within the trial
    sides: jnp.ndarray        # [n_cues] int32, 0 = L, 1 = R
    target: jnp.ndarray       # int32 majority side
    counts: jnp.ndarray       # [n_actions] pooled output spikes summed over the GO window so far
    last_end: jnp.ndarray     # bool: the step just taken was the decision
    last_correct: jnp.ndarray
    n_decisions: jnp.ndarray  # int32
    n_silent: jnp.ndarray     # int32: decisions with zero GO-window output spikes
    n_correct: jnp.ndarray    # int32
    go_spikes: jnp.ndarray    # float: output spikes summed over all GO windows
    key: jax.Array
    flip: jnp.ndarray         # int32 per-LIFETIME mapping: rewarded action = target XOR flip
    n_active: jnp.ndarray     # int32 active cues this trial (the last n_active of n_slots)
    pend: jnp.ndarray         # float: reward waiting to be delivered (reward_delay_ms > 0)
    pend_t: jnp.ndarray       # int32: env steps until delivery (0 = nothing pending)
    last_rev: jnp.ndarray     # bool: the step just taken delivered a reward event


def _new_trial(key, cfg, k_active):
    S = n_slots(cfg)
    k_sides, k_next = jax.random.split(key)
    sides = jax.random.bernoulli(k_sides, 0.5, (S,)).astype(jnp.int32)
    active = jnp.arange(S) >= S - k_active
    target = (2 * jnp.sum(jnp.where(active, sides, 0)) > k_active).astype(jnp.int32)
    return sides, target, k_next


def _obs(s: EvidenceState, tm: Timing, cfg: ExperimentConfig) -> jnp.ndarray:
    t = s.t
    in_cues = t < tm.cue_period
    S = n_slots(cfg)
    i = jnp.minimum(t // (tm.cue + tm.gap), S - 1)
    cue_on = in_cues & ((t % (tm.cue + tm.gap)) < tm.cue) & (i >= S - s.n_active)
    side = s.sides[i]
    go_on = (t >= tm.go_start) & (t <= tm.go_end)
    return jnp.stack([
        (cue_on & (side == 0)).astype(jnp.float32),
        (cue_on & (side == 1)).astype(jnp.float32),
        go_on.astype(jnp.float32),
        jnp.asarray(cfg.task.noise_level, jnp.float32),
    ])


def reset(key: jax.Array, cfg: ExperimentConfig):
    tm = timing(cfg)
    z = jnp.zeros((), jnp.int32)
    k0 = active_cues(z, cfg)
    sides, target, key = _new_trial(key, cfg, k0)
    # Validity control (Stage 2): with task.random_mapping the cue→action mapping is drawn
    # once per lifetime, so no inherited structure can beat chance — only within-lifetime
    # learning can. Drawn from a fold of the reset key: the trial stream is unchanged.
    flip = (jax.random.bernoulli(jax.random.fold_in(key, 0x4D4150), 0.5).astype(jnp.int32)
            if cfg.task.random_mapping else z)
    s = EvidenceState(z, sides, target, jnp.zeros(cfg.n_actions, jnp.float32),
                      jnp.zeros((), bool), jnp.zeros((), jnp.float32), z, z, z,
                      jnp.zeros((), jnp.float32), key, flip, k0,
                      jnp.zeros((), jnp.float32), z, jnp.zeros((), bool))
    return s, _obs(s, tm, cfg)


def step(s: EvidenceState, action: jnp.ndarray, cfg: ExperimentConfig):
    """action: [n_actions] pooled output spike counts this env step (io.decoder = "counts")."""
    tm = timing(cfg)
    in_go = (s.t >= tm.go_start) & (s.t <= tm.go_end)
    counts = jnp.where(in_go, s.counts + action, s.counts)
    decide = s.t == tm.go_end
    want = s.target ^ s.flip                                        # rewarded action this lifetime
    if cfg.task.reversal_every > 0:                                 # mapping inverts every N trials
        want = want ^ ((s.n_decisions // cfg.task.reversal_every) % 2)
    choice_ok = (counts[want] > counts[1 - want])                   # strict: ties are wrong
    correct = decide & choice_ok
    rd = reward_delay_steps(cfg)
    if rd:   # outcome now, reward rd steps later
        deliver = s.pend_t == 1
        reward = jnp.where(deliver, s.pend, 0.0)
        pend = jnp.where(decide, correct.astype(jnp.float32), s.pend)
        pend_t = jnp.where(decide, rd, jnp.maximum(s.pend_t - 1, 0))
        rev = deliver
    else:
        reward = correct.astype(jnp.float32)
        pend, pend_t, rev = s.pend, s.pend_t, decide
    silent = decide & (jnp.sum(counts) == 0)

    t = s.t + 1
    wrap = t >= tm.trial
    n_dec = s.n_decisions + decide.astype(jnp.int32)            # = index of the next trial at wrap
    k_n = active_cues(n_dec, cfg)
    sides_n, target_n, key_n = _new_trial(s.key, cfg, k_n)
    s2 = EvidenceState(
        t=jnp.where(wrap, 0, t),
        sides=jnp.where(wrap, sides_n, s.sides),
        target=jnp.where(wrap, target_n, s.target),
        counts=jnp.where(wrap, jnp.zeros_like(counts), counts),
        last_end=decide,
        last_correct=correct.astype(jnp.float32),
        n_decisions=n_dec,
        n_silent=s.n_silent + silent.astype(jnp.int32),
        n_correct=s.n_correct + correct.astype(jnp.int32),
        go_spikes=s.go_spikes + jnp.where(decide, jnp.sum(counts), 0.0),
        key=jnp.where(wrap, key_n, s.key),
        flip=s.flip,
        n_active=jnp.where(wrap, k_n, s.n_active),
        pend=pend, pend_t=pend_t, last_rev=rev,
    )
    return s2, _obs(s2, tm, cfg), reward, jnp.zeros((), bool)


# ── trial interface ──────────────────────────────────────────────────────────

def n_trials(cfg: ExperimentConfig) -> int:
    return cfg.task.n_trials


def horizon(cfg: ExperimentConfig) -> int:
    return cfg.task.n_trials * timing(cfg).trial


def events(s: EvidenceState, cfg: ExperimentConfig) -> TrialEvents:
    return TrialEvents(start=s.t == 0, end=s.last_end, correct=s.last_correct,
                       reward_event=s.last_rev)


def max_return(cfg: ExperimentConfig) -> float:
    return float(cfg.task.n_trials)


def obs_dim(cfg: ExperimentConfig) -> int:
    return OBS_DIM


def summary(s: EvidenceState, cfg: ExperimentConfig) -> dict:
    """Extra per-lifetime metrics merged into rollout metrics. Silent and tied decisions
    score as wrong, so chance accuracy = 0.5 × (responded fraction), not 0.5;
    acc_responded separates 'chose wrong' from 'did not respond'."""
    responded = s.n_decisions - s.n_silent
    return {"frac_silent_decisions": s.n_silent / jnp.maximum(s.n_decisions, 1),
            "acc_responded": s.n_correct / jnp.maximum(responded, 1),
            "go_spikes_per_trial": s.go_spikes / jnp.maximum(s.n_decisions, 1)}

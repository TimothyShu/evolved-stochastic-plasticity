"""
tasks/base.py — Optional trial interface for multi-trial lifetimes (Stage 1+).

A task module is a *trial task* if it defines all of:

    n_trials(cfg) -> int                 trials per lifetime (static)
    horizon(cfg)  -> int                 env steps per lifetime (static)
    events(env_state, cfg) -> TrialEvents

`events` is read twice per env step, so its fields refer to different steps:
  start         — read BEFORE the step's neural substeps: this step is the first of
                  a trial, so the rollout resets neuron state, readout and STDP /
                  eligibility traces first (D2). Weights, the reward baseline and the
                  perturbation noise trace carry over.
  end, correct  — read AFTER task.step: the step just taken ended a trial with this
                  outcome (correct ∈ {0, 1}); the rollout records it per trial.
  reward_event  — read AFTER task.step: the reward just returned is a reward event.
                  The third factor is nonzero only on events (δ = r − r̄ per event),
                  never on the silent steps in between.

Tasks without these functions (e.g. reflex) run as one long trial with a per-step
modulator — the Stage 0 behaviour, unchanged.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jnp


class TrialEvents(NamedTuple):
    start: jnp.ndarray          # bool
    end: jnp.ndarray            # bool
    correct: jnp.ndarray        # float32 0/1 (meaningful when end)
    reward_event: jnp.ndarray   # bool

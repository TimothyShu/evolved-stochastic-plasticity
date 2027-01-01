"""
tasks/corridor.py — Navigation with a distant reward (Stage 3b, step 2).

A corridor of L places. One place input is on at a time (population-coded, no other cue).
Each trial starts away from the goal; every move_ms the network's two output pools are
compared and it moves one place left or right (silence or a tie: it stays). Reaching the
goal within max_moves gives reward 1; the inputs then go blank until the next trial.

What is drawn once per LIFETIME, so that no route can be inherited:
  corridor_layout "goal"   the goal place (uniform over all L); button 0 = left, 1 = right.
                           Start: uniform over the non-goal places, each trial.
  corridor_layout "doors"  the goal is the far end and every trial starts at place 0, but at
                           each place it is random WHICH button leads forward. No single
                           habit solves it and nothing learned at one place helps at another:
                           credit has to reach every place separately.

Trials have a fixed length (max_moves moves + iti) and are blank once the goal is reached.
"""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp

from ..config import ExperimentConfig
from .base import TrialEvents


class CorridorState(NamedTuple):
    t: jnp.ndarray            # env step within the trial
    pos: jnp.ndarray          # int32 place
    goal: jnp.ndarray         # int32 per-lifetime goal place
    swap: jnp.ndarray         # [L] int32 per-lifetime: 1 = button 0 leads right at this place
    counts: jnp.ndarray       # [2] pooled output spikes in the current move window
    move: jnp.ndarray         # int32 moves made this trial
    done: jnp.ndarray         # bool: trial over (blank until the next one)
    trial: jnp.ndarray        # int32 trial index
    last_end: jnp.ndarray     # bool: the step just taken ended the trial (goal or out of moves)
    last_ok: jnp.ndarray      # float: ... with the goal reached
    last_move: jnp.ndarray    # bool: the step just taken was a decision
    last_progress: jnp.ndarray  # float: that decision went closer (+1), further (−1), nowhere (0)
    n_right: jnp.ndarray      # [2, L] correct decisions, (first | last quarter of the lifetime) × distance
    n_all: jnp.ndarray        # [2, L] decisions, same axes
    n_press: jnp.ndarray      # [L, 2] presses of each button at each place, last quarter
    n_moves_ok: jnp.ndarray   # float: moves summed over successful trials
    key: jax.Array


def _steps(ms, cfg, name):
    n = ms / (cfg.dt * cfg.task.substeps)
    if abs(n - round(n)) > 1e-9 or round(n) < 1:
        raise ValueError(f"task.{name} = {ms} ms must be a positive multiple of the env step")
    return int(round(n))


def trial_len(cfg: ExperimentConfig) -> int:
    tc = cfg.task
    return tc.corridor_max_moves * _steps(tc.move_ms, cfg, "move_ms") + _steps(tc.iti_ms, cfg, "iti_ms")


def _start(key, goal, cfg):
    if cfg.task.corridor_layout == "doors":
        return jnp.zeros((), jnp.int32)
    j = jax.random.randint(key, (), 0, cfg.task.corridor_len - 1)
    return (j + (j >= goal)).astype(jnp.int32)          # uniform over the non-goal places


def _obs(s: CorridorState, cfg):
    return jnp.where(s.done, 0.0, jax.nn.one_hot(s.pos, cfg.task.corridor_len, dtype=jnp.float32))


def reset(key: jax.Array, cfg: ExperimentConfig):
    L = cfg.task.corridor_len
    k_goal, k_swap, k_start, key = jax.random.split(key, 4)
    if cfg.task.corridor_layout == "doors":
        goal = jnp.asarray(L - 1, jnp.int32)
        swap = jax.random.bernoulli(k_swap, 0.5, (L,)).astype(jnp.int32)
    else:
        goal = jax.random.randint(k_goal, (), 0, L).astype(jnp.int32)
        swap = jnp.zeros(L, jnp.int32)
    z, f, b = jnp.zeros((), jnp.int32), jnp.zeros((), jnp.float32), jnp.zeros((), bool)
    s = CorridorState(z, _start(k_start, goal, cfg), goal, swap, jnp.zeros(2, jnp.float32), z, b, z,
                      b, f, b, f, jnp.zeros((2, L), jnp.float32), jnp.zeros((2, L), jnp.float32),
                      jnp.zeros((L, 2), jnp.float32), f, key)
    return s, _obs(s, cfg)


def step(s: CorridorState, action: jnp.ndarray, cfg: ExperimentConfig):
    """action: [2] pooled output spike counts this env step (io.decoder = "counts")."""
    tc = cfg.task
    L, mv = tc.corridor_len, _steps(tc.move_ms, cfg, "move_ms")
    live = ~s.done
    counts = jnp.where(live, s.counts + action, 0.0)
    decide = live & ((s.t + 1) % mv == 0)
    side = jnp.sign(counts[1] - counts[0]).astype(jnp.int32)       # −1 button 0, +1 button 1, 0 none
    direction = jnp.where(s.swap[s.pos] == 1, -side, side)
    pos = jnp.where(decide, jnp.clip(s.pos + direction, 0, L - 1), s.pos)
    d0, d1 = jnp.abs(s.pos - s.goal), jnp.abs(pos - s.goal)
    at_goal = decide & (pos == s.goal)
    move = s.move + decide.astype(jnp.int32)
    end = at_goal | (decide & (move >= tc.corridor_max_moves))
    reward = at_goal.astype(jnp.float32)

    q = max(1, tc.n_trials // 4)
    phase = jnp.stack([s.trial < q, s.trial >= tc.n_trials - q]).astype(jnp.float32)
    hit = phase[:, None] * jax.nn.one_hot(d0, L) * decide

    t = s.t + 1
    wrap = t >= trial_len(cfg)
    k_start, k_next = jax.random.split(s.key)
    s2 = CorridorState(
        t=jnp.where(wrap, 0, t),
        pos=jnp.where(wrap, _start(k_start, s.goal, cfg), pos),
        goal=s.goal, swap=s.swap,
        counts=jnp.where(decide, 0.0, counts),
        move=jnp.where(wrap, 0, move),
        done=jnp.where(wrap, False, s.done | end),
        trial=s.trial + wrap.astype(jnp.int32),
        last_end=end, last_ok=reward, last_move=decide,
        last_progress=jnp.where(decide, (d0 - d1).astype(jnp.float32), 0.0),
        n_right=s.n_right + hit * (d1 < d0), n_all=s.n_all + hit,
        n_press=s.n_press.at[s.pos].add(phase[1] * decide * jnp.stack([side < 0, side > 0])),
        n_moves_ok=s.n_moves_ok + reward * move,
        key=jnp.where(wrap, k_next, s.key),
    )
    return s2, _obs(s2, cfg), reward, jnp.zeros((), bool)


# ── trial interface ──────────────────────────────────────────────────────────

def n_trials(cfg: ExperimentConfig) -> int:
    return cfg.task.n_trials


def horizon(cfg: ExperimentConfig) -> int:
    return cfg.task.n_trials * trial_len(cfg)


def events(s: CorridorState, cfg: ExperimentConfig) -> TrialEvents:
    return TrialEvents(start=s.t == 0, end=s.last_end, correct=s.last_ok, reward_event=s.last_end)


def max_return(cfg: ExperimentConfig) -> float:
    return float(cfg.task.n_trials)


def obs_dim(cfg: ExperimentConfig) -> int:
    return cfg.task.corridor_len


def summary(s: CorridorState, cfg: ExperimentConfig) -> dict:
    """right_early / right_late: share of decisions that went closer to the goal in the first /
    last quarter of the lifetime (staying put counts as wrong, so chance is <= 0.5).
    right_n, all_n: the same as raw counts [2, L] by distance to the goal.
    no_press: share of decisions with silence or a tie; one_button: share of presses at a place
    that are its favourite button (0.5 = explores freely, 1 = always the same), both late."""
    r = jnp.sum(s.n_right, 1) / jnp.maximum(jnp.sum(s.n_all, 1), 1)
    pr = jnp.sum(s.n_press)
    extra = {"no_press": 1.0 - pr / jnp.maximum(jnp.sum(s.n_all[1]), 1),
             "one_button": jnp.sum(jnp.max(s.n_press, 1)) / jnp.maximum(pr, 1)}
    return {**extra, "right_early": r[0], "right_late": r[1], "right_n": s.n_right, "all_n": s.n_all}

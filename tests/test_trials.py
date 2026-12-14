"""Multi-trial lifetimes (W2): resets, event-gated modulator, per-trial outcomes, criterion."""
import sys
import types
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from esp import metrics, tasks
from esp.config import ExperimentConfig, replace
from esp.genome import random_genome
from esp.rollout import lifetime, make_population_eval
from esp.tasks import TrialEvents

# ── toy trial task: 4 env steps per trial = cue, cue, GO (decide), gap ──────
L = 4


class ToyState(NamedTuple):
    t: jnp.ndarray
    last_end: jnp.ndarray
    last_correct: jnp.ndarray


def _obs(t):
    phase = t % L
    return jnp.where(phase < 2, jnp.array([1.0, 0.0]), jnp.where(phase == 2, jnp.array([0.0, 1.0]),
                                                                  jnp.zeros(2)))


def _reset(key, cfg):
    s = ToyState(jnp.zeros((), jnp.int32), jnp.zeros((), bool), jnp.zeros((), jnp.float32))
    return s, _obs(s.t)


def _step(s, action, cfg):
    decide = (s.t % L) == 2
    correct = decide & (action == 0)
    t = s.t + 1
    return ToyState(t, decide, correct.astype(jnp.float32)), _obs(t), correct.astype(jnp.float32), \
        jnp.zeros((), bool)


toy = types.ModuleType("toy_trials")
toy.reset, toy.step = _reset, _step
toy.max_return = lambda cfg: float(cfg.task.n_trials)
toy.n_trials = lambda cfg: cfg.task.n_trials
toy.horizon = lambda cfg: L * cfg.task.n_trials
toy.events = lambda s, cfg: TrialEvents(start=(s.t % L) == 0, end=s.last_end,
                                        correct=s.last_correct, reward_event=s.last_end)
tasks.register("toy_trials", toy)


@pytest.fixture
def tcfg():
    return replace(ExperimentConfig(), **{
        "task.name": "toy_trials", "task.n_trials": 60, "task.substeps": 5,
        "genome.n_hidden_max": 16, "genome.init_hidden_active": 12, "genome.init_edge_density": 0.5,
        "io.r_max": 150.0, "evo.population_size": 4, "evo.n_evals": 2})


def _run(cfg, rule="identity", seed=0, **kw):
    cfg = replace(cfg, **{"plasticity.rule": rule, **kw})
    g = random_genome(jax.random.PRNGKey(seed), cfg)
    return lifetime(g, jax.random.PRNGKey(seed + 1), cfg, record=True)


# ── metrics ──────────────────────────────────────────────────────────────────

def test_criterion_on_constructed_sequences():
    n = 200
    assert int(metrics.criterion_trial(jnp.ones(n))) == 0
    assert int(metrics.criterion_trial(jnp.zeros(n))) == n
    x = jnp.zeros(n).at[30:].set(1.0)                          # perfect from trial 30
    # = start of the first passing pair: [26, 46) already holds 16/20 correct
    assert int(metrics.criterion_trial(x)) == 26
    # 16/20 then 15/20: one window passes, the next doesn't -> not reached
    y = jnp.zeros(n).at[100:116].set(1.0).at[120:135].set(1.0)
    assert int(metrics.criterion_trial(y)) == n
    # 16 + 16 correct in [100,116) and [120,136): earliest passing pair starts at 96
    # ([96,116) = 16/20, [116,136) = 16/20); 95 fails ([95,115) = 15/20)
    z = jnp.zeros(n).at[100:116].set(1.0).at[120:136].set(1.0)
    assert int(metrics.criterion_trial(z)) == 96
    assert float(metrics.final_accuracy(x, 50)) == 1.0


def test_criterion_chance_false_pass_rate():
    """Simulated chance lifetimes: ~0.19% reach criterion (vs 23% for one scanned window)."""
    x = jax.random.bernoulli(jax.random.PRNGKey(0), 0.5, (100_000, 200)).astype(jnp.float32)
    rate = float(jnp.mean(jax.vmap(metrics.criterion_trial)(x) < 200))
    assert 0.0010 < rate < 0.0030


# ── rollout with trials ──────────────────────────────────────────────────────

def test_outcomes_recorded_per_trial(tcfg):
    f, m, (ph, c), ys = _run(tcfg)
    n = tcfg.task.n_trials
    assert m["outcomes"].shape == (n,) and int(m["trials_completed"]) == n
    assert set(np.unique(np.asarray(m["outcomes"])).tolist()) <= {0.0, 1.0}
    assert np.isclose(float(m["accuracy"]), float(c.ret) / n)
    assert np.isclose(float(f), float(m["accuracy"]))
    assert ys["start"].shape == (L * n,) and int(ys["start"].sum()) == n


def test_neuron_state_reset_at_trial_start(tcfg):
    _, _, _, ys = _run(tcfg)
    start, a = np.asarray(ys["start"]), np.asarray(ys["a_after_reset"])
    assert np.all(a[start] == 0.0)
    assert np.any(a[~start] > 0.0)                 # adaptation did build up within trials


def test_modulator_nonzero_only_on_reward_events(tcfg):
    _, _, _, ys = _run(tcfg, "three_factor", **{"neuromod.baseline_trials": 5.0})
    m = np.asarray(ys["m"])
    decide = (np.arange(m.size) % L) == 2          # m is set at the end of the decision step
    assert np.all(m[~decide] == 0.0)
    assert np.any(m[decide] != 0.0)


def test_baseline_subtraction_per_event():
    """δ = r − r̄ on events only; r̄ is an EMA over events (τ in trials); silent steps leave it."""
    import math
    from esp import neuromod
    cfg = replace(ExperimentConfig(), **{"neuromod.baseline_trials": 4.0})
    d = math.exp(-1.0 / 4.0)
    rewards = [1.0, 0.0, 1.0, 1.0, 0.0]
    events = [True, False, True, True, True]
    state, rbar = neuromod.init(cfg), 0.0
    for r, e in zip(rewards, events):
        state, m = neuromod.modulate(state, jnp.asarray(r), cfg, jnp.asarray(e))
        if e:
            assert math.isclose(float(m), r - rbar, abs_tol=1e-6)
            rbar = d * rbar + (1 - d) * r
        else:
            assert float(m) == 0.0
        assert math.isclose(float(state), rbar, abs_tol=1e-6)
    assert float(m) < 0.0                               # a miss after successes: negative δ


def test_eligibility_reset_but_noise_trace_carried(tcfg):
    _, _, _, ys = _run(tcfg, "three_factor")
    start, tn = np.asarray(ys["start"]), np.asarray(ys["trace_norm"])
    assert np.all(tn[start] == 0.0) and np.any(tn[~start] > 0.0)

    _, _, _, yp = _run(tcfg, "perturbation", **{"plasticity.forgetting": True,
                                                "plasticity.noise_mode": "matched",
                                                "neuromod.baseline_trials": 5.0})
    sp, tp = np.asarray(yp["start"]), np.asarray(yp["trace_norm"])
    assert np.all(tp[sp][1:] > 0.0)                # noise trace survives every reset


def test_trial_task_rejects_per_step_baseline(tcfg):
    with pytest.raises(ValueError):
        _run(tcfg, "three_factor", **{"neuromod.baseline_tau": 200.0})


def test_population_eval_with_trial_task(tcfg):
    from esp.evo import init_population
    pop = init_population(jax.random.PRNGKey(0), tcfg)
    f, m = make_population_eval(tcfg)(pop, jax.random.PRNGKey(1))
    P = tcfg.evo.population_size
    assert f.shape == (P,) and m["trials_to_criterion"].shape == (P,)
    assert bool(jnp.all((m["reached"] >= 0) & (m["reached"] <= 1)))


def test_lifetime_steps_uses_task_horizon(tcfg):
    assert tcfg.lifetime_steps == L * tcfg.task.n_trials * tcfg.task.substeps

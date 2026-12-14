import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from esp.config import ALIFConfig, ExperimentConfig, adaptation_jump, replace
from esp.substrate import alif

CFG = ALIFConfig()
DT = 1.0


def run(drive, n_steps, dtheta=0.2, cfg=CFG, n=1):
    """Constant presynaptic drive via a single always-on input of weight `drive`."""
    s = alif.init_state(n)
    pre, w = jnp.ones(1), jnp.full((1, n), drive)
    dth, act = jnp.full(n, dtheta), jnp.ones(n, bool)

    def body(s, _):
        s, z = alif.step(s, pre, w, act, dth, cfg, DT)
        return s, (z[0], s.a[0])

    s, (zs, a) = jax.lax.scan(body, s, None, length=n_steps)
    return np.asarray(zs), np.asarray(a)


def test_silent_without_input():
    zs, _ = run(0.0, 100)
    assert zs.sum() == 0


def test_strong_input_spikes():
    zs, _ = run(5.0, 50)
    assert zs.sum() > 0


def test_refractory_enforced():
    zs, _ = run(100.0, 200, dtheta=0.0)             # saturating drive, no adaptation
    idx = np.flatnonzero(zs)
    assert np.diff(idx).min() == alif.n_ref_steps(CFG, DT) + 1


def test_one_spike_raises_threshold_by_delta_theta_then_decays_with_tau_a():
    """Kick the neuron once, then let a decay: a = Δθ·ρ^k after k silent steps."""
    s = alif.init_state(1)
    dth = jnp.array([0.2])
    s, z = alif.step(s, jnp.ones(1), jnp.full((1, 1), 5.0), jnp.ones(1, bool), dth, CFG, DT)
    assert float(z[0]) == 1.0 and math.isclose(float(s.a[0]), 0.2, rel_tol=1e-6)
    s = s._replace(v=jnp.zeros(1))          # soft reset leaves v = 5 − 1; clear it so only decay acts
    for _ in range(700):
        s, _ = alif.step(s, jnp.zeros(1), jnp.zeros((1, 1)), jnp.ones(1, bool), dth, CFG, DT)
    assert math.isclose(float(s.a[0]), 0.2 * math.exp(-700 / CFG.tau_a), rel_tol=1e-4)


def test_delta_theta_zero_is_lif():
    zs, a = run(0.1, 3000, dtheta=0.0)
    assert a.max() == 0.0 and zs.sum() > 0


def test_adaptation_slows_steady_state_rate():
    zs, a = run(0.1, 3000, dtheta=0.2)
    zl, _ = run(0.1, 3000, dtheta=0.0)
    assert a[-1] > 0
    assert zs[-1000:].sum() < 0.5 * zl[-1000:].sum()


def test_steady_state_adaptation_matches_rate_times_tau():
    """a_ss ≈ Δθ·r·τ_a (r in spikes/ms) once the threshold has equilibrated."""
    zs, a = run(0.3, 6000, dtheta=0.05)
    r = zs[-2000:].mean()                                   # spikes per ms
    a_ss = 0.05 * r / (1 - math.exp(-DT / CFG.tau_a))
    assert abs(a[-2000:].mean() - a_ss) / a_ss < 0.05


def test_per_neuron_delta_theta():
    s = alif.init_state(2)
    dth = jnp.array([0.0, 0.3])
    s, z = alif.step(s, jnp.ones(1), jnp.full((1, 2), 5.0), jnp.ones(2, bool), dth, CFG, DT)
    assert z.tolist() == [1.0, 1.0]
    assert np.allclose(np.asarray(s.a), [0.0, 0.3])


def test_legacy_beta_reproduces_lsnn_dynamics():
    """New form with Δθ = β(1−ρ) vs the old LSNN update, same drive: same spike train."""
    beta, tau_a = 1.8, 700.0
    cfg = ALIFConfig(beta=beta, tau_a=tau_a)
    dth = adaptation_jump(cfg, DT)
    assert math.isclose(dth, beta * (1 - math.exp(-DT / tau_a)))
    zs, _ = run(0.1, 3000, dtheta=dth, cfg=cfg)

    alpha, rho = math.exp(-DT / cfg.tau_m), math.exp(-DT / tau_a)   # old code, inline
    v = a = 0.0
    ref, old = 0, []
    for _ in range(3000):
        v = alpha * v + 0.1
        thr = cfg.v_th + beta * a
        z = 1.0 if (v >= thr and ref == 0) else 0.0
        v -= z * thr
        a = rho * a + (1 - rho) * z
        ref = alif.n_ref_steps(cfg, DT) if z else max(ref - 1, 0)
        old.append(z)
    assert np.array_equal(zs, np.array(old, dtype=np.float32))


def test_inactive_never_spikes():
    s = alif.init_state(2)
    s, z = alif.step(s, jnp.ones(1), jnp.full((1, 2), 100.0), jnp.array([True, False]),
                     jnp.zeros(2), CFG, DT)
    assert z.tolist() == [1.0, 0.0]


def test_membrane_decay_is_exact_exponential():
    s = alif.init_state(1)._replace(v=jnp.array([0.5]))
    s, _ = alif.step(s, jnp.zeros(1), jnp.zeros((1, 1)), jnp.ones(1, bool), jnp.zeros(1), CFG, DT)
    assert math.isclose(float(s.v[0]), 0.5 * math.exp(-DT / CFG.tau_m), rel_tol=1e-6)


def test_config_resolution():
    assert adaptation_jump(ALIFConfig(), DT) == 0.2                      # D1 default
    assert adaptation_jump(ALIFConfig(delta_theta=0.05), DT) == 0.05
    with pytest.raises(ValueError):
        replace(ExperimentConfig(), **{"alif.beta": 1.8, "alif.delta_theta": 0.2})

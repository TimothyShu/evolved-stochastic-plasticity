"""plasticity.bounds: soft bounds remove the hard-floor ratchet (17 Dec diagnosis)."""
import math

import jax
import jax.numpy as jnp
import numpy as np

from esp import plasticity
from esp.config import load_config, replace
from esp.genome import designed as dsg
from esp.rollout import lifetime

HARD = load_config("configs/stage1_evidence.yaml", {"plasticity.rule": "three_factor"})
SOFT = replace(HARD, **{"plasticity.bounds": "soft"})


def _walk(cfg, w0, B, n=4000, step=0.01, seed=0):
    """Zero-mean ±step updates applied n times to 2000 synapses."""
    w = jnp.full((2000,), w0, jnp.float32)
    mask = jnp.ones_like(w, bool)
    keys = jax.random.split(jax.random.PRNGKey(seed), n)

    def body(w, k):
        dw = step * (2.0 * jax.random.bernoulli(k, 0.5, w.shape) - 1.0)
        return plasticity.apply(w, dw, mask, cfg, B), None
    w, _ = jax.lax.scan(body, w, keys)
    return np.asarray(w)


def test_hard_floor_ratchets_up():
    w = _walk(HARD, 0.005, None)
    # reflected-walk mean ≈ step·√(2n/π) ≈ 0.5 ≫ 0.005
    assert w.mean() > 0.2


def test_soft_reverts_to_half_B_from_either_side():
    B = jnp.float32(0.0096)
    for w0 in (0.0, 0.0096, 0.002):
        w = _walk(SOFT, w0, B, step=0.001)
        assert abs(w.mean() - 0.0048) < 0.0008, (w0, w.mean())
        assert w.min() >= 0.0 and w.max() <= 0.0096 + 1e-7


def test_soft_never_truncates_depression():
    B = jnp.float32(0.01)
    w = jnp.array([0.001, 0.005, 0.009])
    out = plasticity.apply(w, jnp.full(3, -0.009), jnp.ones(3, bool), SOFT, B)
    np.testing.assert_allclose(np.asarray(out), np.asarray(w) * (1 - 0.9), rtol=1e-6)


def test_above_B_only_depresses():
    B = jnp.float32(0.01)
    w = jnp.array([0.02, 0.02])
    out = np.asarray(plasticity.apply(w, jnp.array([0.005, -0.005]), jnp.ones(2, bool), SOFT, B))
    assert out[0] == 0.02 and out[1] < 0.02


def test_soft_bound_is_twice_birth_mean():
    w_std = jnp.array([0.3, 0.006, 5.0])
    B = np.asarray(plasticity.soft_bound(w_std, SOFT))
    np.testing.assert_allclose(B[:2], 2 * math.sqrt(2 / math.pi) * np.array([0.3, 0.006]), rtol=1e-6)
    assert B[2] == SOFT.plasticity.w_max


def test_firewall_still_holds():
    B = jnp.float32(0.01)
    w = jnp.array([0.004, 0.004])
    out = np.asarray(plasticity.apply(w, jnp.array([0.003, 0.003]), jnp.array([True, False]), SOFT, B))
    assert out[1] == 0.004 and out[0] > 0.004


def test_lifetime_soft_finite_and_bounded():
    cfg = replace(SOFT, **{"task.n_trials": 3, "task.delay_ms": 250, "task.criterion_window": 1,
                           "task.final_window": 1, "genome.decoder": "designed"})
    g = dsg.build_genome(jax.random.PRNGKey(0), cfg, rule=jnp.full(6, 0.9))  # large η
    _, m, (ph, c) = lifetime(g, jax.random.PRNGKey(1), cfg)
    w = np.asarray(c.w)
    assert np.all(np.isfinite(w)) and w.min() >= 0 and w.max() <= cfg.plasticity.w_max
    B = np.asarray(plasticity.soft_bound(ph.w_std, cfg))
    moved = np.asarray(ph.plastic_mask) & (np.asarray(ph.w0) <= B)
    assert np.all(w[moved] <= B[moved] + 1e-6)


def test_lifetime_soft_every_rule():
    """Every write path (incl. the perturbation credit step) must get B — regression
    for the 18 Dec forge failure (credit_noise called apply without B)."""
    for rule, extra in [("three_factor", {}), ("stdp", {}),
                        ("perturbation", {"plasticity.forgetting": True, "plasticity.noise_mode": "matched"})]:
        cfg = replace(SOFT, **{"plasticity.rule": rule, "task.n_trials": 2, "task.delay_ms": 250,
                               "task.criterion_window": 1, "task.final_window": 1,
                               "genome.decoder": "designed", **extra})
        g = dsg.build_genome(jax.random.PRNGKey(0), cfg, rule=jnp.full(6, 0.9))
        _, m, (ph, c) = lifetime(g, jax.random.PRNGKey(1), cfg)
        assert np.all(np.isfinite(np.asarray(c.w))), rule

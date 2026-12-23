"""node_perturbation rule (neuron-noise credit) and the alif i_ext input."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from esp import plasticity
from esp.config import load_config
from esp.genome.direct import random_genome
from esp.plasticity import RuleParams
from esp.rollout import lifetime
from esp.substrate import alif

CFG = "configs/stage2_test.yaml"


def rp(**kw):
    f = lambda x: jnp.asarray(x, jnp.float32)
    base = dict(tau_pre=20.0, tau_post=200.0, tau_elig=1000.0, eta=1e-3, a_minus=1.0, tau_prior=1e5)
    base.update(kw)
    return RuleParams(**{k: f(v) for k, v in base.items()})


def test_alif_i_ext_default_identical():
    cfg = load_config(CFG)
    st = alif.init_state(5)._replace(v=jnp.linspace(0, 0.9, 5))
    pre, w = jnp.ones(3), jnp.full((3, 5), 0.01)
    args = (st, pre, w, jnp.ones(5, bool), jnp.zeros(5), cfg.alif, 1.0)
    a, _ = alif.step(*args)
    b, _ = alif.step(*args, None)
    c, _ = alif.step(*args, jnp.full(5, 0.05))
    np.testing.assert_array_equal(a.v, b.v)
    np.testing.assert_allclose(c.v, a.v + 0.05, rtol=1e-6)


def test_eligibility_noise_signal():
    cfg = load_config(CFG, {"plasticity.rule": "node_perturbation", "plasticity.np_sigma": 0.1})
    tr = plasticity.init_traces(cfg)
    pre = jnp.zeros(cfg.n_pre).at[0].set(1.0)
    xi = jnp.zeros(cfg.n_neurons).at[3].set(2.0).at[4].set(-1.0)
    tr, dw = plasticity.update(tr, pre, jnp.zeros(cfg.n_neurons), jnp.float32(0.5), jnp.zeros((cfg.n_pre, cfg.n_neurons)),
                               None, rp(eta=0.1), cfg, xi)
    # e = x_pre ⊗ ξ with x_pre = pre (first step); dw = η·m·e
    assert float(tr.elig[0, 3]) == pytest.approx(2.0) and float(tr.elig[0, 4]) == pytest.approx(-1.0)
    assert float(jnp.abs(tr.elig[1:]).sum()) == 0.0
    assert float(dw[0, 3]) == pytest.approx(0.1 * 0.5 * 2.0)


def test_eligibility_deviation_signal():
    cfg = load_config(CFG, {"plasticity.rule": "node_perturbation", "plasticity.np_signal": "deviation"})
    tr = plasticity.init_traces(cfg)
    pre = jnp.zeros(cfg.n_pre).at[0].set(1.0)
    post = jnp.zeros(cfg.n_neurons).at[2].set(1.0)
    tr, _ = plasticity.update(tr, pre, post, jnp.float32(0.0), jnp.zeros((cfg.n_pre, cfg.n_neurons)),
                              None, rp(), cfg, None)
    d = 1.0 - float(jnp.exp(-1.0 / 200.0))
    assert float(tr.x_post[2]) == pytest.approx(d, rel=1e-5)          # ⟨z⟩ moved toward the spike
    assert float(tr.elig[0, 2]) == pytest.approx(1.0 - d, rel=1e-5)   # deviation z − ⟨z⟩
    assert float(tr.elig[0, 0]) == pytest.approx(0.0)


def test_validation():
    with pytest.raises(ValueError, match="np_sigma > 0"):
        load_config(CFG, {"plasticity.rule": "node_perturbation"})
    with pytest.raises(ValueError, match="only applies"):
        load_config(CFG, {"plasticity.rule": "three_factor", "plasticity.np_sigma": 0.1})
    load_config(CFG, {"plasticity.rule": "node_perturbation", "plasticity.np_signal": "deviation"})


def test_lifetime_runs_and_learns_weights():
    cfg = load_config(CFG, {"plasticity.rule": "node_perturbation", "plasticity.np_sigma": 0.1,
                            "task.n_trials": 4})
    g = random_genome(jax.random.PRNGKey(0), cfg)
    f, m, (ph, c) = jax.jit(lambda k: lifetime(g, k, cfg, rp=rp(eta=1e-2)))(jax.random.PRNGKey(1))
    assert np.isfinite(float(f)) and float(m["net_abs_dw"]) > 0
    # η = 0: noise still injected, weights never move
    _, m0, _ = jax.jit(lambda k: lifetime(g, k, cfg, rp=rp(eta=0.0)))(jax.random.PRNGKey(1))
    assert float(m0["net_abs_dw"]) == 0.0


def test_noise_changes_spiking_but_not_other_rules():
    base = {"task.n_trials": 3}
    c3 = load_config(CFG, {**base, "plasticity.rule": "three_factor"})
    g = random_genome(jax.random.PRNGKey(0), c3)
    f1, m1, _ = lifetime(g, jax.random.PRNGKey(2), c3)
    f2, m2, _ = lifetime(g, jax.random.PRNGKey(2), c3)
    assert float(m1["rate_hz"]) == float(m2["rate_hz"])
    cn = load_config(CFG, {**base, "plasticity.rule": "node_perturbation", "plasticity.np_sigma": 0.3})
    _, mn, _ = lifetime(g, jax.random.PRNGKey(2), cn, rp=rp(eta=0.0))
    ci = load_config(CFG, {**base, "plasticity.rule": "node_perturbation", "plasticity.np_sigma": 1e-9})
    _, mi, _ = lifetime(g, jax.random.PRNGKey(2), ci, rp=rp(eta=0.0))
    assert float(mn["rate_hz"]) != float(mi["rate_hz"])

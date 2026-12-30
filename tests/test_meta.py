"""Per-neuron metaplasticity (esp/meta.py) and the four metaplasticity rule genes."""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from esp import meta
from esp.config import load_config
from esp.evo.mutation import perturb_rule
from esp.genome.direct import N_PRE_META, N_RULE_PARAMS, decode_rule, random_genome
from esp.infra.logger import load_genome, save_genome
from esp.plasticity import RuleParams
from esp.rollout import lifetime

CFG = "configs/stage2_test.yaml"
BASE = {"plasticity.rule": "node_perturbation", "plasticity.np_signal": "deviation", "task.n_trials": 6}


def rp(**kw):
    f = lambda x: jnp.asarray(x, jnp.float32)
    base = dict(tau_pre=20.0, tau_post=200.0, tau_elig=1000.0, eta=3e-3, a_minus=1.0, tau_prior=1e5,
                k_r=0.0, k_s=0.0, tau_r=10.0, tau_s=10.0)
    base.update(kw)
    return RuleParams(**{k: f(v) for k, v in base.items()})


def test_on_event_by_hand():
    ms = meta.init(3)._replace(cnt=jnp.array([0.0, 2.0, 4.0]))
    p = rp(k_r=2.0, k_s=1.0, tau_r=4.0, tau_s=2.0)
    out = meta.on_event(ms, jnp.array(True), jnp.float32(1.0), jnp.float32(0.6), p, 4.0)
    # gain from the PRE-event state: r̄ = ½ everywhere, S = 0 → gain 1
    np.testing.assert_allclose(out.gain, 1.0)
    lr, ls = math.exp(-1 / 4), math.exp(-1 / 2)
    np.testing.assert_allclose(out.R, (1 - lr) * np.array([0, 2, 4]), rtol=1e-6)
    np.testing.assert_allclose(out.Q, (1 - lr) * np.array([0, 2, 4]), rtol=1e-6)
    assert float(out.S) == pytest.approx((1 - ls) * 0.6, rel=1e-6)
    # next event: r̄_j rises with j's rewarded activity → k_r > 0 shrinks its step
    rb = np.asarray(meta.r_bar(out))
    assert rb[0] == pytest.approx(0.5) and rb[2] > rb[1] > 0.5
    g = np.asarray(meta.gain(out, p, 4.0))
    np.testing.assert_allclose(g, np.exp(1.0 * float(out.S) - 2.0 * (rb - 0.5)), rtol=1e-5)
    assert g[2] < g[1] < g[0]


def test_no_event_no_change_and_clip():
    ms = meta.init(2)._replace(cnt=jnp.array([3.0, 1.0]))
    same = meta.on_event(ms, jnp.array(False), jnp.float32(1.0), jnp.float32(0.5), rp(), 4.0)
    for a, b in zip(same, ms):
        np.testing.assert_array_equal(a, b)
    big = ms._replace(S=jnp.float32(1.0))
    assert float(meta.gain(big, rp(k_s=4.0), 1.5).max()) == pytest.approx(math.exp(1.5), rel=1e-6)


def test_neutral_meta_is_bit_identical():
    g = random_genome(jax.random.PRNGKey(0), load_config(CFG, BASE))
    off = load_config(CFG, BASE)
    on = load_config(CFG, {**BASE, "plasticity.meta": True})
    k = jax.random.PRNGKey(3)
    _, m0, (_, c0) = lifetime(g, k, off, rp=rp())
    _, m1, (_, c1) = lifetime(g, k, on, rp=rp())          # k_r = k_s = 0 → gain ≡ 1
    np.testing.assert_array_equal(c0.w, c1.w)
    assert float(m1["meta_gain_mean"]) == pytest.approx(1.0)
    _, m2, (_, c2) = lifetime(g, k, on, rp=rp(k_r=4.0, k_s=-2.0))
    assert not np.array_equal(np.asarray(c2.w), np.asarray(c0.w))
    assert float(c2.meta.Q.sum()) > 0 and float(c2.meta.S) > 0


def test_counts_reset_each_trial():
    cfg = load_config(CFG, {**BASE, "plasticity.meta": True})
    g = random_genome(jax.random.PRNGKey(0), cfg)
    _, m, (_, c) = lifetime(g, jax.random.PRNGKey(1), cfg, rp=rp())
    # cnt holds only the current (last, partial) trial: far below lifetime spikes per neuron
    assert float(c.meta.cnt.sum()) < float(m["rate_hz"]) * cfg.n_neurons * 6 * 0.9


def test_genes_streams_and_decode():
    cfg = load_config(CFG, BASE)
    g = random_genome(jax.random.PRNGKey(0), cfg)
    assert g.rule.shape == (N_RULE_PARAMS,)
    # pre-meta genes keep their stream: equal to the 6-gene draw
    k = jax.random.split(jax.random.PRNGKey(0), 8)
    old = jnp.concatenate([jax.random.uniform(k[5], (5,)), jax.random.uniform(k[6], (1,))])
    np.testing.assert_array_equal(g.rule[:N_PRE_META], old)
    m = perturb_rule(jax.random.PRNGKey(5), g, 0.1)
    old_eps = jnp.concatenate([jax.random.normal(jax.random.PRNGKey(5), (5,)),
                               jax.random.normal(jax.random.fold_in(jax.random.PRNGKey(5), 1), (1,))])
    np.testing.assert_allclose(m.rule[:N_PRE_META], jnp.clip(g.rule[:N_PRE_META] + 0.1 * old_eps, 0, 1))
    r = decode_rule(jnp.array([0.5] * 6 + [1.0, 0.0, 0.0, 1.0]), cfg)
    assert float(r.k_r) == pytest.approx(4.0) and float(r.k_s) == pytest.approx(-4.0)
    assert float(r.tau_r) == pytest.approx(2.0) and float(r.tau_s) == pytest.approx(100.0, rel=1e-5)


def test_old_genome_loads_padded(tmp_path):
    cfg = load_config(CFG, BASE)
    g = random_genome(jax.random.PRNGKey(0), cfg)
    save_genome(tmp_path / "g.npz", g._replace(rule=g.rule[:N_PRE_META]))
    g2 = load_genome(tmp_path / "g.npz")
    assert g2.rule.shape == (N_RULE_PARAMS,)
    np.testing.assert_array_equal(g2.rule[:N_PRE_META], g.rule[:N_PRE_META])
    assert float(decode_rule(g2.rule, cfg).k_r) == pytest.approx(0.0)


def test_validation():
    with pytest.raises(ValueError, match="meta needs rule"):
        load_config(CFG, {"plasticity.rule": "identity", "plasticity.meta": True})
    load_config(CFG, {"plasticity.rule": "three_factor", "plasticity.meta": True})


# ── credit_snr (v2) ──────────────────────────────────────────────────────────

def snr_rp(**kw):
    return rp(**{"gamma": 1.0, "tau_c": 10.0, "kappa": 0.0, **kw})


def run_events(samples_a, deltas, p):
    """Feed per-trial spike counts [T, N] and δ [T] through on_event; return the state."""
    ms = meta.init(samples_a.shape[1])
    for a, d in zip(samples_a, deltas):
        ms = meta.on_event(ms._replace(cnt=jnp.asarray(a, jnp.float32)), jnp.array(True),
                           jnp.float32(0.0), jnp.float32(d), p, 4.0, "credit_snr")
    return ms


def test_snr_first_event_closed_and_bias_correction():
    p = snr_rp(gamma=1.0)
    ms = meta.init(2)._replace(cnt=jnp.array([3.0, 1.0]))
    out = meta.on_event(ms, jnp.array(True), jnp.float32(0.0), jnp.float32(0.5), p, 4.0, "credit_snr")
    np.testing.assert_array_equal(out.gain, 0.0)          # no evidence yet → gate closed (γ > 0)
    lam = math.exp(-1 / 10)
    np.testing.assert_allclose(out.abar / (1 - lam), [3.0, 1.0], rtol=1e-5)   # bias-corrected mean = a
    np.testing.assert_array_equal(out.c, 0.0)              # first deviation is defined as 0
    assert float(out.n) == 1.0


def test_snr_separates_relevant_from_noise_neurons():
    rng = np.random.default_rng(0)
    T = 300
    dev = rng.normal(size=(T, 2)) * 3.0
    a = 10.0 + dev                                         # neuron 0 and 1: same variance
    delta = np.where(rng.random(T) < 0.8, 0.5 * np.sign(dev[:, 0]), rng.choice([-0.5, 0.5], T))  # δ tracks neuron 0
    ms = run_events(a, delta, snr_rp(tau_c=30.0, kappa=2.0))
    rho, rt = (np.asarray(x) for x in meta.credit_snr(ms, snr_rp(tau_c=30.0, kappa=2.0)))
    assert rho[0] > 0.4 and rt[0] > 0.2                    # relevant neuron: gate open
    assert rt[1] == 0.0                                     # noise neuron: below the floor → exactly 0
    g = np.asarray(meta.gain(ms, snr_rp(tau_c=30.0, kappa=2.0), 4.0, "credit_snr"))
    assert g[0] > 0.2 and g[1] == 0.0


def test_snr_noise_floor_rate():
    """With zero true covariance, κ = 2 keeps the gate shut on most trials."""
    rng = np.random.default_rng(1)
    p = snr_rp(tau_c=30.0, kappa=2.0)
    N, T = 200, 150
    a = 10.0 + rng.normal(size=(T, N)) * 3.0
    delta = rng.choice([-0.5, 0.5], T)
    ms = run_events(a, delta, p)
    _, rt = meta.credit_snr(ms, p)
    assert float(np.mean(np.asarray(rt) > 0)) < 0.15
    _, rt0 = meta.credit_snr(ms, snr_rp(tau_c=30.0, kappa=0.0))
    assert float(np.mean(np.asarray(rt0) > 0)) > 0.9       # κ = 0: residual updates everywhere


def test_snr_gamma_zero_is_neutral_and_lifetime_runs():
    on = load_config(CFG, {**BASE, "plasticity.meta": True, "plasticity.meta_signal": "credit_snr"})
    off = load_config(CFG, BASE)
    g = random_genome(jax.random.PRNGKey(0), off)
    k = jax.random.PRNGKey(3)
    _, _, (_, c0) = lifetime(g, k, off, rp=rp())
    _, m1, (_, c1) = lifetime(g, k, on, rp=snr_rp(gamma=0.0))
    np.testing.assert_array_equal(c0.w, c1.w)
    _, m2, (_, c2) = lifetime(g, k, on, rp=snr_rp(gamma=1.0, kappa=1.0))
    assert not np.array_equal(np.asarray(c2.w), np.asarray(c0.w))
    assert 0.0 <= float(m2["meta_open_frac"]) <= 1.0 and float(c2.meta.n) > 0


def test_snr_genes_decode_and_streams():
    cfg = load_config(CFG, BASE)
    g = random_genome(jax.random.PRNGKey(0), cfg)
    assert g.rule.shape == (N_RULE_PARAMS,)
    r = decode_rule(jnp.array([0.5] * 10 + [1.0, 0.0, 0.5]), cfg)
    assert float(r.gamma) == pytest.approx(2.0) and float(r.tau_c) == pytest.approx(5.0)
    assert float(r.kappa) == pytest.approx(2.0)
    # v1 genes keep their stream
    k = jax.random.split(jax.random.PRNGKey(0), 8)
    np.testing.assert_array_equal(g.rule[6:10], jax.random.uniform(jax.random.fold_in(k[6], 0x4D45), (4,)))
    with pytest.raises(ValueError, match="meta_signal"):
        load_config(CFG, {**BASE, "plasticity.meta_signal": "bogus"})

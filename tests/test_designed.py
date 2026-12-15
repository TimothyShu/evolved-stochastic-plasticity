"""Designed Stage 1 topology (W4)."""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from esp import plasticity
from esp.config import load_config, replace
from esp.genome import decode
from esp.genome import designed as dsg
from esp.genome.direct import N_RULE_PARAMS


@pytest.fixture
def dcfg():
    return load_config("configs/stage1_evidence.yaml",
                       {"genome.decoder": "designed", "task.n_trials": 6, "task.delay_ms": 250.0})


def _blocks(cfg, g):
    n_in, H = cfg.n_in, cfg.genome.n_hidden_max
    e = np.asarray(g.edge_mask)
    return e[:n_in, :H], e[:n_in, H:], e[n_in:n_in + H, :H], e[n_in:n_in + H, H:], e[n_in + H:, :]


def test_structure(dcfg):
    g = dsg.build_genome(jax.random.PRNGKey(0), dcfg)
    in_hid, in_out, rec, readout, from_out = _blocks(dcfg, g)
    gc = dcfg.genome
    assert in_hid.mean() == pytest.approx(gc.design_p_in)
    assert rec.mean() == pytest.approx(gc.design_p_rec, abs=0.02)
    assert not np.any(np.diag(rec))                          # no self-loops
    assert readout.mean() == pytest.approx(gc.design_p_out)
    ip = dcfg.io.in_pop
    go = slice(gc.design_go_channel * ip, (gc.design_go_channel + 1) * ip)
    assert np.all(in_out[go]) and in_out.sum() == ip * gc.n_out   # only GO → outputs
    assert not np.any(from_out)                                # outputs project nowhere
    inh = np.asarray(g.inhib)
    assert inh[:gc.n_hidden_max].sum() == round(0.2 * gc.n_hidden_max) and not inh[-gc.n_out:].any()


def test_plasticity_mask_main_and_readout_only(dcfg):
    g = dsg.build_genome(jax.random.PRNGKey(0), dcfg)
    e, p = np.asarray(g.edge_mask), np.asarray(g.plastic)
    H, n_in = dcfg.genome.n_hidden_max, dcfg.n_in
    go_out = np.zeros_like(e)
    ip, ch = dcfg.io.in_pop, dcfg.genome.design_go_channel
    go_out[ch * ip:(ch + 1) * ip, H:] = True
    assert np.array_equal(p, e & ~go_out)                      # all but the GO scaffold
    r = dsg.build_genome(jax.random.PRNGKey(0), replace(dcfg, **{"genome.design_readout_only": True}))
    pr = np.asarray(r.plastic)
    assert np.array_equal(pr[n_in:n_in + H, H:], np.asarray(r.edge_mask)[n_in:n_in + H, H:])
    assert pr.sum() == pr[n_in:n_in + H, H:].sum()


def test_lif_alif_split(dcfg):
    d = np.asarray(dsg.delta_theta(dcfg))
    H = dcfg.genome.n_hidden_max
    assert np.all(d[:50] == 0.0) and np.allclose(d[50:H], 0.1) and np.all(d[H:] == 0.0)


def test_weight_scales_per_pathway(dcfg):
    cfg = replace(dcfg, **{"genome.design_scale_in": 2.0, "genome.design_scale_rec": 3.0,
                           "genome.design_scale_out": 5.0, "genome.design_scale_go": 7.0})
    g = dsg.build_genome(jax.random.PRNGKey(0), cfg)
    s = np.asarray(dsg.weight_std(g, cfg))
    base, H, n_in = cfg.genome.w_init_std, cfg.genome.n_hidden_max, cfg.n_in
    inh = np.asarray(g.inhib)[:H]
    assert np.allclose(s[:n_in, :H], 2.0 * base)
    rec = s[n_in:n_in + H, :H]
    assert np.allclose(rec[~inh], 3.0 * base) and np.allclose(rec[inh], 12.0 * base)   # g = 4
    ch, ip = cfg.genome.design_go_channel, cfg.io.in_pop
    assert np.allclose(s[ch * ip:(ch + 1) * ip, H:], 7.0 * base)
    ph = decode(g, jax.random.PRNGKey(1), cfg)
    w0 = np.asarray(ph.w0)
    assert np.all(w0[~np.asarray(g.edge_mask)] == 0.0)
    assert np.array_equal(np.asarray(ph.w_std), s)


def test_matched_forgetting_targets_per_synapse_std():
    """Per-synapse newborn law |N(0, s_ij)| when w_std is an array."""
    cfg = load_config("configs/stage1_evidence.yaml", {"plasticity.forgetting": True,
                                                       "plasticity.noise_mode": "matched"})
    one = jnp.asarray(1.0)
    rp = plasticity.RuleParams(one, one, one, one, one, jnp.asarray(100.0))
    std = jnp.concatenate([jnp.full(100_000, 0.1), jnp.full(100_000, 0.6)])
    mask = jnp.ones(200_000, bool)

    def step(w, k):
        return plasticity.forget(w, jax.random.normal(k, w.shape), mask, rp, cfg, 1.0, None, std), None

    w, _ = jax.lax.scan(step, jnp.full(200_000, 1.0), jax.random.split(jax.random.PRNGKey(0), 2000))
    hn = math.sqrt(2 / math.pi)
    assert abs(float(w[:100_000].mean()) - 0.1 * hn) < 0.002
    assert abs(float(w[100_000:].mean()) - 0.6 * hn) < 0.006


def test_designed_lifetime_runs_with_rules(dcfg):
    from esp.rollout import lifetime
    for kw in [{"plasticity.rule": "three_factor"},
               {"plasticity.rule": "perturbation", "plasticity.forgetting": True,
                "plasticity.noise_mode": "matched"}]:
        cfg = replace(dcfg, **kw)
        g = dsg.build_genome(jax.random.PRNGKey(0), cfg, rule=jnp.full(N_RULE_PARAMS, 0.5))
        _, m, (ph, c) = lifetime(g, jax.random.PRNGKey(1), cfg)
        frozen = ~np.asarray(ph.plastic_mask)
        assert np.array_equal(np.asarray(c.w)[frozen], np.asarray(ph.w0)[frozen])   # incl. GO scaffold
        assert int(m["trials_completed"]) == 6 and float(m["rate_hidden_hz"]) >= 0.0

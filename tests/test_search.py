"""W5: rule-param / baseline overrides and the search plumbing."""
import jax
import jax.numpy as jnp
import numpy as np

from esp import search
from esp.config import load_config, replace
from esp.genome import designed as dsg
from esp.genome.direct import decode_rule
from esp.rollout import lifetime

CFG = load_config("configs/stage1_evidence.yaml", {
    "task.n_trials": 4, "task.delay_ms": 250, "task.criterion_window": 2,
    "task.final_window": 2, "plasticity.rule": "three_factor"})


def _run(cfg, **kw):
    g = dsg.build_genome(jax.random.PRNGKey(3), cfg, rule=jnp.full(6, 0.4))
    _, m, (ph, c) = lifetime(g, jax.random.PRNGKey(4), cfg, **kw)
    return m, c


def test_rp_override_matches_genome_decode():
    rp = decode_rule(jnp.full(6, 0.4), CFG)
    m0, c0 = _run(CFG)
    m1, c1 = _run(CFG, rp=rp)
    assert np.array_equal(np.asarray(c0.w), np.asarray(c1.w))


def test_decay_override_matches_baseline_trials():
    d = float(np.exp(-1.0 / CFG.neuromod.baseline_trials))
    _, c0 = _run(CFG)
    _, c1 = _run(CFG, baseline_decay=jnp.float32(d))
    # float32 traced decay vs a Python-float constant: ~1e-7 differences, nothing more
    np.testing.assert_allclose(np.asarray(c0.w), np.asarray(c1.w), rtol=0, atol=2e-6)


def test_decay_override_changes_learning():
    _, c0 = _run(CFG, baseline_decay=jnp.float32(0.5))
    _, c1 = _run(CFG, baseline_decay=jnp.float32(0.99))
    assert not np.allclose(np.asarray(c0.w), np.asarray(c1.w))


def test_sample_ranges_and_defaults():
    for rule, space in search.SPACES.items():
        _, decay, tab = search.sample(rule, jax.random.PRNGKey(0), 256, CFG)
        for k, (lo, hi) in space.items():
            assert tab[k].min() >= lo * (1 - 1e-6) and tab[k].max() <= hi * (1 + 1e-6)
            # log-uniform: about half the mass below the geometric mean
            assert 0.35 < np.mean(tab[k] < np.sqrt(lo * hi)) < 0.65
        assert np.all((np.asarray(decay) > 0) & (np.asarray(decay) < 1))


def test_evaluate_chunks_match_unchunked():
    cfg = replace(CFG, **{"task.n_trials": 2})
    rp, decay, _ = search.sample("three_factor", jax.random.PRNGKey(1), 3, cfg)
    keys = jax.random.split(jax.random.PRNGKey(2), 2)
    ev = search.make_evaluator(cfg)
    a = search.evaluate(ev, rp, decay, keys, chunk=3)
    b = search.evaluate(ev, rp, decay, keys, chunk=2)   # padded last chunk
    for k in a:
        np.testing.assert_allclose(a[k], b[k], rtol=1e-6, atol=1e-6)


def test_best_index_lexicographic():
    s = {"reach_frac": np.array([0.5, 0.75, 0.75]), "final_acc": np.array([0.9, 0.6, 0.7]),
         "median_ttc": np.array([10, 50, 80])}
    assert search.best_index(s) == 2


def test_restrict_plastic_pathways():
    from esp.genome.direct import random_genome
    c = load_config("configs/stage2_test.yaml")
    g = random_genome(jax.random.PRNGKey(0), c)
    H, NI = c.genome.n_hidden_max, c.n_in
    ho = np.asarray(search.restrict_plastic(g, c, "hid_out").plastic)
    assert ho[NI:NI + H, H:].all() and not ho[:NI].any() and not ho[:, :H].any() and not ho[NI + H:].any()
    io = np.asarray(search.restrict_plastic(g, c, "into_out").plastic)
    up = np.asarray(search.restrict_plastic(g, c, "upstream").plastic)
    assert not (io & up).any() and ((io | up) == np.asarray(g.plastic)).all()
    assert search.restrict_plastic(g, c, "all") is g

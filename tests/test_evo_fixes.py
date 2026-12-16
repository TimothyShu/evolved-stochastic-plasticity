"""Ported ctrnn_lattice_evo fixes: penalty clamp, balanced churn, prune toggle,
derived reference costs, rate cost, schedule validation."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from esp.config import load_config, replace
from esp.evo.loop import adjusted_fitness, edge_count_cost, init_population, reference_costs
from esp.evo.mutation import churn_edges, mutate
from esp.genome.direct import connected, random_genome

CFG = load_config("configs/stage0_reflex.yaml", {"evo.population_size": 32})


def test_penalty_clamp_never_negative():
    cfg = replace(CFG, **{"evo.edge_frac": 5.0})        # penalty term ≫ 1
    pop = init_population(jax.random.PRNGKey(0), cfg)
    f = adjusted_fitness(jnp.full(32, 0.9), pop, cfg, 0)
    assert np.all(np.asarray(f) >= 0.0)


def test_clamp_is_identity_below_one():
    cfg = replace(CFG, **{"evo.edge_frac": 0.1})
    pop = init_population(jax.random.PRNGKey(0), cfg)
    C0, _ = reference_costs(cfg)
    e = np.asarray(jax.vmap(lambda g: edge_count_cost(g, cfg))(pop))
    f = np.asarray(adjusted_fitness(jnp.full(32, 0.5), pop, cfg, 0))
    np.testing.assert_allclose(f, 0.5 * (1 - 0.1 * e / C0), rtol=1e-5)


def test_churn_is_driftless():
    """E[ΔE] = 0: mean edge change over many independent applications ≈ 0 relative
    to the per-application turnover (prune off so only the operator is measured)."""
    cfg = replace(CFG, **{"genome.init_edge_density": 0.4})
    keys = jax.random.split(jax.random.PRNGKey(1), 4000)
    g = random_genome(jax.random.PRNGKey(2), cfg)
    E0 = int(jnp.sum(connected(g, cfg)))
    dE = jax.vmap(lambda k: jnp.sum(connected(churn_edges(k, g, cfg, 0.02), cfg)) - E0)(keys)
    dE = np.asarray(dE, float)
    assert abs(dE.mean()) < 4 * dE.std() / np.sqrt(len(dE))      # no systematic drift
    assert dE.std() > 0                                           # it does churn


def test_churn_scales_with_edge_count():
    cfg = replace(CFG, **{"genome.init_edge_density": 0.4})
    g = random_genome(jax.random.PRNGKey(2), cfg)
    E0 = int(jnp.sum(connected(g, cfg)))
    keys = jax.random.split(jax.random.PRNGKey(3), 500)
    changed = jax.vmap(lambda k: jnp.sum(churn_edges(k, g, cfg, 0.02).edge_mask != g.edge_mask))(keys)
    # ≈ 2·p·E slots change (adds + removes)
    assert abs(np.mean(changed) / (2 * 0.02 * E0) - 1) < 0.15


def test_churn_respects_structure():
    cfg = CFG
    g = random_genome(jax.random.PRNGKey(4), cfg)
    g2 = churn_edges(jax.random.PRNGKey(5), g, cfg, 0.2)
    new = np.asarray(g2.edge_mask & ~g.edge_mask)
    pre_act = np.concatenate([np.ones(cfg.n_in, bool), np.asarray(g.active)])
    assert not np.any(new & ~(pre_act[:, None] & np.asarray(g.active)[None, :]))   # active endpoints only
    selfs = np.eye(cfg.n_pre, cfg.n_neurons, k=-cfg.n_in, dtype=bool)
    assert not np.any(new & selfs)
    assert np.all(np.asarray(g2.w)[new] > 0)


def test_prune_toggle():
    on = replace(CFG, **{"evo.edge_ops": "churn", "evo.edge_churn": 0.3})
    off = replace(on, **{"evo.prune_isolated": False})
    g = random_genome(jax.random.PRNGKey(6), on)
    a = mutate(jax.random.PRNGKey(7), g, on)
    b = mutate(jax.random.PRNGKey(7), g, off)
    assert int(a.active.sum()) <= int(b.active.sum())


def test_derived_reference_costs():
    cfg = replace(CFG, **{"evo.C0_edge": None, "evo.C0_wiring": None})
    e, d = reference_costs(cfg)
    pop = jax.vmap(lambda k: random_genome(k, cfg))(jax.random.split(jax.random.PRNGKey(0), 64))
    assert abs(e - float(jnp.mean(jax.vmap(lambda g: edge_count_cost(g, cfg))(pop)))) < 1e-3
    assert d > 0
    assert reference_costs(replace(CFG, **{"evo.C0_edge": 7.0, "evo.C0_wiring": 3.0})) == (7.0, 3.0)


def test_rate_cost():
    cfg = replace(CFG, **{"evo.rate_frac": 0.5, "evo.C0_rate": 10.0})
    pop = init_population(jax.random.PRNGKey(0), cfg)
    f = np.asarray(adjusted_fitness(jnp.full(32, 1.0), pop, cfg, 0, {"rate_hz": jnp.full(32, 4.0)}))
    np.testing.assert_allclose(f, 0.8, rtol=1e-6)
    with pytest.raises(ValueError):
        adjusted_fitness(jnp.full(32, 1.0), pop, cfg, 0, {})


@pytest.mark.parametrize("bad", [
    {"evo.edge_frac": -0.1}, {"evo.C0_edge": 0.0}, {"evo.edge_ops": "lattice"},
    {"evo.penalty_cycle_gens": 100, "evo.penalty_cycle_free_gens": 100},
    {"evo.mutation_warmup_scale": 0.5}, {"evo.tournament_size": 64},
])
def test_validation(bad):
    with pytest.raises(ValueError):
        load_config("configs/stage0_reflex.yaml", {"evo.population_size": 32, **bad})

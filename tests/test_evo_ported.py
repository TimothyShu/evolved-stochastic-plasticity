"""Tests ported from ctrnn_lattice_evo (test_cost / test_pruning / test_mutation /
test_evolution / test_logger) for the evolution machinery esp shares with it.
Lattice-specific tests (grid topology, local fraction, distance kernel, world/
T-maze, Q modularity) have no esp counterpart and are not ported."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from esp.config import ExperimentConfig, replace
from esp.evo.loop import (adjusted_fitness, edge_count_cost, init_population,
                          make_evolve_step, run_evolution, tournament_select)
from esp.evo.mutation import churn_edges, mutate
from esp.genome.direct import connected, hidden_slots, random_genome
from esp.rollout import make_population_eval

BASE = replace(ExperimentConfig(), **{
    "genome.n_hidden_max": 24, "genome.init_hidden_active": 20, "genome.init_edge_density": 0.3,
    "task.horizon": 10, "task.substeps": 5, "task.switch_every": 5,
    "evo.population_size": 8, "evo.n_evals": 2, "evo.n_generations": 4})
# drift-only mutation: churn on, every other operator off
DRIFT = replace(BASE, **{"evo.edge_ops": "churn", "evo.add_node_prob": 0.0, "evo.remove_node_prob": 0.0,
                         "evo.type_flip_prob": 0.0, "evo.plastic_flip_prob": 0.0,
                         "evo.rule_sigma": 0.0, "evo.position_sigma": 0.0})


def E(g, cfg):
    return int(jnp.sum(connected(g, cfg)))


def _drift(g, cfg, p, n, seed):
    cfg = replace(cfg, **{"evo.edge_churn": p})
    step = jax.jit(lambda k, g: mutate(k, g, cfg))
    for i in range(n):
        g = step(jax.random.fold_in(jax.random.PRNGKey(seed), i), g)
    return g


# ── cost (test_cost.py) ───────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def pop():
    return init_population(jax.random.PRNGKey(0), BASE)


@pytest.mark.parametrize("frac", [0.0, 0.05, 0.2, 0.6, 1.0, 1.2, 2.0, 5.0])
def test_ordering_preserved_across_frac_sweep(pop, frac):
    """THE lattice test: unclamped, edge_frac=5 maps f_raw 0.9 below 0.1."""
    cfg = replace(BASE, **{"evo.edge_frac": frac})
    same = jax.tree_util.tree_map(lambda x: jnp.stack([x[0], x[0]]), pop)   # identical cost
    cfg2 = cfg
    hi, lo = np.asarray(adjusted_fitness(jnp.array([0.9, 0.1]), same, cfg2, 0))
    assert hi >= lo


def test_ordering_preserved_with_all_three_penalties(pop):
    cfg = replace(BASE, **{"evo.edge_frac": 0.6, "evo.dist_frac": 0.6, "evo.rate_frac": 0.6,
                           })
    same = jax.tree_util.tree_map(lambda x: jnp.stack([x[0], x[0]]), pop)
    hi, lo = np.asarray(adjusted_fitness(jnp.array([0.9, 0.1]), same, cfg, 0,
                                         {"rate_hz": jnp.array([20.0, 20.0])}))
    assert hi >= lo >= 0.0


def test_scale_in_unit_interval_and_monotone(pop):
    prev = None
    for frac in [0.0, 0.1, 0.3, 0.6, 1.0, 3.0]:
        cfg = replace(BASE, **{"evo.edge_frac": frac})
        f = np.asarray(adjusted_fitness(jnp.ones(8), pop, cfg, 0))
        assert np.all((f >= 0) & (f <= 1))
        if prev is not None:
            assert np.all(f <= prev + 1e-7)
        prev = f


def test_zero_raw_fitness_stays_zero(pop):
    cfg = replace(BASE, **{"evo.edge_frac": 0.5})
    assert np.all(np.asarray(adjusted_fitness(jnp.zeros(8), pop, cfg, 0)) == 0.0)


def test_penalty_at_reference_equals_frac():
    """With C0 derived (None) a genome at the reference cost loses exactly frac."""
    cfg = replace(BASE, **{"evo.edge_frac": 0.2, "evo.C0_edge": None, "evo.C0_wiring": None,
                           "evo.population_size": 64})
    pop = jax.vmap(lambda k: random_genome(k, cfg))(jax.random.split(jax.random.PRNGKey(0), 64))
    f = np.asarray(adjusted_fitness(jnp.ones(64), pop, cfg, 0))
    assert abs(f.mean() - 0.8) < 1e-4


def test_fewer_edges_scores_higher(pop):
    cfg = replace(BASE, **{"evo.edge_frac": 0.3})
    g = jax.tree_util.tree_map(lambda x: x[0], pop)
    sparser = churn_edges(jax.random.PRNGKey(1), g, BASE, 0.0)
    sparser = sparser._replace(edge_mask=sparser.edge_mask & (jax.random.uniform(
        jax.random.PRNGKey(2), g.edge_mask.shape) < 0.5))
    assert E(sparser, BASE) < E(g, BASE)
    two = jax.tree_util.tree_map(lambda a, b: jnp.stack([a, b]), g, sparser)
    dense_f, sparse_f = np.asarray(adjusted_fitness(jnp.array([0.7, 0.7]), two, cfg, 0))
    assert sparse_f > dense_f


def test_warmup_ramps_penalty(pop):
    cfg = replace(BASE, **{"evo.edge_frac": 0.5, "evo.penalty_warmup_gens": 10})
    f0 = np.asarray(adjusted_fitness(jnp.ones(8), pop, cfg, 0))
    f5 = np.asarray(adjusted_fitness(jnp.ones(8), pop, cfg, 5))
    f10 = np.asarray(adjusted_fitness(jnp.ones(8), pop, cfg, 10))
    assert np.all(f0 == 1.0) and np.all(f10 <= f5) and np.all(f5 <= f0)


# ── churn / pruning drift (test_pruning.py) ───────────────────────────────────

@pytest.fixture(scope="module")
def g():
    return random_genome(jax.random.PRNGKey(3), DRIFT)


def test_zero_churn_is_noop(g):
    g2 = churn_edges(jax.random.PRNGKey(4), g, DRIFT, 0.0)
    assert bool(jnp.all(g2.edge_mask == g.edge_mask)) and bool(jnp.all(g2.w == g.w))


def test_churn_saturates_and_empties_gracefully(g):
    full = churn_edges(jax.random.PRNGKey(5), g, DRIFT, 1.0)       # asks for ~E adds and ~E removes
    assert np.all(np.isfinite(np.asarray(full.w)))
    pre_act = np.concatenate([np.ones(DRIFT.n_in, bool), np.asarray(g.active)])
    assert not np.any(np.asarray(full.edge_mask) & ~(pre_act[:, None] & np.asarray(g.active)[None, :]))


def test_edge_count_holds_over_a_full_run(g):
    """300 generations of drift-only mutation (prune on) must not move E systematically.
    The lattice gate failure: old operators took 1092 edges to ~33 with no selection."""
    start = E(g, DRIFT)
    end = E(_drift(g, DRIFT, 0.01, 300, 6), DRIFT)
    assert end == pytest.approx(start, rel=0.3), (start, end)


@pytest.mark.parametrize("p", [0.002, 0.01, 0.05])
def test_higher_churn_does_not_bias_direction(g, p):
    start = E(g, DRIFT)
    end = E(_drift(g, DRIFT, p, 100, 7), DRIFT)
    assert end == pytest.approx(start, rel=0.35), (p, start, end)


def test_density_is_preserved_from_any_start():
    """No attractor: sparse and dense starts each stay near their own density.
    Measured with prune_isolated OFF: churn itself is driftless, but pruning is
    one-way node death — at density 0.1 (prune on, no selection) 81 → 19 edges and
    21 → 4 active neurons in 200 gens. See test_prune_drifts_sparse_genomes_down."""
    ends = []
    for dens in (0.1, 0.5):
        cfg = replace(DRIFT, **{"genome.init_edge_density": dens, "evo.prune_isolated": False})
        g0 = random_genome(jax.random.PRNGKey(8), cfg)
        s = E(g0, cfg)
        e = E(_drift(g0, cfg, 0.01, 200, 9), cfg)
        assert e == pytest.approx(s, rel=0.35), (dens, s, e)
        ends.append(e)
    assert ends[1] > 2 * ends[0]


def test_prune_drifts_sparse_genomes_down():
    """Documents a known bias (also in ctrnn_lattice_evo: 'node death is one-way'):
    under churn alone, a sparse genome loses neurons to prune_isolated and never
    regains them. A drift-neutral null needs prune_isolated off (or node births)."""
    cfg = replace(DRIFT, **{"genome.init_edge_density": 0.1})
    g0 = random_genome(jax.random.PRNGKey(8), cfg)
    g1 = _drift(g0, cfg, 0.01, 200, 9)
    assert int(g1.active.sum()) < int(g0.active.sum())


def test_coin_node_ops_drift_edges_down():
    """Documents a known bias of the coin node operators: remove_node deletes a
    neuron with all its edges (mean degree k), add_node adds one with 2 → E[ΔE] < 0
    whenever k > 2 (density 0.3: 255 → 116 edges in 200 gens, no selection)."""
    cfg = replace(DRIFT, **{"evo.add_node_prob": 0.05, "evo.remove_node_prob": 0.05,
                            "evo.prune_isolated": False})
    g0 = random_genome(jax.random.PRNGKey(8), cfg)
    assert E(_drift(g0, cfg, 0.01, 200, 9), cfg) < 0.8 * E(g0, cfg)


def test_coin_ops_do_not_scale_with_size():
    """Why churn exists: coin ops change ≤ 2 edges/gen whatever the genome size."""
    cfg = replace(DRIFT, **{"evo.edge_ops": "coin", "evo.add_edge_prob": 1.0,
                            "evo.remove_edge_prob": 1.0, "genome.init_edge_density": 0.5})
    g0 = random_genome(jax.random.PRNGKey(10), cfg)
    g1 = mutate(jax.random.PRNGKey(11), g0, cfg)
    assert int(jnp.sum(g1.edge_mask != g0.edge_mask)) <= 2


# ── mutation (test_mutation.py) ───────────────────────────────────────────────

def test_mutate_deterministic_finite_vmappable(g):
    a = mutate(jax.random.PRNGKey(12), g, DRIFT)
    b = mutate(jax.random.PRNGKey(12), g, DRIFT)
    assert all(bool(jnp.all(x == y)) for x, y in zip(a, b))
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in a if jnp.issubdtype(x.dtype, jnp.floating))
    batch = jax.tree_util.tree_map(lambda x: jnp.stack([x] * 4), g)
    out = jax.vmap(lambda k, gg: mutate(k, gg, DRIFT))(jax.random.split(jax.random.PRNGKey(13), 4), batch)
    assert out.edge_mask.shape == (4,) + g.edge_mask.shape
    assert len({int(jnp.sum(m)) for m in out.edge_mask}) > 1        # diversifies identical genomes


def test_mutate_zero_rates_is_identity(g):
    cfg = replace(DRIFT, **{"evo.edge_churn": 0.0})
    g2 = mutate(jax.random.PRNGKey(14), g, cfg)
    assert all(bool(jnp.all(x == y)) for x, y in zip(g, g2))


def test_mutate_keeps_io_and_active_pairs(g):
    g2 = _drift(g, replace(DRIFT, **{"evo.add_node_prob": 0.3, "evo.remove_node_prob": 0.3}), 0.05, 30, 15)
    assert bool(jnp.all(g2.active[~hidden_slots(DRIFT)]))
    assert bool(jnp.all(g2.edge_mask == connected(g2, DRIFT)))


# ── selection / elitism / resume (test_evolution.py, test_logger.py) ──────────

def test_tournament_always_picks_best_when_k_is_p():
    f = jnp.array([0.1, 0.9, 0.3, 0.5])
    for i in range(10):
        assert int(tournament_select(jax.random.PRNGKey(i), f, 4)) == 1


def test_elitism_best_in_slot_zero_even_at_zero_fitness(pop):
    step = make_evolve_step(BASE)
    for fit, best in [(jnp.arange(8.0), 7), (jnp.zeros(8), 0)]:
        new = step(jax.random.PRNGKey(16), pop, fit, 1.0)
        assert all(bool(jnp.all(a[0] == b[best])) for a, b in zip(new, pop))


def test_selection_prefers_better_network_under_extreme_penalty(pop):
    """With edge_frac huge, f clamps to 0 for everyone — ties, never inversion."""
    cfg = replace(BASE, **{"evo.edge_frac": 50.0})
    f = np.asarray(adjusted_fitness(jnp.linspace(0.1, 0.9, 8), pop, cfg, 0))
    assert np.all(f >= 0) and np.all(np.diff(f[np.argsort(np.linspace(0.1, 0.9, 8))]) >= -1e-7) or np.all(f == 0)


def test_resume_matches_uninterrupted_run(tmp_path):
    cfg = BASE
    ev = make_population_eval(cfg)
    _, _, full = run_evolution(jax.random.PRNGKey(500), cfg, ev,
                               state_checkpoint_dir=tmp_path, state_checkpoint_every=2)
    _, _, resumed = run_evolution(jax.random.PRNGKey(12345), cfg, ev,
                                  resume_from=tmp_path / "state_gen_000002.npz")
    for a, b in zip(full[2:], resumed):
        assert a["generation"] == b["generation"]
        assert a["max_fitness"] == pytest.approx(b["max_fitness"], rel=1e-5)


def test_additive_weight_mutation_ratchets_multiplicative_does_not():
    """21 Dec: additive σN clipped at 0 drifts weights up (identity null rates 15 → 26 Hz);
    multiplicative w·exp(σN) keeps the median."""
    from esp.evo.mutation import perturb_weights
    g0 = random_genome(jax.random.PRNGKey(20), BASE)
    def walk(mode, n=50):
        gg = g0
        for i in range(n):
            gg = perturb_weights(jax.random.PRNGKey(100 + i), gg, 0.1, 2.0, mode)
        return gg
    w0 = np.asarray(g0.w)
    add, mul = np.asarray(walk("additive").w), np.asarray(walk("multiplicative").w)
    assert add.mean() > 1.5 * w0.mean()
    pos = w0 > 0.05
    assert abs(np.median(np.log(mul[pos] / w0[pos]))) < 0.1
    assert np.all(mul >= 0)


def test_weight_mut_prob_touches_fraction():
    from esp.evo.mutation import perturb_weights
    g0 = random_genome(jax.random.PRNGKey(21), BASE)
    g1 = perturb_weights(jax.random.PRNGKey(22), g0, 0.2, 2.0, "multiplicative", 0.1)
    changed = np.asarray(g1.w != g0.w) & (np.asarray(g0.w) > 0)
    assert 0.07 < changed.sum() / (np.asarray(g0.w) > 0).sum() < 0.13


def test_architecture_priors_no_input_to_out_and_lif_outputs():
    from esp.config import load_config
    from esp.genome.direct import decode
    cfg = load_config("configs/stage2_test.yaml", {"genome.input_to_out": False, "genome.out_adaptive": False,
                                                   "genome.out_projects": False, "genome.inherit_weights": True})
    H, NI = cfg.genome.n_hidden_max, cfg.n_in
    g = random_genome(jax.random.PRNGKey(30), cfg)
    assert not np.asarray(connected(g, cfg))[:NI, H:].any()
    step = jax.jit(lambda k, gg: mutate(k, gg, cfg))
    for i in range(100):
        g = step(jax.random.PRNGKey(300 + i), g)
    assert not np.asarray(connected(g, cfg))[:NI, H:].any()
    assert not np.asarray(connected(g, cfg))[NI + H:].any()              # outputs project nowhere
    assert np.asarray(connected(g, cfg))[NI:NI + H, H:].any()          # hidden → out still allowed
    ph = decode(g, jax.random.PRNGKey(1), cfg)
    dth = np.asarray(ph.delta_theta)
    assert (dth[H:] == 0).all() and (dth[:H] > 0).all()

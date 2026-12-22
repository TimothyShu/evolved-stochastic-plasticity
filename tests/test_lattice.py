"""Layered-lattice topology prior (genome/lattice.py, Stage 2b)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from esp.config import load_config
from esp.evo.loop import adjusted_fitness, collect_stats
from esp.evo.mutation import mutate
from esp.genome import lattice
from esp.genome.direct import connected, random_genome

CFG = "configs/stage2b_lattice.yaml"


def small(**kw):
    """2 layers of 3×3, 4 outputs: small enough to check masks by hand."""
    base = {"genome.lattice_layers": 2, "genome.lattice_side": 3, "genome.n_hidden_max": 18,
            "genome.init_hidden_active": 18, "genome.n_out": 4, "io.out_pool": 2,
            "genome.lattice_max_shortcuts": 10, "genome.lattice_init_shortcuts": 4}
    base.update(kw)
    return load_config(CFG, base)


def test_local_mask_by_hand():
    cfg = small()
    local, short = lattice.masks(cfg)
    n_in, H = cfg.n_in, 18
    assert not (local & short).any()
    assert local[:n_in, :9].all() and not local[:n_in, 9:].any()          # inputs → layer 0 only
    assert local[n_in + 9:n_in + 18, H:].all()                             # last layer → outputs
    assert not (local | short)[n_in + H:].any()                            # outputs never project
    hh = local[n_in:n_in + H, :H]
    assert not np.diag(hh).any()                                           # no self-loops
    # within layer 0, 3×3 grid, radius 1: centre (cell 4) reaches all 8 others; corner 0 reaches 3
    assert hh[4, :9].sum() == 8 and hh[0, :9].sum() == 3
    # feedforward 0 → 1: corner cell 0 reaches cells {0, 1, 3, 4} of layer 1; no feedback
    assert set(np.flatnonzero(hh[0, 9:18])) == {0, 1, 3, 4}
    assert not hh[9:18, :9].any()


def test_shortcuts_are_forward_skips():
    cfg = small()
    _, short = lattice.masks(cfg)
    n_in, H = cfg.n_in, 18
    # 2 layers: the only skips are inputs → layer 1, inputs → outputs, layer 0 → outputs
    assert short[:n_in, 9:H].all() and short[:n_in, H:].all() and short[n_in:n_in + 9, H:].all()
    assert short.sum() == n_in * 9 + n_in * 4 + 9 * 4
    no_io = lattice.masks(small(**{"genome.input_to_out": False}))[1]
    assert not no_io[:n_in, H:].any()


def test_toggles_change_local_mask():
    cfg = small(**{"genome.lattice_recurrent": False, "genome.lattice_feedback": True})
    local, _ = lattice.masks(cfg)
    n_in = cfg.n_in
    hh = local[n_in:n_in + 18, :18]
    assert not hh[:9, :9].any() and not hh[9:, 9:].any()   # no within-layer edges
    assert hh[9:18, :9].any()                                # feedback present


def test_random_genome_respects_lattice():
    cfg = small()
    g = random_genome(jax.random.PRNGKey(0), cfg)
    local, short = lattice.masks(cfg)
    em = np.asarray(g.edge_mask)
    assert not (em & ~(local | short)).any()
    assert int(lattice.n_shortcuts(g.edge_mask, cfg)) == 4
    assert g.active.all()
    # hidden↔hidden local slots at density 1.0 are all present
    n_in = cfg.n_in
    hh = local[n_in:n_in + 18, :18]
    assert em[n_in:n_in + 18, :18][hh].all()


def test_mutation_keeps_lattice_and_cap():
    cfg = small(**{"evo.shortcut_churn": 5.0})   # strong upward shortcut pressure
    local, short = lattice.masks(cfg)
    g = random_genome(jax.random.PRNGKey(0), cfg)
    m = jax.jit(lambda k, g: mutate(k, g, cfg))
    seen_cap = False
    for i in range(200):
        g = m(jax.random.PRNGKey(i), g)
        em = np.asarray(g.edge_mask)
        assert not (em & ~(local | short)).any()
        n = int(lattice.n_shortcuts(g.edge_mask, cfg))
        assert n <= cfg.genome.lattice_max_shortcuts
        seen_cap |= n == cfg.genome.lattice_max_shortcuts
    assert seen_cap
    assert g.active.all()


def test_cap_drops_only_excess_shortcuts():
    cfg = small()
    _, short = lattice.masks(cfg)
    em = jnp.asarray(short | lattice.masks(cfg)[0])          # every slot on
    capped = lattice.cap_shortcuts(jax.random.PRNGKey(1), em, cfg)
    assert int(lattice.n_shortcuts(capped, cfg)) == 10
    assert bool(jnp.all(capped[~jnp.asarray(short)] == em[~jnp.asarray(short)]))   # locals untouched


def test_shortcut_penalty():
    cfg = small(**{"evo.shortcut_frac": 0.1})
    keys = jax.random.split(jax.random.PRNGKey(0), 2)
    pop = jax.vmap(lambda k: random_genome(k, cfg))(keys)
    # second genome: drop its shortcuts → no penalty
    em = pop.edge_mask.at[1].set(pop.edge_mask[1] & ~lattice.shortcut_mask(cfg))
    pop = pop._replace(edge_mask=em)
    f = adjusted_fitness(jnp.array([1.0, 1.0]), pop, cfg, gen=0)
    np.testing.assert_allclose(np.asarray(f), [1.0 - 0.1 * 4 / 10, 1.0], rtol=1e-6)
    stats = collect_stats(0, f, f, {}, pop, cfg)
    assert stats["mean_shortcuts"] == 2.0 and stats["best_shortcuts"] == 0.0


def test_validation():
    with pytest.raises(ValueError, match="lattice_side"):
        small(**{"genome.n_hidden_max": 20, "genome.init_hidden_active": 20})
    with pytest.raises(ValueError, match="churn"):
        small(**{"evo.prune_isolated": True})
    with pytest.raises(ValueError, match="init_shortcuts"):
        small(**{"genome.lattice_init_shortcuts": 11})
    with pytest.raises(ValueError, match="topology = lattice"):
        load_config("configs/stage2_test.yaml", {"evo.shortcut_frac": 0.1})


def test_stage2b_config_lifetime_runs():
    cfg = load_config(CFG, {"task.n_trials": 3, "plasticity.rule": "three_factor"})
    g = random_genome(jax.random.PRNGKey(0), cfg)
    assert int(jnp.sum(connected(g, cfg))) > 2000
    from esp.rollout import lifetime
    f, m, _ = jax.jit(lambda k: lifetime(g, k, cfg))(jax.random.PRNGKey(1))
    assert np.isfinite(float(f))

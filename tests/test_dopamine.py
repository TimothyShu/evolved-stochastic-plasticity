"""Stage 3b: delayed reward, held grounding pulse, dopamine-pool modulator, firewall."""
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from esp import neuromod
from esp.config import load_config
from esp.genome.direct import N_PRE_DA, N_RULE_PARAMS, decode, decode_rule, random_genome
from esp.plasticity import RuleParams
from esp.rollout import lifetime
from esp.tasks import evidence as ev

CFG = "configs/stage3b_delay.yaml"


def rp(**kw):
    f = lambda x: jnp.asarray(x, jnp.float32)
    base = dict(tau_pre=20.0, tau_post=100.0, tau_elig=200.0, eta=1e-2, a_minus=1.0, tau_prior=1e5,
                k_da=0.0)
    base.update(kw)
    return RuleParams(**{k: f(v) for k, v in base.items()})


def test_delayed_reward_timing():
    cfg = load_config(CFG, {"task.n_trials": 3})
    tm = ev.timing(cfg)
    rd = ev.reward_delay_steps(cfg)
    assert rd == 100
    s, _ = ev.reset(jax.random.PRNGKey(0), cfg)
    rewards, revs, ends = [], [], []
    for t in range(tm.trial):
        # always answer "right" with a big count so the decision is never silent
        s, _, r, _ = ev.step(s, jnp.array([0.0, 50.0]), cfg)
        e = ev.events(s, cfg)
        rewards.append(float(r)); revs.append(bool(e.reward_event)); ends.append(bool(e.end))
    t_dec = ends.index(True)
    assert t_dec == tm.go_end
    assert revs.index(True) == t_dec + rd and sum(revs) == 1   # one delivery, rd steps later
    assert sum(rewards) in (0.0, 1.0) and all(r == 0.0 for r in rewards[:t_dec + rd])


def test_delay_validation():
    with pytest.raises(ValueError, match="ITI steps"):
        ev.timing(load_config(CFG, {"task.reward_delay_ms": 1190.0}))   # 119 of 120 ITI steps
    ev.timing(load_config(CFG, {"task.reward_delay_ms": 1180.0}))


def test_fitness_counts_each_reward_once_with_hold_and_delay():
    cfg = load_config(CFG, {"task.n_trials": 6, "plasticity.rule": "identity"})
    g = random_genome(jax.random.PRNGKey(0), cfg)
    f, m, (_, c) = lifetime(g, jax.random.PRNGKey(1), cfg)
    assert float(c.ret) == pytest.approx(float(jnp.sum(m["outcomes"])))


def test_modulate_dopamine_by_hand():
    cfg = load_config(CFG, {"neuromod.kind": "dopamine"})
    nm, env_ms = cfg.neuromod, cfg.dt * cfg.task.substeps
    a, c = math.exp(-env_ms / nm.da_tau_ms), math.exp(-env_ms / nm.da_tau_base_ms)
    st = neuromod.init(cfg)
    spikes = 8 * 20.0 * env_ms * 1e-3          # 20 Hz per neuron in the pool
    st, m = neuromod.modulate_dopamine(st, jnp.float32(spikes), cfg)
    f = (1 - a) * 20.0
    b_hat = (1 - c) * f / (1 - c)
    assert float(st[0]) == pytest.approx(f, rel=1e-5)
    assert float(m) == pytest.approx((f - b_hat) / nm.da_ref_hz, abs=1e-6)   # = 0 on step 1
    for _ in range(400):                       # constant input → m decays to ~0
        st, m = neuromod.modulate_dopamine(st, jnp.float32(spikes), cfg)
    assert abs(float(m)) < 1e-2
    st, m = neuromod.modulate_dopamine(st, jnp.float32(spikes * 5), cfg)   # burst → m > 0
    assert float(m) > 0.1


def test_da_slots_and_validation():
    cfg = load_config(CFG, {"neuromod.kind": "dopamine"})
    mask = np.asarray(neuromod.da_slots(cfg))
    H = cfg.genome.n_hidden_max
    assert mask.sum() == 8 and mask[H - 8:H].all() and not mask[H:].any()
    with pytest.raises(ValueError, match="grounding"):
        load_config(CFG, {"neuromod.kind": "dopamine", "io.n_reward_channels": 0})
    with pytest.raises(ValueError, match="meta"):
        load_config(CFG, {"neuromod.kind": "dopamine", "plasticity.meta": True})
    with pytest.raises(ValueError, match="external\\|dopamine"):
        load_config(CFG, {"neuromod.kind": "critic"})


def test_firewall_and_k_da():
    cfg = load_config(CFG, {"neuromod.kind": "dopamine", "task.n_trials": 4})
    g = random_genome(jax.random.PRNGKey(0), cfg)
    ph = decode(g, jax.random.PRNGKey(9), cfg)
    n_obs_in = cfg.n_obs * cfg.io.in_pop
    H = cfg.genome.n_hidden_max
    da = np.asarray(neuromod.da_slots(cfg))
    for k_da in (0.0, 1.0):
        _, m, (ph1, c) = lifetime(g, jax.random.PRNGKey(1), cfg, rp=rp(eta=5e-2, k_da=k_da))
        w0, w = np.asarray(ph1.w0), np.asarray(c.w)
        # grounding rows never change (the firewall)
        np.testing.assert_array_equal(w[n_obs_in:cfg.n_in], w0[n_obs_in:cfg.n_in])
        onto_da = (w - w0)[:, da]
        if k_da == 0.0:
            assert np.abs(onto_da).sum() == 0.0                   # pool inputs frozen
        else:
            assert np.abs(onto_da).sum() > 0.0
        assert np.abs((w - w0)[:, ~da]).sum() > 0.0             # the rest of the network learns
    assert "da_baseline_hz" in m


def test_k_da_gene():
    cfg = load_config(CFG)
    g = random_genome(jax.random.PRNGKey(0), cfg)
    assert g.rule.shape == (N_RULE_PARAMS,) == (14,)
    k = jax.random.split(jax.random.PRNGKey(0), 8)
    np.testing.assert_array_equal(g.rule[10:13], jax.random.uniform(jax.random.fold_in(k[6], 0x534E), (3,)))
    r = decode_rule(jnp.array([0.5] * N_PRE_DA + [1.0]), cfg)
    assert float(r.k_da) == pytest.approx(1.0)
    assert float(decode_rule(jnp.array([0.5] * N_PRE_DA), cfg).kappa) == pytest.approx(2.0)


# ── innate reward wiring + balanced mappings ─────────────────────────────────

INNATE = {"neuromod.kind": "dopamine", "neuromod.da_reward_w": 0.5, "task.reward_delay_ms": 0.0}


def test_innate_wiring_at_birth_and_under_mutation():
    from esp.evo.mutation import mutate
    cfg = load_config(CFG, INNATE)
    da, n_obs_in = np.asarray(neuromod.da_slots(cfg)), cfg.n_obs * cfg.io.in_pop
    g = random_genome(jax.random.PRNGKey(0), cfg)
    assert not np.asarray(g.edge_mask)[:, da].any()               # born a pure relay
    m = jax.jit(lambda k, g: mutate(k, g, cfg))
    for i in range(150):
        g = m(jax.random.PRNGKey(i), g)
    assert not np.asarray(g.edge_mask)[:cfg.n_in, da].any()       # never an evolvable input → pool edge
    assert np.asarray(g.edge_mask)[cfg.n_in:, da].any()           # evolution can add prediction
    ph = decode(g, jax.random.PRNGKey(1), cfg)
    np.testing.assert_allclose(np.asarray(ph.w0)[n_obs_in:cfg.n_in][:, da], 0.5)
    assert not np.asarray(ph.plastic_mask)[n_obs_in:cfg.n_in].any()


def test_innate_pool_signals_reward_not_cue():
    cfg = load_config(CFG, {**INNATE, "task.n_trials": 20})
    tm = ev.timing(cfg)
    g = random_genome(jax.random.PRNGKey(0), cfg)
    _, m, _, ys = lifetime(g, jax.random.PRNGKey(1), cfg, rp=rp(eta=0.0), record=True)
    M = np.asarray(ys["m"])[:20 * tm.trial].reshape(20, tm.trial)
    ok = np.asarray(m["outcomes"]).astype(bool)
    w = slice(tm.go_end + 1, tm.go_end + 21)
    assert ok.any() and (~ok).any()
    assert M[ok][:, w].mean() > M[~ok][:, w].mean() + 1.0
    assert abs(M[:, :tm.cue_period].mean()) < 0.3


def test_forced_flip_and_balanced_eval():
    from esp.rollout import make_population_eval, rollout
    cfg = load_config(CFG, {"plasticity.rule": "identity", "task.reward_delay_ms": 0.0, "task.n_trials": 12,
                            "evo.population_size": 2, "evo.tournament_size": 2, "evo.n_evals": 4, "evo.balance_mapping": True})
    g = random_genome(jax.random.PRNGKey(0), cfg)
    k = jax.random.PRNGKey(4)
    a, b = (np.asarray(rollout(g, k, cfg, f)[1]["outcomes"]) for f in (0, 1))
    drawn = np.asarray(rollout(g, k, cfg)[1]["outcomes"])
    assert np.array_equal(drawn, a) or np.array_equal(drawn, b)
    assert (a + b <= 1).all() and (a + b).sum() > 0       # same choices, opposite reward (silent = both 0)
    pop = jax.tree_util.tree_map(lambda x: jnp.stack([x, x]), g)
    key = jax.random.PRNGKey(7)
    f, _ = make_population_eval(cfg)(pop, key)
    keys = jax.random.split(key, 8).reshape(2, 4, -1)
    want = np.mean([float(rollout(g, keys[0, e], cfg, e % 2)[0]) for e in range(4)])
    assert float(f[0]) == pytest.approx(want, rel=1e-5)
    with pytest.raises(ValueError, match="balance_mapping"):
        load_config(CFG, {"evo.balance_mapping": True, "evo.n_evals": 3})


def test_phase_baseline_by_hand():
    cfg = load_config(CFG, {**INNATE, "neuromod.da_baseline": "phase", "neuromod.baseline_trials": 10.0})
    T, d = neuromod.trial_steps(cfg), math.exp(-0.1)
    st = neuromod.init(cfg)
    assert st.shape == (3 + T,)
    ms = []
    for t in range(2 * T + 1):       # a burst only at phase 5 of every trial
        st, m = neuromod.modulate_dopamine(st, jnp.float32(5.0 if t % T == 5 else 0.0), cfg)
        ms.append(float(m))
    assert ms[5] > 0 and ms[T + 5] == pytest.approx(d * ms[5], rel=1e-3)   # expected burst shrinks
    assert ms[4] == 0.0
    with pytest.raises(ValueError, match="phase"):
        load_config(CFG, {**INNATE, "neuromod.da_baseline": "phase", "neuromod.baseline_trials": 0.0})


def test_external_control_matches_kind_external_signal():
    """Same outcomes → the pool network with da_baseline external broadcasts r − r̄ at events."""
    cfg = load_config(CFG, {**INNATE, "neuromod.da_baseline": "external", "neuromod.baseline_trials": 10.0,
                            "task.n_trials": 8})
    g = random_genome(jax.random.PRNGKey(0), cfg)
    _, m, _, ys = lifetime(g, jax.random.PRNGKey(1), cfg, rp=rp(eta=0.0), record=True)
    M, O = np.asarray(ys["m"]), np.asarray(m["outcomes"])
    d, rb, want = math.exp(-0.1), 0.0, []
    for r in O:
        want.append(r - rb); rb = d * rb + (1 - d) * r
    T, ge = neuromod.trial_steps(cfg), ev.timing(cfg).go_end
    np.testing.assert_allclose(M[ge::T][:8], want, atol=1e-5)
    assert np.count_nonzero(M) == np.count_nonzero(want)

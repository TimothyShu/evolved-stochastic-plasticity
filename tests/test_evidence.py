"""Evidence-accumulation task (W3)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from esp.config import ExperimentConfig, replace
from esp.tasks import evidence as ev


@pytest.fixture
def ecfg():
    return replace(ExperimentConfig(), **{"task.name": "evidence", "io.decoder": "counts",
                                          "task.n_trials": 20, "task.delay_ms": 1000.0})


def _trial(cfg, key=0, action_fn=None):
    """Step one full trial; action_fn(t) -> [2] counts. Returns per-step obs/rewards/states."""
    s, obs = ev.reset(jax.random.PRNGKey(key), cfg)
    tm = ev.timing(cfg)
    rows = []
    for t in range(tm.trial):
        a = jnp.zeros(2) if action_fn is None else jnp.asarray(action_fn(t, s), jnp.float32)
        s_prev = s
        s, obs_next, r, _ = ev.step(s, a, cfg)
        rows.append((np.asarray(obs), float(r), s_prev, s))
        obs = obs_next
    return rows, tm


def test_timing_bellec_defaults(ecfg):
    tm = ev.timing(ecfg)
    assert (tm.cue, tm.gap, tm.cue_period, tm.delay, tm.go, tm.iti) == (10, 5, 105, 100, 15, 20)
    assert tm.trial == 240 and (tm.go_start, tm.go_end) == (205, 219)
    assert ev.horizon(ecfg) == 20 * 240
    assert ecfg.n_obs == 4 and ecfg.n_in == 4 * ecfg.io.in_pop


def test_observation_pattern(ecfg):
    rows, tm = _trial(ecfg)
    obs = np.stack([r[0] for r in rows])
    sides = np.asarray(rows[0][2].sides)
    assert obs[:, 0].sum() + obs[:, 1].sum() == 7 * tm.cue             # 70 cue-on steps
    for i, side in enumerate(sides):                                   # each cue on its side
        seg = obs[i * 15: i * 15 + 10]
        assert np.all(seg[:, side] == 1.0) and np.all(seg[:, 1 - side] == 0.0)
        assert np.all(obs[i * 15 + 10: i * 15 + 15, :2] == 0.0)        # inter-cue gap
    go = np.flatnonzero(obs[:, 2])
    assert go.tolist() == list(range(tm.go_start, tm.go_end + 1))
    assert np.all(obs[tm.cue_period: tm.go_start, :3] == 0.0)          # silent delay
    assert np.all(obs[:, 3] == ecfg.task.noise_level)


@pytest.mark.parametrize("mode,expect", [("target", 1.0), ("other", 0.0), ("tie", 0.0), ("silent", 0.0)])
def test_decision_rule(ecfg, mode, expect):
    def act(t, s):
        tgt = int(s.target)
        v = np.zeros(2)
        if mode == "target":
            v[tgt] = 1
        elif mode == "other":
            v[1 - tgt] = 1
        elif mode == "tie":
            v[:] = 1
        return v
    rows, tm = _trial(ecfg, key=3, action_fn=act)
    rewards = np.array([r[1] for r in rows])
    assert rewards[tm.go_end] == expect
    assert np.count_nonzero(rewards) == int(expect)                    # reward only at decision
    end = [bool(r[3].last_end) for r in rows]
    assert end.index(True) == tm.go_end and sum(end) == 1
    assert int(rows[-1][3].n_silent) == (1 if mode == "silent" else 0)


def test_counts_outside_go_window_ignored(ecfg):
    def act(t, s):                     # vote heavily for the wrong side, but never in the GO window
        tm = ev.timing(ecfg)
        v = np.zeros(2)
        if not (tm.go_start <= t <= tm.go_end):
            v[1 - int(s.target)] = 50
        elif t == tm.go_start:
            v[int(s.target)] = 1
        return v
    rows, tm = _trial(ecfg, key=5, action_fn=act)
    assert rows[tm.go_end][1] == 1.0


def test_trial_wrap_and_events(ecfg):
    rows, tm = _trial(ecfg, key=1)
    last = rows[-1][3]
    assert int(last.t) == 0
    e = ev.events(last, ecfg)
    assert bool(e.start) and not bool(e.end)
    assert bool(ev.events(rows[tm.go_end][3], ecfg).end)


def test_cue_sides_iid_fair(ecfg):
    keys = jax.random.split(jax.random.PRNGKey(0), 20_000)
    sides = jax.vmap(lambda k: ev.reset(k, ecfg)[0].sides)(keys)
    assert abs(float(sides.mean()) - 0.5) < 0.01
    margin = np.abs(2 * np.asarray(sides).sum(1) - 7)
    assert abs((margin == 1).mean() - 70 / 128) < 0.015               # 4–3 trials: 54.7%
    tgt = jax.vmap(lambda k: ev.reset(k, ecfg)[0].target)(keys)
    assert np.array_equal(np.asarray(tgt), (2 * np.asarray(sides).sum(1) > 7).astype(np.int32))


def test_single_cue_curriculum(ecfg):
    cfg = replace(ecfg, **{"task.evidence_cues": 1})
    s, _ = ev.reset(jax.random.PRNGKey(2), cfg)
    assert int(s.target) == int(s.sides[0])
    assert ev.timing(cfg).cue_period == 15


@pytest.mark.parametrize("kw", [{"task.evidence_cues": 6}, {"task.delay_ms": 1005.0}])
def test_invalid_timing_rejected(ecfg, kw):
    with pytest.raises(ValueError):
        ev.timing(replace(ecfg, **kw))


def test_rollout_smoke(ecfg):
    from esp.genome import random_genome
    from esp.rollout import lifetime
    cfg = replace(ecfg, **{"task.delay_ms": 250.0, "genome.n_hidden_max": 16,
                           "genome.init_hidden_active": 12})
    g = random_genome(jax.random.PRNGKey(0), cfg)
    f, m, _ = jax.jit(lambda k: lifetime(g, k, cfg))(jax.random.PRNGKey(1))
    assert int(m["trials_completed"]) == 20
    assert 0.0 <= float(m["accuracy"]) <= 1.0
    assert 0.0 <= float(m["frac_silent_decisions"]) <= 1.0
    resp = 1.0 - float(m["frac_silent_decisions"])
    if resp > 0:                                   # accuracy = acc_responded × responded fraction
        assert abs(float(m["accuracy"]) - float(m["acc_responded"]) * resp) < 1e-5


def test_random_mapping_flips_reward_per_lifetime():
    """Validity control: with random_mapping the rewarded action is target XOR flip,
    flip drawn once per lifetime (≈ half of lifetimes), trial stream unchanged."""
    import jax
    import numpy as np
    from esp.config import load_config
    from esp.tasks import evidence as ev
    base = load_config("configs/stage1_evidence.yaml", {"task.evidence_cues": 1})
    on = load_config("configs/stage1_evidence.yaml", {"task.evidence_cues": 1, "task.random_mapping": True})
    flips = []
    for i in range(200):
        k = jax.random.PRNGKey(i)
        s0, _ = ev.reset(k, base)
        s1, _ = ev.reset(k, on)
        assert int(s0.flip) == 0 and int(s1.target) == int(s0.target)
        assert np.array_equal(np.asarray(s0.sides), np.asarray(s1.sides))
        flips.append(int(s1.flip))
    assert 70 < sum(flips) < 130
    # the rewarded action is the flipped one
    k = next(jax.random.PRNGKey(i) for i in range(200) if flips[i] == 1)
    s, _ = ev.reset(k, on)
    tm = ev.timing(on)
    s = s._replace(t=jax.numpy.asarray(tm.go_end, jax.numpy.int32))
    act = np.zeros(on.n_actions, np.float32); act[1 - int(s.target)] = 3.0
    _, _, r, _ = ev.step(s, jax.numpy.asarray(act), on)
    assert float(r) == 1.0


def test_reversal_flips_rewarded_action_every_n_trials():
    import jax
    import jax.numpy as jnp
    import numpy as np
    from esp.config import load_config
    from esp.tasks import evidence as ev
    cfg = load_config("configs/stage1_evidence.yaml", {"task.evidence_cues": 1, "task.reversal_every": 3})
    s, _ = ev.reset(jax.random.PRNGKey(0), cfg)
    tm = ev.timing(cfg)
    for n in range(7):
        st = s._replace(t=jnp.asarray(tm.go_end, jnp.int32), n_decisions=jnp.asarray(n, jnp.int32))
        act = np.zeros(cfg.n_actions, np.float32); act[int(s.target)] = 3.0   # always "original" answer
        _, _, r, _ = ev.step(st, jnp.asarray(act), cfg)
        assert float(r) == (1.0 if (n // 3) % 2 == 0 else 0.0), n


def test_init_plastic_frac():
    import jax
    import numpy as np
    from esp.config import load_config, replace
    from esp.genome.direct import random_genome
    cfg = load_config("configs/stage2_test.yaml")
    g1 = random_genome(jax.random.PRNGKey(0), cfg)
    g5 = random_genome(jax.random.PRNGKey(0), replace(cfg, **{"genome.init_plastic_frac": 0.5}))
    assert np.asarray(g1.plastic).all()
    assert 0.45 < np.asarray(g5.plastic).mean() < 0.55
    assert np.array_equal(np.asarray(g1.edge_mask), np.asarray(g5.edge_mask))   # rest unchanged


def test_cue_slots_fixed_timing_and_last_k_active():
    """cue_slots: timing fixed at S slots, only the last k carry input, majority over
    the active cues; cue_slots=0 is the legacy layout."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from esp.config import load_config
    from esp.tasks import evidence as ev
    c1 = load_config("configs/stage1_evidence.yaml", {"task.evidence_cues": 1, "task.cue_slots": 7})
    c7 = load_config("configs/stage1_evidence.yaml", {"task.evidence_cues": 7, "task.cue_slots": 7})
    assert ev.timing(c1) == ev.timing(c7)
    tm = ev.timing(c1)
    for i in range(30):
        s, _ = ev.reset(jax.random.PRNGKey(i), c1)
        assert int(s.target) == int(s.sides[-1])           # majority of the single active cue
        on = []
        for t in range(tm.cue_period):
            o = np.asarray(ev._obs(s._replace(t=jnp.asarray(t, jnp.int32)), tm, c1))
            on.append(o[0] + o[1])
        on = np.array(on)
        assert on[: 6 * (tm.cue + tm.gap)].sum() == 0 and on.sum() == tm.cue


def test_cue_schedule_changes_k_per_trial():
    import jax
    import jax.numpy as jnp
    from esp.config import load_config
    from esp.tasks import evidence as ev
    c = load_config("configs/stage1_evidence.yaml", {"task.evidence_cues": 7, "task.cue_slots": 7,
                                                      "task.cue_schedule": [[0, 1], [2, 3], [4, 7]]})
    s, _ = ev.reset(jax.random.PRNGKey(0), c)
    tm = ev.timing(c)
    ks = [int(s.n_active)]
    for _ in range(5 * tm.trial):
        s, _, _, _ = ev.step(s, jnp.zeros(c.n_actions), c)
        if int(s.t) == 0:
            ks.append(int(s.n_active))
    assert ks[:6] == [1, 1, 3, 3, 7, 7]


def test_cue_schedule_validation():
    import pytest
    from esp.config import load_config
    with pytest.raises(ValueError):
        load_config("configs/stage1_evidence.yaml", {"task.cue_schedule": [[0, 1], [5, 3]]})   # slots < 3
    with pytest.raises(ValueError):
        load_config("configs/stage1_evidence.yaml", {"task.cue_slots": 7, "task.cue_schedule": [[0, 2]]})
    with pytest.raises(ValueError):
        load_config("configs/stage1_evidence.yaml", {"task.cue_slots": 7, "evo.task_stages": [[5, 1]]})

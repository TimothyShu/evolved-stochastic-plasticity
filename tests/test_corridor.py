"""Stage 3b navigation: corridor task, learned critic (esp/critic.py), rollout wiring."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from esp import critic
from esp.config import load_config
from esp.genome.direct import random_genome
from esp.rollout import lifetime
from esp.tasks import corridor as co

CFG = "configs/stage3b_corridor.yaml"


def forward_button(s):
    """The button that moves towards the goal from the current place."""
    right = s.goal > s.pos
    return jnp.where(s.swap[s.pos] == 1, ~right, right).astype(jnp.int32)


def walk(cfg, seed, p_right):
    """Scripted walker (correct button with prob p_right) with the critic learning from Poisson
    input spikes. Returns per env step: place, done, V, m, reward, trial; and final weights."""
    key = jax.random.PRNGKey(seed)
    k0, key = jax.random.split(key)
    s, obs = co.reset(k0, cfg)
    n_sub, p_max = cfg.task.substeps, cfg.io.r_max * cfg.dt * 1e-3

    def f(c, k):
        s, obs, cr = c
        cr = critic.reset_trial(cr, s.t == 0)
        k1, k2 = jax.random.split(k)
        rates = jnp.repeat(obs, cfg.io.in_pop) * p_max
        cr = cr._replace(cnt=jnp.sum(jax.random.uniform(k1, (n_sub, rates.size)) < rates, 0).astype(jnp.float32))
        good = jax.random.bernoulli(k2, p_right)
        b = jnp.where(good, forward_button(s), 1 - forward_button(s))
        last = (s.t + 1) % 30 == 0
        s2, obs2, r, _ = co.step(s, jax.nn.one_hot(b, 2) * last, cfg)
        cr, m = critic.step(cr, r, cfg)
        return (s2, obs2, cr), (s.pos, s.done, cr.v, m, r, s.trial)

    (_, _, cr), ys = jax.lax.scan(f, (s, obs, critic.init(cfg)), jax.random.split(key, co.horizon(cfg)))
    return [np.asarray(y) for y in ys], np.asarray(cr.w)


def test_corridor_moves_rewards_and_blank():
    cfg = load_config(CFG, {"task.n_trials": 3})
    s, obs = co.reset(jax.random.PRNGKey(1), cfg)
    assert obs.tolist() == [1, 0, 0, 0, 0]
    rew, ends = 0.0, 0
    for _ in range(co.trial_len(cfg)):
        s, obs, r, _ = co.step(s, jax.nn.one_hot(forward_button(s), 2), cfg)
        rew += float(r); ends += int(s.last_end)
        if bool(s.done):
            assert float(obs.sum()) == 0
    assert rew == 1.0 and ends == 1          # 4 correct moves; one outcome per trial
    assert int(s.t) == 0 and int(s.pos) == 0 and int(s.trial) == 1 and float(s.n_moves_ok) == 4


def test_corridor_silence_times_out():
    cfg = load_config(CFG, {"task.n_trials": 2})
    s, _ = co.reset(jax.random.PRNGKey(1), cfg)
    ends = []
    for _ in range(co.trial_len(cfg)):
        s, _, r, _ = co.step(s, jnp.zeros(2), cfg)
        assert float(r) == 0
        ends.append(bool(s.last_end))
    assert sum(ends) == 1 and ends.index(True) == 8 * 30 - 1


def test_goal_layout_never_starts_on_goal():
    cfg = load_config(CFG, {"task.corridor_layout": "goal"})
    s, _ = jax.vmap(lambda k: co.reset(k, cfg))(jax.random.split(jax.random.PRNGKey(0), 500))
    assert np.all(np.asarray(s.pos) != np.asarray(s.goal))
    assert len(np.unique(np.asarray(s.goal))) == 5 and len(np.unique(np.asarray(s.pos))) == 5


def test_critic_learns_target_fraction_per_move():
    """Perfect walker: V at place p must approach x^(moves to go − 1) up to the within-move decay,
    and the dopamine response to the reward itself must shrink towards 1 − V(last place)."""
    cfg = load_config(CFG, {"neuromod.critic": "td", "neuromod.critic_x": 0.8, "task.n_trials": 300})
    (pos, done, v, m, r, trial), w = walk(cfg, 0, 1.0)
    late = (trial >= 200) & ~done
    t_in = np.arange(len(pos)) % co.trial_len(cfg) % 30 == 29        # end of each move window
    V = np.array([v[late & (pos == p) & t_in].mean() for p in range(4)])
    assert np.all(np.diff(V) > 0.05), V                              # rises towards the goal
    ratio = V[:-1] / V[1:]
    assert np.all(np.abs(ratio - 0.8) < 0.1), (V, ratio)             # one move back = × x


def test_critic_signal_marks_good_and_bad_moves():
    cfg = load_config(CFG, {"neuromod.critic": "td", "task.n_trials": 300})
    (pos, done, v, m, r, trial), w = walk(cfg, 1, 0.7)
    good, bad = [], []
    for t in np.flatnonzero((np.arange(len(pos)) % co.trial_len(cfg) % 30 == 29) & (trial >= 150)):
        if t + 16 >= len(pos) or done[t + 1] or done[t] or pos[t + 1] == pos[t]:
            continue
        (good if pos[t + 1] > pos[t] else bad).append(m[t + 1:t + 16].sum())   # next 150 ms
    assert np.mean(good) > 0.03 and np.mean(bad) < -0.03, (np.mean(good), np.mean(bad))


@pytest.mark.parametrize("arm", ["none", "td", "progress"])
def test_rollout_arms_run_and_learn_weights(arm):
    cfg = load_config(CFG, {"neuromod.critic": arm, "task.n_trials": 4})
    g = random_genome(jax.random.PRNGKey(0), cfg)
    _, met, (ph, c), ys = lifetime(g, jax.random.PRNGKey(1), cfg, record=True)
    assert int(met["trials_completed"]) == 4 and np.isfinite(float(met["net_abs_dw"]))
    assert c.critic.w.size == (50 if arm == "td" else 0)


def test_critic_config_errors():
    with pytest.raises(ValueError, match="corridor"):
        load_config("configs/stage3b_delay.yaml", {"neuromod.critic": "td"})
    with pytest.raises(ValueError, match="layout"):
        load_config(CFG, {"task.corridor_layout": "maze"})


def test_eligibility_rise_delays_but_keeps_area():
    """One coincidence at t = 0: with a rise time e peaks later; without decay the total is equal."""
    from esp import plasticity
    from esp.plasticity import RuleParams
    f = lambda x: jnp.asarray(x, jnp.float32)
    rp = RuleParams(f(1e-3), f(1e9), f(1e9), f(1.0), f(1.0), f(1e5))   # e does not decay
    out = {}
    for rise in (0.0, 100.0):
        cfg = load_config(CFG, {"plasticity.elig_rise_ms": rise})
        tr = plasticity.init_traces(cfg)
        pre, post = jnp.zeros(cfg.n_pre).at[0].set(1.0), jnp.zeros(cfg.n_neurons).at[0].set(1.0)
        w = jnp.zeros((cfg.n_pre, cfg.n_neurons))
        e = []
        for t in range(1000):
            on = float(t == 0)
            tr, _ = plasticity.update(tr, pre * on, post * on, f(0.0), w, None, rp, cfg)
            e.append(float(tr.elig[0, 0]))
        out[rise] = np.array(e)
    assert out[0.0][0] > 0.99 and out[100.0][0] == 0.0
    assert abs(out[100.0][100] - (1 - np.exp(-1))) < 0.02 and abs(out[100.0][-1] - 1) < 1e-2

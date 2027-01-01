#!/usr/bin/env python3
"""
credit_overlap.py — does δ credit the move that caused it, or the burst at the new place?

Random networks with synaptic learning OFF (η = 0) while the critic learns. From the recorded
output spikes the post factor of the covariance rule is rebuilt offline (z − ⟨z⟩, then the
eligibility decay τ_elig, optionally with a rise time) and multiplied by each arm's δ:

  common   Σ_t δ·E summed over BOTH output pools, per trial: pushes all outputs regardless of
           which button was pressed. Should be near 0.
  credit   per move, Σ δ·(E_pressed − E_other) until the next decision, for good and bad moves:
           should be > 0 for good moves and < 0 for bad ones. d' is their separation.
"""
import argparse
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from esp.config import load_config  # noqa: E402
from esp.genome.direct import random_genome  # noqa: E402
from esp.plasticity import RuleParams  # noqa: E402
from esp.rollout import lifetime  # noqa: E402
from esp.tasks import corridor as co  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--config", default=str(ROOT / "configs/stage3b_corridor.yaml"))
p.add_argument("--set", action="append", default=[])
p.add_argument("--nets", type=int, default=16)
p.add_argument("--trials", type=int, default=100)
p.add_argument("--tau-elig", type=float, default=200.0)
p.add_argument("--tau-posts", default="200,2000", help="time constants (ms) of the running mean ⟨z⟩")
p.add_argument("--carry-mean", default="0,1", help="1 = ⟨z⟩ carries over between trials instead of resetting")
p.add_argument("--rises", default="0,50,100,200", help="eligibility rise times (ms) to compare")
a = p.parse_args()
import yaml  # noqa: E402
ov = {kv.split("=", 1)[0]: yaml.safe_load(kv.split("=", 1)[1]) for kv in a.set}
cfg = load_config(a.config, {"neuromod.critic": "td", **ov, "task.n_trials": a.trials})
f32 = lambda x: jnp.asarray(x, jnp.float32)
rp = RuleParams(tau_pre=f32(20.0), tau_post=f32(200.0), tau_elig=f32(200.0), eta=f32(0.0),
                a_minus=f32(1.0), tau_prior=f32(1e5))
kg, kl = jax.random.split(jax.random.PRNGKey(0))
G = jax.vmap(lambda k: random_genome(k, cfg))(jax.random.split(kg, a.nets))
ys = jax.jit(jax.vmap(lambda g, k: lifetime(g, k, cfg, record="full", rp=rp)[3]))(G, jax.random.split(kl, a.nets))
nO, H = cfg.genome.n_out, cfg.genome.n_hidden_max
Z = np.asarray(ys["spike_counts"])[:, :, H:].astype(float)
Z = Z.reshape(a.nets, -1, 2, nO // 2).mean(-1)                      # [net, t, pool] mean per neuron
start, env = np.asarray(ys["start"]), ys["env"]
dec, prog, end, ok = (np.asarray(getattr(env, k)) for k in ("last_move", "last_progress", "last_end", "last_ok"))
T, E_MS = co.trial_len(cfg), cfg.dt * cfg.task.substeps
rbar = np.zeros(a.nets); R = np.zeros_like(prog); P = np.zeros_like(prog); pbar = np.zeros(a.nets)
for t in range(Z.shape[1]):                                        # event δ with running means
    R[:, t] = np.where(end[:, t], ok[:, t] - rbar, 0); rbar = np.where(end[:, t], .905 * rbar + .095 * ok[:, t], rbar)
    P[:, t] = np.where(dec[:, t], prog[:, t] - pbar, 0); pbar = np.where(dec[:, t], .905 * pbar + .095 * prog[:, t], pbar)
D = {"reward": R, "critic": np.asarray(ys["m"]), "progress": P}
mv = int(cfg.task.move_ms / E_MS)
pressed = np.zeros_like(prog)
cs = np.zeros((a.nets, 2))
for t in range(Z.shape[1]):
    cs = np.where(start[:, t][:, None], 0, cs) + Z[:, t]
    pressed[:, t] = np.where(dec[:, t], np.sign(cs[:, 1] - cs[:, 0]), 0)
    cs = np.where(dec[:, t][:, None], 0, cs)
print(f"{' '.join(a.set)}  nets {a.nets} trials {a.trials}  moves: closer {np.mean(prog[dec] > 0):.2f}  "
      f"further {np.mean(prog[dec] < 0):.2f}  stay {np.mean(prog[dec] == 0):.2f} (no press {np.mean(pressed[dec] == 0):.2f})")
print(f"{'tpost':>5} {'carry':>5} {'rise':>5} {'arm':>9} | {'common':>8} | {'good':>8} {'bad':>8} {'d prime':>7}")
half = Z.shape[1] // 2
from itertools import product  # noqa: E402
grid = product(*([float(x) for x in s.split(",")] for s in (a.tau_posts, a.carry_mean, a.rises)))
for tau_post, carry, rise in grid:
    am, ae = np.exp(-E_MS / tau_post), np.exp(-E_MS / a.tau_elig)
    ar = np.exp(-E_MS / rise) if rise > 0 else 0.0
    mu = np.zeros((a.nets, 2)); e1 = np.zeros((a.nets, 2)); e2 = np.zeros((a.nets, 2)); Es = np.zeros_like(Z)
    for t in range(Z.shape[1]):
        s = start[:, t][:, None]
        e1, e2 = np.where(s, 0, e1), np.where(s, 0, e2)
        if not carry: mu = np.where(s, 0, mu)
        e2 = ae * e2 + ((1 - ar) * e1 if rise > 0 else 0)
        dev = Z[:, t] - mu; mu = am * mu + (1 - am) * Z[:, t]
        if rise > 0: e1 = ar * e1 + dev
        else: e2 = e2 + dev
        Es[:, t] = e2
    # δ set at the end of step t acts during step t + 1
    for arm, m in D.items():
        g = m[:, :-1, None] * Es[:, 1:]
        com = g[:, half:].sum((1, 2)) / (a.trials / 2)
        good, bad = [], []
        for n in range(a.nets):
            for t in np.flatnonzero(dec[n]):
                if t < half or pressed[n, t] == 0: continue
                w = g[n, t:t + mv]
                c = pressed[n, t] * (w[:, 1] - w[:, 0]).sum()
                (good if prog[n, t] > 0 else bad).append(c)
        good, bad = np.array(good), np.array(bad)
        dp = (good.mean() - bad.mean()) / np.sqrt((good.var() + bad.var()) / 2)
        print(f"{tau_post:5.0f} {carry:5.0f} {rise:5.0f} {arm:>9} | {com.mean():+8.3f} | {good.mean():+8.3f} {bad.mean():+8.3f} {dp:7.2f}")

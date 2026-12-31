#!/usr/bin/env python3
"""
critic_offline.py — could a critic teach this network? (learning off, recorded spikes)

Candidate rule: value synapses are credited by closeness to reward and driven to a target,

    e_i(t) = exp(−dt/τ_v)·e_i + spikes_i          closeness-to-reward trace (τ_v)
    V(t)   = Σ_i w_i e_i(t)                        predicted reward
    at the outcome:  w_i += μ · (x·R − V) · e_i / Σe²   target = fraction x of the reward

It updates at every outcome, rewarded or not (an upper bound: a real critic must detect the
omission). Signed, graded weights; a random or an evolved genome supplies the activity.
Reports, for the second half of the trials: network activity per trial phase, how well V at the
outcome separates rewarded from unrewarded trials (d′), and how much V rises AT the decision on
good minus bad trials (d′) — the signal dopamine needs to bridge a delay.

    python scripts/diag/critic_offline.py --genome-run <dir with config.yaml, best_genome.npz>
"""
import argparse, sys
from pathlib import Path
import jax, jax.numpy as jnp, numpy as np, yaml
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from esp.config import load_config  # noqa: E402
from esp.genome.direct import random_genome  # noqa: E402
from esp.infra.logger import load_genome  # noqa: E402
from esp.rollout import lifetime  # noqa: E402
from esp.tasks import evidence as ev  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--genome-run", default="")
p.add_argument("--config", default=str(ROOT / "configs/stage3b_delay.yaml"))
p.add_argument("--set", action="append", default=[])
p.add_argument("--lifetimes", type=int, default=16)
p.add_argument("--trials", type=int, default=200)
p.add_argument("--learn", action="store_true", help="keep the genome's plasticity on while recording")
p.add_argument("--x", type=float, default=0.9)
p.add_argument("--plant", type=float, default=0.0,
               help="positive control: add one neuron that fires this many spikes in the last 50 ms before "
                    "the decision on correct trials only (Poisson); the test must then report d' >> 0")
a = p.parse_args()
ov = {"task.n_trials": a.trials}
ov.update({kv.split("=", 1)[0]: yaml.safe_load(kv.split("=", 1)[1]) for kv in a.set})
rd_ = Path(a.genome_run) if a.genome_run else None
cfg = load_config(rd_ / "config.yaml" if rd_ else a.config, ov)
G = load_genome(rd_ / "best_genome.npz") if rd_ else None
tm = ev.timing(cfg); T, p0, rd = tm.trial, tm.go_end + 1, ev.reward_delay_steps(cfg)
NN, NT = a.lifetimes, a.trials


def one(k):
    ka, kb = jax.random.split(k)
    g = random_genome(ka, cfg) if G is None else G
    if not a.learn:
        g = g._replace(plastic=jnp.zeros_like(g.plastic))
    _, m, _, ys = lifetime(g, kb, cfg, record="full")
    return ys["spike_counts"].astype(jnp.float32), m["outcomes"]


S, O = [np.asarray(x) for x in jax.jit(jax.vmap(one))(jax.random.split(jax.random.PRNGKey(0), NN))]
O = O > 0.5
S = S[:, :NT * T].reshape(NN, NT, T, -1)
if a.plant > 0:
    rng = np.random.default_rng(0)
    extra = np.zeros(S.shape[:3] + (1,), S.dtype)
    extra[:, :, p0 - 5:p0, 0] = rng.poisson(a.plant / 5, (NN, NT, 5)) * O[:, :, None]
    S = np.concatenate([S, extra], 3)
hz = S.mean((0, 1, 3)) * 1000 / (cfg.dt * cfg.task.substeps)
print(f"accuracy {O.mean():.2f}  reward delay {rd * 10} ms")
print("Hz: " + "  ".join(f"{n} {hz[s].mean():.2f}" for n, s in [
    ("cue", slice(0, tm.cue_period)), ("delay", slice(tm.cue_period, tm.go_start)), ("GO", slice(tm.go_start, p0)),
    ("0-200 ms after", slice(p0, p0 + 20)), ("200 ms - end", slice(p0 + 20, T))]))
half = NT // 2


def dprime(x, i):
    g, b = x[O[i, half:]], x[~O[i, half:]]
    if min(len(g), len(b)) < 5:
        return np.nan
    return (g.mean() - b.mean()) / (np.sqrt((g.var() + b.var()) / 2) + 1e-9)


print(f"{'tau_v':>6} {'mu':>5} | d' at outcome | d' of V rise at decision   (nan-mean over lifetimes; >0 = useful)")
for tv in (200.0, 1000.0, 3000.0):
    lam = np.exp(-cfg.dt * cfg.task.substeps / tv)
    for mu in (0.03, 0.1, 0.3):
        dout, ddec = [], []
        for i in range(NN):
            w = np.zeros(S.shape[3]); e = np.zeros_like(w); vo, vd = [], []
            for n in range(NT):
                e[:] = 0.0                                   # neurons and traces start each trial fresh
                for t in range(p0 + max(rd, 1)):
                    if t == tm.go_start: e0 = e.copy()
                    e = lam * e + S[i, n, t]
                    if t == p0 - 1: e1 = e.copy()
                vo.append(w @ e); vd.append(w @ (e1 - e0))
                w += mu * (a.x * O[i, n] - w @ e) * e / (e @ e + 1e-6)
            dout.append(dprime(np.array(vo)[half:], i)); ddec.append(dprime(np.array(vd)[half:], i))
        print(f"{tv:6.0f} {mu:5.2f} | {np.nanmean(dout):13.2f} | {np.nanmean(ddec):8.2f}", flush=True)

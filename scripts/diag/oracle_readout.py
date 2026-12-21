#!/usr/bin/env python3
"""
oracle_readout.py — Can the OUTPUT STAGE express a good policy at all?

Identity rule (no learning). Per network: record hidden GO-window counts, fit a
logistic decoder of the target on the first half of trials, then hand-set the
hidden → output weights to that decoder's pattern (Dale-sign aware, bias removed,
inhibitory rows × i_gain so E and I readout input cancel on average) and replay the
SAME lifetime (same hidden activity — outputs don't feed back into hidden). Accuracy is
scored on the held-out second half. Compare with the decoder's own held-out accuracy:
the gap is what the spiking output stage loses.

    python scripts/diag/oracle_readout.py --set io.out_pool=16 --set genome.n_out=32 ...
"""
import argparse, sys, warnings
from pathlib import Path

import jax, jax.numpy as jnp, numpy as np
import yaml
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sklearn.linear_model import LogisticRegressionCV  # noqa: E402
from esp.config import load_config  # noqa: E402
from esp.genome import designed as dsg  # noqa: E402
from esp.genome.direct import N_RULE_PARAMS  # noqa: E402
from esp.rollout import lifetime  # noqa: E402
from esp.tasks import evidence as ev  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--config", default=str(ROOT / "configs/stage1_evidence.yaml"))
p.add_argument("--set", action="append", default=[])
p.add_argument("--delay", type=float, default=250.0)
p.add_argument("--cues", type=int, default=1)
p.add_argument("--trials", type=int, default=300)
p.add_argument("--nets", type=int, default=6)
p.add_argument("--B", default="0.01,0.03,0.1,0.3")
p.add_argument("--i-gain", default="auto",
               help="gain on inhibitory readout rows, or 'auto': per network, balance the mean "
                    "E and I readout drive on the recorded rates (the fixed 4 assumes 80/20 E/I)")
p.add_argument("--genome-run", default=None,
               help="use this run's evolved best genome (and its config.yaml unless --config set)")
p.add_argument("--mask", default="dense", choices=["dense", "edges"],
               help="genome-run: oracle readout on all hidden→output pairs, or only existing edges")
a = p.parse_args()
GEN = None
if a.genome_run:
    from esp.infra.logger import load_genome
    if a.config == str(ROOT / "configs/stage1_evidence.yaml"):
        a.config = str(Path(a.genome_run) / "config.yaml")
ov = {"plasticity.rule": "identity", "task.evidence_cues": a.cues, "task.delay_ms": a.delay,
      "task.n_trials": a.trials, "genome.design_readout_only": True}
ov.update({kv.split("=", 1)[0]: yaml.safe_load(kv.split("=", 1)[1]) for kv in a.set})
if a.genome_run:
    ov.pop("genome.design_readout_only", None)
cfg = load_config(a.config, ov)
if a.genome_run:
    GEN = load_genome(Path(a.genome_run) / "best_genome.npz")
H, NA, P = cfg.genome.n_hidden_max, cfg.n_actions, cfg.io.out_pool
tm = ev.timing(cfg); T = tm.trial
keys = jax.random.split(jax.random.PRNGKey(0), a.nets)
rule0 = jnp.zeros(N_RULE_PARAMS)


def run(key, R):
    kg, kl = jax.random.split(key)
    g = GEN if GEN is not None else dsg.build_genome(kg, cfg, rule=rule0)
    if R is not None and GEN is not None and a.mask == "edges":
        from esp.genome.direct import connected
        R = R * connected(GEN, cfg)[cfg.n_in:cfg.n_in + H, H:]
    _, m, _, ys = lifetime(g, kl, cfg, record="full", readout_w=R)
    return ys["spike_counts"], ys["env"].target, m["outcomes"], g.inhib[:H]


f = jax.jit(jax.vmap(run))
sc, tg, oc, inh = [np.asarray(x) for x in f(keys, None)] if False else [None] * 4
# birth readout: run without override
f0 = jax.jit(jax.vmap(lambda k: run(k, None)))
sc, tg, oc, inh = [np.asarray(x) for x in f0(keys)]
n = sc.shape[1] // T; half = n // 2
go = slice(tm.go_start, tm.go_start + tm.go)
go_s = tm.go * cfg.dt * cfg.task.substeps * 1e-3


def stats(sc_, oc_):
    c = sc_[:, :n * T].reshape(a.nets, n, T, -1)[:, :, go].sum(2).astype(float)
    pooled = c[..., H:].reshape(a.nets, n, NA, P).sum(-1)
    tie = (pooled[..., 0] == pooled[..., 1])
    rate = c[..., H:].mean() / go_s
    bias = np.abs((pooled[..., 0] > pooled[..., 1]).mean(1) - (pooled[..., 1] > pooled[..., 0]).mean(1))
    return c, rate, tie.mean(), np.median(bias), oc_[:, half:].mean()


c, rate, tie, bias, acc = stats(sc, oc)
print(f"birth readout: output rate {rate:.1f} Hz/neuron  ties {tie:.2f}  side bias {bias:.2f}  acc {acc:.2f}")
sign = np.where(inh, -1.0, 1.0)
s0, dec, mus = [], [], []
for i in range(a.nets):
    h = c[i, :, :H]; y = (tg[i, :n * T].reshape(n, T)[:, tm.go_start] == 0)
    clf = LogisticRegressionCV(Cs=8, cv=4, max_iter=3000).fit(h[:half], y[:half])
    dec.append(clf.score(h[half:], y[half:]))
    b, mu = clf.coef_[0], h[:half].mean(0)
    mus.append(mu)
    s = b - (b @ mu / (mu @ mu)) * mu
    s0.append(s / np.abs(s).max())
s0 = np.array(s0)
print(f"decoder held-out acc {np.mean(dec):.2f}  (upper bound for the output stage)")
for B in [float(x) for x in a.B.split(",")]:
    if a.i_gain == "auto":   # balance Σ_E g_E μ = Σ_I g_I μ per network, min gain 1 (keeps w ≥ 0)
        mu_ = np.array(mus)
        sE = np.where(sign > 0, mu_, 0).sum(1, keepdims=True)
        sI = np.where(sign < 0, mu_, 0).sum(1, keepdims=True)
        gE = np.maximum(sI / np.maximum(sE, 1e-9), 1.0)
        gI = np.maximum(sE / np.maximum(sI, 1e-9), 1.0)
        g = np.where(sign < 0, gI, gE)
    else:
        g = np.where(sign < 0, float(a.i_gain), 1.0)
    # signed weight sign·w: common part B/2·sign·g (cancels E vs I on average), differential
    # part ±B/2·s0 (the decoder direction, NOT scaled by g). w ≥ 0 since g ≥ 1 ≥ |s0|.
    w = np.stack([B / 2 * (g + sign * s0), B / 2 * (g - sign * s0)], -1)   # [nets, H, 2]
    R = np.repeat(w, P, axis=-1)                                                    # same pattern per pool
    sc2, _, oc2, _ = [np.asarray(x) for x in f(keys, jnp.asarray(R, jnp.float32))]
    c2, rate2, tie2, _, acc2 = stats(sc2, oc2)
    pooled = c2[..., H:].reshape(a.nets, n, NA, P).sum(-1)
    d = pooled[..., 0] - pooled[..., 1]
    y = np.stack([tg[i, :n * T].reshape(n, T)[:, tm.go_start] == 0 for i in range(a.nets)])
    sh = np.einsum("knh,kh->kn", c2[..., :H], s0)
    corr = np.mean([np.corrcoef(d[i], sh[i])[0, 1] for i in range(a.nets)])
    # same pooled difference, best threshold chosen on the first half (i.e. with a bias term)
    accb = []
    for i in range(a.nets):
        ths = np.unique(d[i, :half]); best = max(ths, key=lambda t: np.mean((d[i, :half] > t) == y[i, :half]))
        accb.append(np.mean((d[i, half:] > best) == y[i, half:]))
    print(f"  oracle B {B:5.3f}: acc {acc2:.2f}  ties {tie2:.2f}  rate {rate2:.1f} Hz  "
          f"corr(pool diff, s.h) {corr:+.2f}  acc with fitted bias {np.mean(accb):.2f}  "
          f"mean diff/sd {np.mean(d.mean(1)/d.std(1)):+.2f}")

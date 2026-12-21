#!/usr/bin/env python3
"""
decode_evolved.py — Is the accumulated evidence PRESENT in an evolved network?

Separates "the network doesn't represent the count" (structure/substrate limit) from
"it represents it but the rule can't learn to read it" (learning limit).

For an evolved genome (best_genome.npz, or --from-state), N lifetimes with plasticity
OFF (identity: the inherited/birth network) and ON (as evolved). Per lifetime, a
cross-validated logistic decoder of the majority side from hidden-neuron spike counts
in a window; accuracy reported overall and on the hardest trials (margin 1, e.g. 2–1).
Compare with the network's own behaviour on the same trials.

    python scripts/diag/decode_evolved.py <run_dir> --set task.evidence_cues=3 [--from-state NPZ]
"""
import argparse, sys, warnings
from pathlib import Path

import jax, jax.numpy as jnp, numpy as np, yaml
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from sklearn.linear_model import LogisticRegressionCV  # noqa: E402
from sklearn.model_selection import cross_val_predict  # noqa: E402
from esp.config import load_config, replace  # noqa: E402
from esp.infra.logger import load_genome, load_training_state  # noqa: E402
from esp.rollout import lifetime  # noqa: E402
from esp.tasks import evidence as ev  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("run_dir")
p.add_argument("--set", action="append", default=[])
p.add_argument("--from-state", default=None)
p.add_argument("--lifetimes", type=int, default=8)
p.add_argument("--trials", type=int, default=400)
p.add_argument("--seed", type=int, default=0xDEC)
a = p.parse_args()
rd = Path(a.run_dir)
cfg = load_config(rd / "config.yaml")
ov = {kv.split("=", 1)[0]: yaml.safe_load(kv.split("=", 1)[1]) for kv in a.set}
ov["task.n_trials"] = a.trials
ov["task.reversal_every"] = 0
cfg = replace(cfg, **ov)
if a.from_state:
    pop, fit, *_ = load_training_state(a.from_state, cfg)
    b = int(jnp.argmax(fit)); g = jax.tree_util.tree_map(lambda x: x[b], pop)
else:
    g = load_genome(rd / "best_genome.npz")
H = cfg.genome.n_hidden_max
tm = ev.timing(cfg); T = tm.trial; S = ev.n_slots(cfg)
k150 = max(1, int(round(150 / (cfg.dt * cfg.task.substeps))))
windows = {"after_cues": (tm.cue_period, tm.cue_period + k150),
           "late_delay": (tm.go_start - k150, tm.go_start),
           "go": (tm.go_start, tm.go_start + tm.go)}


def run(c):
    def one(k):
        _, m, _, ys = lifetime(g, k, c, record="full")
        e = ys["env"]
        return ys["spike_counts"], e.sides, e.target, e.n_active, e.last_end, e.last_correct
    keys = jax.random.split(jax.random.PRNGKey(a.seed), a.lifetimes)
    return [np.asarray(x) for x in jax.jit(jax.vmap(one))(keys)]


print(f"cues {cfg.task.evidence_cues} (slots {S}), {a.lifetimes} lifetimes x {a.trials} trials; "
      f"decoder = 5-fold CV logistic on hidden counts, per lifetime")
for label, c in [("plasticity OFF (birth network)", replace(cfg, **{"plasticity.rule": "identity"})),
                 ("plasticity ON (as evolved)", cfg)]:
    sc, sides, tgt, nact, end, corr = run(c)
    n = sc.shape[1] // T
    res = {w: [[], []] for w in windows}
    beh = [[], []]
    for i in range(a.lifetimes):
        cnt = sc[i, :n * T].reshape(n, T, -1).astype(np.float32)
        at = tm.go_start
        y = tgt[i, :n * T].reshape(n, T)[:, at]
        sd = sides[i, :n * T].reshape(n, T, -1)[:, at]
        k = nact[i, :n * T].reshape(n, T)[:, at]
        act = np.arange(S)[None, :] >= S - k[:, None]
        margin = np.abs(2 * (sd * act).sum(1) - k)
        hard = margin == 1
        trial_corr = corr[i][end[i].astype(bool)][:n]
        beh[0].append(trial_corr.mean()); beh[1].append(trial_corr[hard[:len(trial_corr)]].mean())
        for w, (lo, hi) in windows.items():
            X = cnt[:, lo:hi, :H].sum(1)
            if len(np.unique(y)) < 2 or X.std() == 0:
                continue
            pred = cross_val_predict(LogisticRegressionCV(Cs=6, cv=4, max_iter=3000), X, y, cv=5)
            res[w][0].append(np.mean(pred == y)); res[w][1].append(np.mean((pred == y)[hard]))
    print(f"\n{label}:  behaviour acc {np.mean(beh[0]):.3f} (margin-1 {np.mean(beh[1]):.3f})")
    for w, (allv, hardv) in res.items():
        if allv:
            print(f"  decode from {w:11s}: all {np.mean(allv):.3f}  margin-1 {np.mean(hardv):.3f}")

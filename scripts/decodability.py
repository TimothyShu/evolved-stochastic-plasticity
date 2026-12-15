#!/usr/bin/env python3
"""
decodability.py — Is the trial's answer present in the network at all? (Stage 1 diagnostic)

No learning (identity rule): weights stay at birth values. For each delay and each
network sample, record per-neuron spike counts and fit a cross-validated linear
(logistic, L2) decoder of the majority side from the hidden population's counts in:
    cue_end   the 150 ms right after the last cue
    late      the last 150 ms of the delay
    go        the GO window — what the outputs see when the decision is made
This is an upper bound for any readout rule on the fixed network: a plastic readout
cannot beat the best linear decoder of its own input. If `go` is near 0.5, the problem
is memory in the substrate, not the learning rule.

Also: `last_cue` — the same decoder predicting the LAST cue's side from the
cue_end window (sanity check that cues reach the network at all).

    python scripts/decodability.py --delays 250,1000,4000 --nets 8 --trials 400
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import jax
import numpy as np
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from esp.config import load_config  # noqa: E402
from esp.genome import designed as dsg  # noqa: E402
from esp.genome.direct import N_RULE_PARAMS  # noqa: E402
from esp.rollout import lifetime  # noqa: E402
from esp.tasks import evidence as ev  # noqa: E402

import jax.numpy as jnp  # noqa: E402


def run(cfg, n_nets, seed):
    def one(k):
        kg, kl = jax.random.split(k)
        g = dsg.build_genome(kg, cfg, rule=jnp.zeros(N_RULE_PARAMS))
        _, _, _, ys = lifetime(g, kl, cfg, record="full")
        return ys["spike_counts"], ys["env"].target, ys["env"].sides
    keys = jax.random.split(jax.random.PRNGKey(seed), n_nets)
    return [np.asarray(x) for x in jax.jit(jax.vmap(one))(keys)]


def decode_acc(X, y):
    if len(np.unique(y)) < 2:
        return float("nan")
    clf = make_pipeline(StandardScaler(), LogisticRegressionCV(Cs=8, cv=4, max_iter=2000))
    return float(np.mean(cross_val_score(clf, X, y, cv=5)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/stage1_evidence.yaml")
    p.add_argument("--delays", default="250,1000,4000")
    p.add_argument("--nets", type=int, default=8)
    p.add_argument("--trials", type=int, default=400)
    p.add_argument("--cues", type=int, default=7)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    a = p.parse_args()
    import yaml
    extra = {kv.split("=", 1)[0]: yaml.safe_load(kv.split("=", 1)[1]) for kv in a.set}
    H = None
    print(f"{'delay':>6} {'cues':>4} | {'last_cue':>8} {'cue_end':>8} {'late':>8} {'go':>8} "
          f"| {'go_out':>7} {'rate_go':>8}")
    for d in [float(x) for x in a.delays.split(",")]:
        cfg = load_config(a.config, {"plasticity.rule": "identity", "task.delay_ms": d,
                                     "task.n_trials": a.trials, "task.evidence_cues": a.cues, **extra})
        H = cfg.genome.n_hidden_max
        tm = ev.timing(cfg)
        counts, target, sides = run(cfg, a.nets, a.seed)
        T = tm.trial
        n_tr = counts.shape[1] // T
        win = lambda lo, n: (lo, lo + n)
        k150 = max(1, int(round(150 / (cfg.dt * cfg.task.substeps))))
        windows = {"cue_end": win(tm.cue_period, k150), "late": win(tm.go_start - k150, k150),
                   "go": win(tm.go_start, tm.go)}
        res = {k: [] for k in ("last_cue", *windows, "go_out")}
        rate = []
        for n in range(a.nets):
            c = counts[n, : n_tr * T].reshape(n_tr, T, -1).astype(np.float32)
            y = target[n, : n_tr * T].reshape(n_tr, T)[:, tm.go_start]
            last = sides[n, : n_tr * T].reshape(n_tr, T, -1)[:, tm.go_start, -1]
            feats = {k: c[:, lo:hi, :H].sum(1) for k, (lo, hi) in windows.items()}
            res["last_cue"].append(decode_acc(feats["cue_end"], last))
            for k in windows:
                res[k].append(decode_acc(feats[k], y))
            go_out = c[:, tm.go_start:tm.go_start + tm.go, H:].sum(1)
            res["go_out"].append(decode_acc(go_out, y))
            rate.append(feats["go"].mean() / (tm.go * cfg.dt * cfg.task.substeps * 1e-3))
        m = {k: np.nanmean(v) for k, v in res.items()}
        print(f"{d:6.0f} {a.cues:4d} | {m['last_cue']:8.3f} {m['cue_end']:8.3f} {m['late']:8.3f} "
              f"{m['go']:8.3f} | {m['go_out']:7.3f} {np.mean(rate):7.1f}Hz", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
calibrate_design.py — W4 / D4c: pick the designed topology's per-pathway weight scales.

Identity rule (no learning), evidence task. For each grid point (scale_in,
scale_rec, scale_out, scale_go), over --lifetimes independent network samples:

    delay_hz      hidden-pool rate during the delay (noise input only)  — target ~10 Hz
    cue_hz        hidden-pool rate during the cue period
    silent        fraction of decisions with zero GO-window output spikes — want ~0
    go_spikes     output spikes per GO window (both outputs)
    acc_resp      accuracy among responded trials — should be ~0.5 (no learning)

A point is feasible if |delay_hz − target| ≤ tol, silent ≤ max_silent and
go_spikes ≥ min_go; feasible points are ranked by |delay_hz − target|.

    python scripts/calibrate_design.py --out calib.csv
"""

from __future__ import annotations

import argparse
import csv
import itertools
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from esp.config import load_config, replace  # noqa: E402
from esp.genome import designed as dsg  # noqa: E402
from esp.rollout import lifetime  # noqa: E402
from esp.tasks import evidence as ev  # noqa: E402


def floats(s):
    return [float(x) for x in s.split(",")]


def measure(cfg, n_life, seed):
    tm = ev.timing(cfg)
    H = cfg.genome.n_hidden_max

    def one(k):
        g = dsg.build_genome(k, cfg)
        _, m, _, ys = lifetime(g, jax.random.fold_in(k, 1), cfg, record=True)
        t = jnp.arange(ys["hidden_spikes"].shape[0]) % tm.trial
        env_s = cfg.dt * cfg.task.substeps * 1e-3
        in_delay = (t >= tm.cue_period) & (t < tm.go_start)
        in_cue = t < tm.cue_period
        rate = lambda sel: jnp.sum(ys["hidden_spikes"] * sel) / (jnp.sum(sel) * env_s * H)
        return (rate(in_delay), rate(in_cue), m["frac_silent_decisions"],
                m["go_spikes_per_trial"], m["acc_responded"])

    keys = jax.random.split(jax.random.PRNGKey(seed), n_life)
    out = jax.jit(jax.vmap(one))(keys)
    return [float(np.mean(np.asarray(x))) for x in out]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=str(Path(__file__).resolve().parents[1] / "configs/stage1_evidence.yaml"))
    p.add_argument("--scale-in", type=floats, default=[1.0, 1.5, 2.0, 3.0])
    p.add_argument("--scale-rec", type=floats, default=[0.5, 1.0, 2.0, 4.0])
    p.add_argument("--scale-out", type=floats, default=[0.5, 1.0])
    p.add_argument("--scale-go", type=floats, default=[1.0, 2.0, 4.0])
    p.add_argument("--lifetimes", type=int, default=16)
    p.add_argument("--trials", type=int, default=10)
    p.add_argument("--delay-ms", type=float, default=1000.0)
    p.add_argument("--target-hz", type=float, default=10.0)
    p.add_argument("--tol-hz", type=float, default=2.0)
    p.add_argument("--max-silent", type=float, default=0.05)
    p.add_argument("--min-go", type=float, default=3.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="calib.csv")
    a = p.parse_args()

    base = load_config(a.config, {"genome.decoder": "designed", "plasticity.rule": "identity",
                                  "task.n_trials": a.trials, "task.delay_ms": a.delay_ms})
    rows, t0 = [], time.time()
    grid = list(itertools.product(a.scale_in, a.scale_rec, a.scale_out, a.scale_go))
    for i, (si, sr, so, sg) in enumerate(grid):
        cfg = replace(base, **{"genome.design_scale_in": si, "genome.design_scale_rec": sr,
                               "genome.design_scale_out": so, "genome.design_scale_go": sg})
        d, c, sil, go, acc = measure(cfg, a.lifetimes, a.seed)
        ok = abs(d - a.target_hz) <= a.tol_hz and sil <= a.max_silent and go >= a.min_go
        rows.append({"scale_in": si, "scale_rec": sr, "scale_out": so, "scale_go": sg,
                     "delay_hz": round(d, 2), "cue_hz": round(c, 2), "silent": round(sil, 3),
                     "go_spikes": round(go, 2), "acc_resp": round(acc, 3), "feasible": ok})
        print(f"[{i + 1:3d}/{len(grid)}] in={si:<4} rec={sr:<4} out={so:<4} go={sg:<4} "
              f"delay {d:6.1f} Hz  cue {c:6.1f} Hz  silent {sil:5.2f}  GO {go:6.1f}  "
              f"acc_resp {acc:4.2f}  {'OK' if ok else ''}  ({time.time() - t0:.0f}s)", flush=True)

    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    feas = sorted((r for r in rows if r["feasible"]), key=lambda r: abs(r["delay_hz"] - a.target_hz))
    print(f"\n{len(feas)} feasible of {len(rows)}; best:")
    for r in feas[:5]:
        print("  ", r)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()

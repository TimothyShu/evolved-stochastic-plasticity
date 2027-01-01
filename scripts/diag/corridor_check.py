#!/usr/bin/env python3
"""
corridor_check.py — can fixed random networks learn a route within a lifetime? (no evolution)

Same random networks, layouts and seeds in every arm, so arms compare directly:
  none      learning off (floor)
  reward    δ = r − r̄ at the end of each trial
  critic    δ = r + γV(now) − V(before), V learned by the closeness rule (esp/critic.py)
  progress  told whether each move went closer or further (upper bound, not learned)

Reported: success = trials reaching the goal in time (last 50 trials); right = share of moves
that went closer, last quarter of the lifetime, overall and by distance to the goal (d1 = next
to it); nopress = silent or tied decisions; 1button = share of presses at a place that are its
favourite button (0.5 = explores freely, 1 = fixed habit). Credit travelling back from the goal shows up as d2, d3, ... rising, not just d1.

    python scripts/diag/corridor_check.py --etas 1e-4,3e-4,1e-3 --nets 64
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from esp.config import load_config  # noqa: E402
from esp.genome.direct import random_genome  # noqa: E402
from esp.plasticity import RuleParams  # noqa: E402
from esp.rollout import lifetime  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--config", default=str(ROOT / "configs/stage3b_corridor.yaml"))
p.add_argument("--set", action="append", default=[])
p.add_argument("--arms", default="none,reward,critic,progress")
p.add_argument("--etas", default="1e-4,3e-4,1e-3")
p.add_argument("--tau-elig", default="200")
p.add_argument("--tau-post", type=float, default=2000.0, help="time constant (ms) of the running mean ⟨z⟩")
p.add_argument("--nets", type=int, default=64)
p.add_argument("--trials", type=int, default=0)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--output-dir", default="")
a = p.parse_args()

base = {kv.split("=", 1)[0]: yaml.safe_load(kv.split("=", 1)[1]) for kv in a.set}
if a.trials:
    base["task.n_trials"] = a.trials
ARM = {"none": {"plasticity.rule": "identity"}, "reward": {}, "critic": {"neuromod.critic": "td"},
       "progress": {"neuromod.critic": "progress"}}
etas, taus = ([float(x) for x in s.split(",")] for s in (a.etas, a.tau_elig))
cfg = load_config(a.config, base)
kg, kl = jax.random.split(jax.random.PRNGKey(a.seed))
genomes = jax.vmap(lambda k: random_genome(k, cfg))(jax.random.split(kg, a.nets))
lkeys = jax.random.split(kl, a.nets)
L = cfg.task.corridor_len
f32 = lambda x: jnp.asarray(x, jnp.float32)
rows, floor = [], None
print(f"{' '.join(a.set)}  nets {a.nets}  trials {cfg.task.n_trials}  layout {cfg.task.corridor_layout}  "
      f"places {L}  max moves {cfg.task.corridor_max_moves}")
print(f"{'arm':>8} {'eta':>7} {'tau_e':>5} | {'success':>7} {'±se':>5} {'vs none':>7} | {'right':>5} | "
      + " ".join(f"   d{d}" for d in range(1, L)) + f" | {'nopress':>7} {'1button':>7} {'Hz':>5}", flush=True)
for arm in a.arms.split(","):
    c_a = load_config(a.config, {**base, **ARM[arm]})

    def run(g, k, eta, tau_e):
        rp = RuleParams(tau_pre=f32(20.0), tau_post=f32(a.tau_post), tau_elig=tau_e, eta=eta,
                        a_minus=f32(1.0), tau_prior=f32(1e5))
        _, m, _ = lifetime(g, k, c_a, rp=None if arm == "none" else rp)
        return {k_: m[k_] for k_ in ("final_acc", "right_late", "right_n", "all_n", "rate_hz", "no_press", "one_button")}

    ev = jax.jit(jax.vmap(run, in_axes=(0, 0, None, None)))
    for tau_e, eta in ([(taus[0], 0.0)] if arm == "none" else [(t, e) for t in taus for e in etas]):
        t0 = time.time()
        o = {k: np.asarray(v) for k, v in ev(genomes, lkeys, f32(eta), f32(tau_e)).items()}
        s = o["final_acc"]
        if arm == "none":
            floor = s
        r = o["right_n"][:, 1].sum(0) / np.maximum(o["all_n"][:, 1].sum(0), 1)      # late, by distance
        diff = s - floor if floor is not None else np.full_like(s, np.nan)
        rows.append({"arm": arm, "eta": eta, "tau_elig": tau_e, "success": float(s.mean()),
                     "se": float(s.std() / len(s) ** 0.5), "gain": float(diff.mean()),
                     "gain_se": float(diff.std() / len(s) ** 0.5), "right": float(o["right_late"].mean()),
                     **{f"right_d{d}": float(r[d]) for d in range(1, L)}, "no_press": float(o["no_press"].mean()), "one_button": float(o["one_button"].mean()),
                     "hz": float(o["rate_hz"].mean())})
        q = rows[-1]
        print(f"{arm:>8} {eta:7.0e} {tau_e:5.0f} | {q['success']:7.3f} {q['se']:5.3f} {q['gain']:+7.3f} | "
              f"{q['right']:5.2f} | " + " ".join(f"{r[d]:5.2f}" for d in range(1, L))
              + f" | {q['no_press']:7.2f} {q['one_button']:7.2f} {q['hz']:5.1f}  ({time.time() - t0:.0f}s)", flush=True)
if a.output_dir:
    od = Path(a.output_dir); od.mkdir(parents=True, exist_ok=True)
    (od / "results.json").write_text(json.dumps({"set": a.set, "nets": a.nets, "rows": rows}, indent=1))
    with open(od / "records.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    b = max(rows, key=lambda r: r["success"])
    (od / "metrics.json").write_text(json.dumps({"best_success": b["success"], "best_arm": b["arm"],
                                                 "best_eta": b["eta"]}, indent=1))

#!/usr/bin/env python3
"""
np_check.py — does a hand-set rule learn on FIXED RANDOM networks (no evolution)?

Gate for Stage 3: node_perturbation must learn the 1-cue task on random structure
before any of its parameters are evolved. Every (η, τ_elig) cell runs the SAME
random genomes and lifetime seeds (common random numbers), so cells and rules are
directly comparable. Reference points: Stage 2 evolved three_factor 0.90; evolved rule
on random structure 0.44 final; identity 0.47.

    python scripts/diag/np_check.py --rule node_perturbation \
        --set plasticity.np_sigma=0.1 --etas 1e-4,1e-3,1e-2 --tau-elig 500,2000 --nets 16
"""
import argparse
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
p.add_argument("--config", default=str(ROOT / "configs/stage2_test.yaml"))
p.add_argument("--rule", default="node_perturbation")
p.add_argument("--set", action="append", default=[])
p.add_argument("--etas", default="1e-4,1e-3,1e-2")
p.add_argument("--tau-elig", default="500,2000")
p.add_argument("--tau-pre", type=float, default=20.0)
p.add_argument("--tau-post", type=float, default=200.0)
p.add_argument("--baseline-trials", type=float, default=10.0)
p.add_argument("--nets", type=int, default=16)
p.add_argument("--trials", type=int, default=0, help="override task.n_trials (0 = config)")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--sigmas", default="", help="node_perturbation: comma list of np_sigma to sweep")
p.add_argument("--both-mappings", type=int, default=0,
               help="1 = run every net under BOTH cue→action mappings (same weights, same trials); "
                    "a learner must end >= 0.7 on both, so an innate habit cannot count")
p.add_argument("--json", default="")
p.add_argument("--output-dir", default="", help="forge run dir: results.json, records.csv, metrics.json")
a = p.parse_args()

ov = {"plasticity.rule": a.rule}
if a.trials:
    ov["task.n_trials"] = a.trials
ov.update({kv.split("=", 1)[0]: yaml.safe_load(kv.split("=", 1)[1]) for kv in a.set})
sigmas = [float(x) for x in a.sigmas.split(",")] if a.sigmas else [None]
cfgs = [load_config(a.config, ov if s is None else {**ov, "plasticity.np_sigma": s}) for s in sigmas]
cfg = cfgs[0]
etas = [float(x) for x in a.etas.split(",")]
taus = [float(x) for x in a.tau_elig.split(",")]
cells = [(e, t) for t in taus for e in etas]
decay = float(np.exp(-1.0 / a.baseline_trials))

kg, kl = jax.random.split(jax.random.PRNGKey(a.seed))
genomes = jax.vmap(lambda k: random_genome(k, cfg))(jax.random.split(kg, a.nets))
lkeys = jax.random.split(kl, a.nets)


def run(g, k, eta, tau_e, cfg, flip=None):
    f32 = lambda x: jnp.asarray(x, jnp.float32)
    rp = RuleParams(tau_pre=f32(a.tau_pre), tau_post=f32(a.tau_post), tau_elig=tau_e,
                    eta=eta, a_minus=f32(1.0), tau_prior=f32(1e5))
    _, m, _ = lifetime(g, k, cfg, rp=rp, baseline_decay=f32(decay), flip=flip)
    return jnp.stack([m["accuracy"], m["final_acc"], m["reached"], m["frac_silent_decisions"],
                      m["rate_hz"]])


rows = []
print(f"rule {a.rule}  {' '.join(a.set)}  nets {a.nets}  trials {cfg.task.n_trials}", flush=True)
print(f"{'sigma':>6} {'eta':>8} {'tau_e':>6} | {'acc':>5} {'final':>5} {'±':>5} {'reach':>5} {'silent':>6} {'Hz':>5}", flush=True)
for sigma, c_s in zip(sigmas, cfgs):
  if a.both_mappings:   # [2 mappings, nets, 5]
    ev = jax.jit(jax.vmap(jax.vmap(lambda g, k, e, t, fl: run(g, k, e, t, c_s, fl),
                                   in_axes=(0, 0, None, None, None)), in_axes=(None, None, None, None, 0)))
  else:
    ev = jax.jit(jax.vmap(lambda g, k, e, t: run(g, k, e, t, c_s), in_axes=(0, 0, None, None)))
  for eta, tau_e in cells:
    t0 = time.time()
    args = (genomes, lkeys, jnp.float32(eta), jnp.float32(tau_e))
    if a.both_mappings:
        o2 = np.asarray(ev(*args, jnp.arange(2)))
        worst, gap = o2[:, :, 1].min(0), np.abs(o2[0, :, 1] - o2[1, :, 1])
        out = o2.mean(0)                                                     # [nets, 5]
    else:
        out = np.asarray(ev(*args))                                          # [nets, 5]
    acc, fin, rea, sil, hz = out.T
    sg = c_s.plasticity.np_sigma
    rows.append({"sigma": sg, "eta": eta, "tau_elig": tau_e, "acc": float(acc.mean()), "final": float(fin.mean()),
                 "final_sd": float(fin.std()), "reached": float(rea.mean()),
                 "silent": float(sil.mean()), "rate_hz": float(hz.mean()),
                 "final_per_net": fin.round(3).tolist()})
    extra = ""
    if a.both_mappings:
        rows[-1].update(learners=int((worst >= 0.7).sum()), habit_gap=float(gap.mean()),
                        worst_per_net=worst.round(3).tolist())
        extra = f"  learners {int((worst >= 0.7).sum())}/{a.nets}  gap {gap.mean():.2f}"
    print(f"{sg:6.3f} {eta:8.0e} {tau_e:6.0f} | {acc.mean():5.3f} {fin.mean():5.3f} {fin.std():5.3f} "
          f"{rea.mean():5.2f} {sil.mean():6.1%} {hz.mean():5.1f}{extra}  ({time.time() - t0:.0f}s)", flush=True)
result = {"rule": a.rule, "set": a.set, "nets": a.nets, "trials": cfg.task.n_trials, "rows": rows}
if a.json:
    Path(a.json).write_text(json.dumps(result, indent=1))
if a.output_dir:   # forge-queue contract files
    import csv
    od = Path(a.output_dir); od.mkdir(parents=True, exist_ok=True)
    (od / "results.json").write_text(json.dumps(result, indent=1))
    keys = [k for k in rows[0] if not k.endswith("_per_net")]
    with open(od / "records.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in keys})
    best = max(rows, key=lambda r: r["final"])
    (od / "metrics.json").write_text(json.dumps({"best_final": best["final"], "best_eta": best["eta"],
                                                 "best_tau_elig": best["tau_elig"],
                                                 "best_sigma": best["sigma"]}, indent=1))

#!/usr/bin/env python3
"""
runaway_check.py — hard vs soft learning bounds on the hand-built topology.

Six lifetimes per condition, 1-cue evidence task, 250 ms delay, three_factor with
fixed rule params. Reports, for plastic synapses, mean weight / birth mean at the end
(1 = no drift), the fraction at the hard floor, hidden and output rates in the last
50 trials, ties/silence, and accuracy (first vs last 100 trials).

    python scripts/diag/runaway_check.py --set genome.design_readout_only=true ...
"""
import argparse, math, sys
from pathlib import Path

import jax, jax.numpy as jnp, numpy as np, yaml
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from esp import plasticity  # noqa: E402
from esp.config import load_config  # noqa: E402
from esp.genome import designed as dsg  # noqa: E402
from esp.genome.direct import N_RULE_PARAMS  # noqa: E402
from esp.plasticity import RuleParams  # noqa: E402
from esp.rollout import lifetime  # noqa: E402
from esp.tasks import evidence as ev  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--set", action="append", default=[])
p.add_argument("--etas", default="0.001,0.003,0.01")
p.add_argument("--tau-elig", type=float, default=30.0)
p.add_argument("--trials", type=int, default=300)
p.add_argument("--nets", type=int, default=6)
a = p.parse_args()
ov = {"plasticity.rule": "three_factor", "task.evidence_cues": 1, "task.delay_ms": 250.0,
      "task.n_trials": a.trials}
ov.update({kv.split("=", 1)[0]: yaml.safe_load(kv.split("=", 1)[1]) for kv in a.set})

for bounds in ("hard", "soft"):
    cfg = load_config(str(ROOT / "configs/stage1_evidence.yaml"), {**ov, "plasticity.bounds": bounds})
    H = cfg.genome.n_hidden_max; tm = ev.timing(cfg); T = tm.trial

    def one(eta, key):
        kg, kl = jax.random.split(key)
        g = dsg.build_genome(kg, cfg, rule=jnp.zeros(N_RULE_PARAMS))
        rp = RuleParams(*(jnp.float32(v) for v in (20., 20., a.tau_elig, 1.0, 1.0, 1e5)))._replace(eta=eta)
        _, m, (ph, c), ys = lifetime(g, kl, cfg, record=True, rp=rp,
                                     baseline_decay=jnp.float32(math.exp(-1 / 10)))
        mask = ph.plastic_mask
        bm = ph.w_std * math.sqrt(2 / math.pi)
        ratio = jnp.sum(jnp.where(mask, c.w, 0)) / jnp.sum(jnp.where(mask, bm, 0))
        floor = jnp.sum(mask & (c.w <= 0)) / jnp.sum(mask)
        return (ratio, floor, m["outcomes"], ys["hidden_spikes"], ys["out_spikes"])

    f = jax.jit(jax.vmap(jax.vmap(one, (None, 0)), (0, None)))
    etas = [float(x) for x in a.etas.split(",")]
    ratio, floor, out, hs, os_ = [np.asarray(x) for x in
                                  f(jnp.array(etas, jnp.float32), jax.random.split(jax.random.PRNGKey(0), a.nets))]
    env_s = cfg.dt * cfg.task.substeps * 1e-3
    tail = slice(-50 * T, None)
    print(f"--- bounds={bounds}")
    for i, e in enumerate(etas):
        hid = hs[i][:, tail].sum(1) / (50 * T * env_s * H)
        outr = os_[i][:, tail].sum(1) / (50 * T * env_s * cfg.genome.n_out)
        print(f"  eta {e:<6g} w/birth-mean {ratio[i].mean():6.2f} (max {ratio[i].max():6.2f})  at floor {floor[i].mean():.2f}  "
              f"hidden {hid.mean():5.1f} Hz  output {outr.mean():6.1f} Hz  "
              f"acc first/last100 {out[i][:, :100].mean():.2f}/{out[i][:, -100:].mean():.2f}")

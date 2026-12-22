#!/usr/bin/env python3
"""
lattice_rates.py — birth firing rates per lattice layer (identity rule, random genomes).

Checks that signal reaches every layer before evolution starts: mean rate per hidden
layer and for the outputs, fraction of silent neurons, edges and shortcuts.

    python scripts/diag/lattice_rates.py --config configs/stage2b_lattice.yaml \
        --set genome.lattice_local_density=0.8 --nets 8 --trials 40
"""
import argparse, sys
from pathlib import Path

import jax, jax.numpy as jnp, numpy as np, yaml
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from esp.config import load_config  # noqa: E402
from esp.genome import lattice  # noqa: E402
from esp.genome.direct import connected, random_genome  # noqa: E402
from esp.rollout import lifetime  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--config", default=str(ROOT / "configs/stage2b_lattice.yaml"))
p.add_argument("--set", action="append", default=[])
p.add_argument("--nets", type=int, default=8)
p.add_argument("--trials", type=int, default=40)
a = p.parse_args()
ov = {"plasticity.rule": "identity", "task.n_trials": a.trials}
ov.update({kv.split("=", 1)[0]: yaml.safe_load(kv.split("=", 1)[1]) for kv in a.set})
cfg = load_config(a.config, ov)
gc = cfg.genome
L, S2, H = gc.lattice_layers, gc.lattice_side ** 2, gc.n_hidden_max


def one(key):
    kg, kl = jax.random.split(key)
    g = random_genome(kg, cfg)
    _, m, _, ys = lifetime(g, kl, cfg, record="full")
    c = connected(g, cfg)
    return jnp.sum(ys["spike_counts"].astype(jnp.float32), 0), jnp.sum(c), lattice.n_shortcuts(c, cfg), m["accuracy"], m["frac_silent_decisions"]


counts, E, SC, out, sil = [np.asarray(x) for x in
                      jax.jit(jax.vmap(one))(jax.random.split(jax.random.PRNGKey(0), a.nets))]
secs = cfg.lifetime_steps * cfg.dt * 1e-3
rates = counts / secs                                   # [nets, N] Hz
print(f"edges {E.mean():.0f}  shortcuts {SC.mean():.1f}  acc {out.mean():.2f}  silent decisions {sil.mean():.0%}  ({a.nets} nets, {a.trials} trials)")
for l in range(L):
    r = rates[:, l * S2:(l + 1) * S2]
    print(f"  layer {l}: {r.mean():6.1f} Hz  (net range {r.mean(1).min():.1f}–{r.mean(1).max():.1f})  silent {np.mean(r < 0.1):.0%}")
r = rates[:, H:]
print(f"  outputs: {r.mean():6.1f} Hz  (net range {r.mean(1).min():.1f}–{r.mean(1).max():.1f})  silent {np.mean(r < 0.1):.0%}")

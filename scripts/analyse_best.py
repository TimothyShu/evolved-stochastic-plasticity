#!/usr/bin/env python3
"""
analyse_best.py — what did the evolved genome actually learn, and how?

Loads <run_dir>/config.yaml + best_genome.npz and runs N fresh lifetimes (keys
disjoint from training) under ablations:
    evolved          as evolved
    no_plasticity    rule → identity (same structure, weights never change)
    readout_only     plastic flags kept only on synapses INTO output neurons
    no_readout       plastic flags removed from synapses into output neurons
    flip0 / flip1    as evolved, cue→action mapping forced to each value
For each: lifetime accuracy, final-window accuracy, fraction reaching criterion,
median trials-to-criterion, silent decisions, and a learning curve (accuracy per
block of trials). Also prints the genome: rule params, plastic fraction and edge
counts per pathway (input→hidden, hidden→hidden, hidden→out, input→out, out→*).

    python scripts/analyse_best.py <run_dir> [--lifetimes 64] [--block 10]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from esp.config import load_config, replace  # noqa: E402
from esp.genome.direct import connected, decode_rule, random_genome  # noqa: E402
from esp.infra.logger import load_genome  # noqa: E402
from esp.rollout import lifetime  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("run_dir")
p.add_argument("--lifetimes", type=int, default=64)
p.add_argument("--block", type=int, default=10)
p.add_argument("--seed", type=int, default=0xA11)
p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
               help="evaluate under changed task settings (transfer), e.g. task.evidence_cues=7")
p.add_argument("--from-state", default=None, metavar="NPZ",
               help="take the best genome of a training-state checkpoint (e.g. checkpoints/"
                    "state_gen_000050.npz) instead of best_genome.npz")
p.add_argument("--from-trial", type=int, default=0,
               help="margin / position split: only decisions from this trial on (learned phase)")
p.add_argument("--only-transfer", action="store_true",
               help="skip the genome table and ablations; print evolved accuracy (+ by margin)")
a = p.parse_args()
rd = Path(a.run_dir)
import yaml as _yaml  # noqa: E402
cfg = load_config(rd / "config.yaml")
if a.set:
    cfg = replace(cfg, **{kv.split("=", 1)[0]: _yaml.safe_load(kv.split("=", 1)[1]) for kv in a.set})
    print(f"TRANSFER: evaluating under {a.set}")
if a.from_state:
    from esp.infra.logger import load_training_state  # noqa: E402
    _pop, _fit, _fr, _k, _gen = load_training_state(a.from_state, cfg)
    _b = int(jnp.argmax(_fit))
    g = jax.tree_util.tree_map(lambda x: x[_b], _pop)
    print(f"genome: best of {a.from_state} (generation {_gen}, fitness {float(_fit[_b]):.3f})")
else:
    g = load_genome(rd / "best_genome.npz")
H, NI, N = cfg.genome.n_hidden_max, cfg.n_in, cfg.n_neurons
n_out = cfg.genome.n_out

def by_margin(c, gg, keys):
    """Evolved genome under config c: accuracy by |#L − #R| among active cues, per
    10-trial block averaged. Uses record='env' (task state per env step)."""
    from esp.tasks import evidence as ev
    S = ev.n_slots(c)

    def one(k):
        _, m, _, ys = lifetime(gg, k, c, record="env")
        e = ys["env"]
        act = jnp.arange(S)[None, :] >= S - e.n_active[:, None]
        nR = jnp.sum(jnp.where(act, e.sides, 0), 1)
        margin = jnp.abs(2 * nR - e.n_active)
        # position of the minority cue among the active ones (0 = first active, k−1 = last);
        # meaningful for margin-1 trials with a single minority cue (k = 3)
        maj = (2 * nR > e.n_active).astype(jnp.int32)
        is_min = act & (e.sides != maj[:, None])
        first_act = S - e.n_active
        pos = jnp.argmax(is_min, 1) - first_act
        return e.last_end, margin, e.last_correct, e.n_active, m["outcomes"], pos
    end, margin, corr, nact, out, pos = [np.asarray(x) for x in jax.jit(jax.vmap(one))(keys)]
    trial_idx = np.cumsum(end, 1) - end            # trial number of each decision step
    sel = end.astype(bool) & (trial_idx >= a.from_trial)
    mg, cr, na, ps = margin[sel], corr[sel], nact[sel], pos[sel]
    if a.from_trial:
        print(f"(margin and position splits: decisions from trial {a.from_trial} on)")
    print(f"accuracy {out.mean():.3f}  final {out[:, -c.task.final_window:].mean():.3f}  "
          f"curve " + " ".join(f"{x:.2f}" for x in out[:, :(out.shape[1] // 10) * 10]
                                 .reshape(len(out), -1, 10).mean((0, 2))))
    for k in sorted(set(na.tolist())):
        row = [f"k={k}:"]
        for mm in range(1 if k % 2 else 0, k + 1, 2):
            msk = (na == k) & (mg == mm)
            if msk.sum():
                row.append(f"margin {mm}: {cr[msk].mean():.2f} (n={int(msk.sum())})")
        print("  " + "  ".join(row))
        if k == 3:   # 2–1 trials by where the single minority cue sat
            r2 = ["      2–1 by minority position:"]
            for q, name in enumerate(("first", "middle", "last")):
                msk = (na == 3) & (mg == 1) & (ps == q)
                if msk.sum():
                    r2.append(f"{name} {cr[msk].mean():.2f} (n={int(msk.sum())})")
            print("  ".join(r2))


if a.only_transfer:
    by_margin(cfg, g, jax.random.split(jax.random.PRNGKey(a.seed), a.lifetimes))
    raise SystemExit

# ── genome summary ───────────────────────────────────────────────────────────
conn = np.asarray(connected(g, cfg))
plas = conn & np.asarray(g.plastic)
rows_in = np.arange(cfg.n_pre) < NI
rows_hid = (np.arange(cfg.n_pre) >= NI) & (np.arange(cfg.n_pre) < NI + H)
rows_out = np.arange(cfg.n_pre) >= NI + H
cols_hid = np.arange(N) < H
cols_out = ~cols_hid
obs_names = ["L", "R", "GO", "noise"][: cfg.n_obs]
rp = decode_rule(g.rule, cfg)
print(f"rule {cfg.plasticity.rule}: " + "  ".join(f"{k}={float(v):.4g}" for k, v in rp._asdict().items()))
print(f"active hidden {int(np.asarray(g.active)[:H].sum())}/{H}, inhibitory hidden "
      f"{int((np.asarray(g.active) & np.asarray(g.inhib))[:H].sum())}")
print(f"{'pathway':16s} {'edges':>6s} {'plastic':>8s}")
for name, r, c in [("input->hidden", rows_in, cols_hid), ("hidden->hidden", rows_hid, cols_hid),
                   ("hidden->out", rows_hid, cols_out), ("input->out", rows_in, cols_out),
                   ("out->any", rows_out, np.ones(N, bool))]:
    blk = conn[np.ix_(r, c)]; pb = plas[np.ix_(r, c)]
    print(f"{name:16s} {int(blk.sum()):6d} {pb.sum() / max(blk.sum(), 1):8.2f}")
# per input channel → output pools (direct wiring the GO/noise "scaffold" might use)
pool = cfg.io.out_pool
for ch in range(cfg.n_obs):
    rows = np.zeros(cfg.n_pre, bool); rows[ch * cfg.io.in_pop:(ch + 1) * cfg.io.in_pop] = True
    per_pool = [int(conn[np.ix_(rows, np.arange(N) >= H + k * pool)][:, :pool].sum()) for k in range(cfg.n_actions)]
    per_hid = int(conn[np.ix_(rows, cols_hid)].sum())
    print(f"  input {obs_names[ch]:5s} -> hidden {per_hid:4d}  -> pools {per_pool}")

# ── ablations ────────────────────────────────────────────────────────────────
into_out = np.zeros((cfg.n_pre, N), bool); into_out[:, cols_out] = True
hid_out = np.zeros((cfg.n_pre, N), bool); hid_out[NI:NI + H, H:] = True
in_out = np.zeros((cfg.n_pre, N), bool); in_out[:NI, H:] = True
class WithDth:
    def __init__(self, g, dth):
        self.g, self.dth = g, dth


out_out = np.zeros((cfg.n_pre, N), bool); out_out[NI + H:, H:] = True
P = lambda mask: g._replace(plastic=g.plastic & jnp.asarray(mask))
from esp.config import adaptation_jump  # noqa: E402
_dj = adaptation_jump(cfg.alif, cfg.dt)
dth_hid = np.where(np.arange(N) < H, _dj, 0.0)
dth_out = np.where(np.arange(N) >= H, _dj, 0.0)
variants = {
    "evolved": (cfg, g),
    # dopamine needs a plastic rule in the config: freeze every synapse instead
    "no_plasticity": ((cfg, P(np.zeros_like(into_out))) if cfg.neuromod.kind == "dopamine"
                      else (replace(cfg, **{"plasticity.rule": "identity"}), g)),
    "readout_only": (cfg, P(into_out)),          # every synapse INTO outputs (hidden + input)
    "no_readout": (cfg, P(~into_out)),
    "hid->out_only": (cfg, P(hid_out)),
    "in->out_only": (cfg, P(in_out)),
    "out->out_only": (cfg, P(out_out)),
    "in+out->out": (cfg, P(in_out | out_out)),
    "no_adaptation": (replace(cfg, **{"alif.delta_theta": 0.0}), g),   # Δθ = 0: every neuron LIF
    "adapt_hidden_only": (cfg, WithDth(g, dth_hid)),   # outputs LIF
    "adapt_out_only": (cfg, WithDth(g, dth_out)),      # hidden LIF
    # evolved rule params on FRESH random structures (one per lifetime): how much of the
    # result is the evolved structure vs the evolved rule?
    "random_struct": (cfg, "random"),
}
keys = jax.random.split(jax.random.PRNGKey(a.seed), a.lifetimes)
B = a.block
print(f"\n{a.lifetimes} fresh lifetimes each; curve = accuracy per {B}-trial block")
print(f"{'variant':17s} {'acc':>5s} {'final':>6s} {'reach':>6s} {'ttc_med':>7s} {'silent':>6s} {'acc_resp':>8s}  curve")
for name, (c, gg) in variants.items():
    def one(k, c=c, gg=gg):
        dth = None
        if isinstance(gg, WithDth):  # genome + per-neuron Δθ override
            gg, dth = gg.g, gg.dth
        if isinstance(gg, str):   # random structure, evolved rule genes
            kg, k = jax.random.split(k)
            gg = random_genome(jax.random.fold_in(kg, 7), c)._replace(rule=g.rule)
        _, m, _ = lifetime(gg, k, c, delta_theta=dth)
        return m
    m = jax.jit(jax.vmap(one))(keys)
    out = np.asarray(m["outcomes"])
    ttc = np.where(np.asarray(m["reached"]) > 0, np.asarray(m["trials_to_criterion"]), c.task.n_trials)
    curve = out[:, : (out.shape[1] // B) * B].reshape(len(out), -1, B).mean((0, 2))
    print(f"{name:17s} {out.mean():5.2f} {np.asarray(m['final_acc']).mean():6.2f} "
          f"{np.asarray(m['reached']).mean():6.2f} {np.median(ttc):7.0f} "
          f"{np.asarray(m['frac_silent_decisions']).mean():6.2f} {np.asarray(m['acc_responded']).mean():8.2f}  "
          + " ".join(f"{x:.2f}" for x in curve))

# mapping split: does it learn BOTH mappings, or ride an innate side preference?
# Mapping fixed to A (rewarded pool = target); mapping B is emulated exactly by
# swapping the two output pools in the genome (pool k ↔ pool 1−k) under mapping A.
if cfg.task.random_mapping and cfg.n_actions == 2:
    print()
    for fl in (0, 1):
        c = replace(cfg, **{"task.random_mapping": False})
        # random_mapping off = flip 0; flip 1 emulated by swapping the two output pools' wiring
        gg = g
        if fl == 1:
            perm = np.arange(N); n0 = H
            perm[n0:n0 + pool], perm[n0 + pool:n0 + 2 * pool] = (np.arange(n0 + pool, n0 + 2 * pool),
                                                                 np.arange(n0, n0 + pool))
            prow = np.concatenate([np.arange(NI), NI + perm])
            gg = g._replace(active=g.active[perm], inhib=g.inhib[perm], position=g.position[perm],
                            edge_mask=g.edge_mask[prow][:, perm], plastic=g.plastic[prow][:, perm],
                            w=g.w[prow][:, perm])
        m = jax.jit(jax.vmap(lambda k, c=c, gg=gg: lifetime(gg, k, c)[1]))(keys)
        out = np.asarray(m["outcomes"])
        print(f"mapping {'A' if fl == 0 else 'B (pools swapped)'}: acc {out.mean():.2f} "
              f"final {np.asarray(m['final_acc']).mean():.2f} first {B} trials {out[:, :B].mean():.2f}  "
              f"SD across lifetimes {out.mean(1).std():.2f}")

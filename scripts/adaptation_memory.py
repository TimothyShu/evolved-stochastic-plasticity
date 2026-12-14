#!/usr/bin/env python3
"""
adaptation_memory.py — W1: how long can ONE ALIF neuron hold a cue in its threshold?

Upper-bound test for choosing Δθ (plan D1). Each trial:

    settle 3·τ_a (background only, adaptation reaches steady state)
    cue period 1050 ms: 7 × (100 ms on / 50 ms off) cue drive — "present" trials only
    delay D  (snapshots taken at every D in the sweep)
    GO 150 ms: GO drive; readout = spike count in the GO window

A cue raises the threshold (a += Δθ per spike), so present trials should give FEWER
GO spikes. Discriminability of the GO count, present vs absent:
    d' = (μ_absent − μ_present) / √((σ²_a + σ²_p)/2),   AUC = P(count_a > count_p)

Upper bound: the cue drives the neuron directly and contrasts 7 cues vs none
(the task needs majority, e.g. 4 vs 3, read out from a population).

Input: Poisson counts per 1 ms step, every input spike adds w_in to v (v_th units).
    python scripts/adaptation_memory.py --out adaptation_memory.csv
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from esp.config import ALIFConfig  # noqa: E402
from esp.substrate import alif  # noqa: E402

DT = 1.0


def floats(s):
    return [float(x) for x in s.split(",")]


def simulate(tau_a, dthetas, delays, a):
    """Returns GO spike counts [n_dθ, 2 (absent, present), trials, n_delays] and baseline rate."""
    cfg = ALIFConfig(tau_a=tau_a)
    n_d, T = len(dthetas), a.trials
    shape = (n_d, 2, T)
    N = n_d * 2 * T
    dth = jnp.broadcast_to(jnp.asarray(dthetas)[:, None, None], shape).reshape(N)
    present = jnp.broadcast_to(jnp.array([0.0, 1.0])[None, :, None], shape).reshape(N)

    lam_bg = a.n_bg * a.r_bg * 1e-3 * DT
    lam_cue = a.n_cue * a.r_cue * 1e-3 * DT
    lam_go = a.n_go * a.r_go * 1e-3 * DT
    w1 = jnp.full((1, 1), a.w_in)
    act1 = jnp.ones(1, bool)

    def one(s, cnt, d):
        return alif.step(s, cnt[None], w1, act1, d[None], cfg, DT)

    vstep = jax.vmap(one)

    def run(state, key, n_steps, lam_fn):
        """lam_fn(t) -> [N] Poisson rate per step. Returns final state and summed spikes."""
        def body(carry, t):
            s, k, n = carry
            k, kk = jax.random.split(k)
            cnt = jax.random.poisson(kk, lam_fn(t), (N,)).astype(jnp.float32)
            s, z = vstep(s, cnt, dth)
            return (s, k, n + z[:, 0]), None
        (state, _, n), _ = jax.lax.scan(body, (state, key, jnp.zeros(N)), jnp.arange(n_steps))
        return state, n

    s0 = jax.vmap(lambda _: alif.init_state(1))(jnp.arange(N))
    k = jax.random.PRNGKey(a.seed)
    k, k1, k2, k3 = jax.random.split(k, 4)

    settle = int(3 * tau_a / DT)
    s, _ = jax.jit(lambda s, k: run(s, k, settle - 1000, lambda t: jnp.full(N, lam_bg)))(s0, k1)
    s, n_base = jax.jit(lambda s, k: run(s, k, 1000, lambda t: jnp.full(N, lam_bg)))(s, k2)
    base_rate = np.asarray(n_base).reshape(shape)[:, 0].mean(axis=-1)          # Hz (1 s window)

    def cue_lam(t):
        on = (t % 150) < 100
        return lam_bg + present * jnp.where(on, lam_cue, 0.0)

    s, _ = jax.jit(lambda s, k: run(s, k, 1050, cue_lam))(s, k3)

    counts = []
    t_prev = 0
    go = jax.jit(lambda s, k: run(s, k, 150, lambda t: jnp.full(N, lam_bg + lam_go)))
    for i, d in enumerate(delays):
        k, kd, kg = jax.random.split(k, 3)
        steps = int(d - t_prev)
        s, _ = jax.jit(lambda s, k, n=steps: run(s, k, n, lambda t: jnp.full(N, lam_bg)))(s, kd)
        t_prev = d
        _, n_go = go(s, kg)                                   # branch off; s continues the delay
        counts.append(np.asarray(n_go).reshape(shape))
    return np.stack(counts, axis=-1), base_rate


def discriminability(c_abs, c_pre):
    mu_a, mu_p = c_abs.mean(), c_pre.mean()
    sd = np.sqrt((c_abs.var() + c_pre.var()) / 2)
    dprime = (mu_a - mu_p) / sd if sd > 0 else 0.0
    gt = (c_abs[:, None] > c_pre[None, :]).mean()
    eq = (c_abs[:, None] == c_pre[None, :]).mean()
    return dprime, gt + 0.5 * eq, mu_a, mu_p


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dthetas", type=floats, default=[0.0, 0.05, 0.1, 0.2, 0.4])
    p.add_argument("--tau-a", type=floats, default=[700.0, 2000.0])
    p.add_argument("--delays", type=floats, default=[250, 500, 1000, 2000, 4000])
    p.add_argument("--trials", type=int, default=500)
    p.add_argument("--w-in", type=float, default=0.04, help="v_th units per input spike")
    p.add_argument("--n-bg", type=int, default=100)
    p.add_argument("--r-bg", type=float, default=10.0)
    p.add_argument("--n-cue", type=int, default=40)
    p.add_argument("--r-cue", type=float, default=40.0)
    p.add_argument("--n-go", type=int, default=40)
    p.add_argument("--r-go", type=float, default=40.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="adaptation_memory.csv")
    a = p.parse_args()

    rows = []
    for tau_a in a.tau_a:
        counts, base = simulate(tau_a, a.dthetas, a.delays, a)
        print(f"\nτ_a = {tau_a:.0f} ms   (d' = GO-count separation, absent − present; AUC)")
        print("  Δθ    base Hz   " + "  ".join(f"D={d / 1000:g}s" .rjust(14) for d in a.delays))
        for i, dth in enumerate(a.dthetas):
            cells = []
            for j, d in enumerate(a.delays):
                dp, auc, mu_a, mu_p = discriminability(counts[i, 0, :, j], counts[i, 1, :, j])
                cells.append(f"{dp:5.2f} / {auc:4.2f}".rjust(14))
                rows.append({"tau_a": tau_a, "delta_theta": dth, "delay_ms": d,
                             "base_rate_hz": round(float(base[i]), 2), "dprime": round(float(dp), 3),
                             "auc": round(float(auc), 3), "go_mean_absent": round(float(mu_a), 3),
                             "go_mean_present": round(float(mu_p), 3)})
            print(f"  {dth:4.2f}  {base[i]:7.1f}   " + "  ".join(cells))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()

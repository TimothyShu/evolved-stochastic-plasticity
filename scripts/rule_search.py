#!/usr/bin/env python3
"""
rule_search.py — Stage 1 (W5): no evolution; random-search each rule's meta-parameters
on the designed topology, then report on fresh seeds (plan D5–D7).

Per rule:
  1. draw --n-samples log-uniform parameter sets (the SAME sets at every delay);
  2. tune: every set × --n-tune-seeds lifetimes at every delay;
  3. test (fresh --n-test-seeds):
       tuned — each delay's best set, at that delay;
       fixed — the best set at --fixed-delay, at every delay.
  identity has nothing to tune: test seeds only.
Selection = highest fraction reaching criterion, then final accuracy, then speed.
Breaking delay = largest delay with test reach_frac ≥ 0.5.

Outputs (in --output-dir): samples.csv (every tuning set × delay), results.json,
curves.npz (test outcomes [seed, trial]), and the forge-queue contract files
records.csv / metrics.json / series.csv (series column 0 = trial index).

    python scripts/rule_search.py --rules identity,three_factor,perturbation \
        --delays 250,500,1000,2000,4000 --output-dir runs/w5
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import jax
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from esp import search  # noqa: E402
from esp.config import load_config, replace, to_dict  # noqa: E402
from esp.infra.notify import ntfy  # noqa: E402

DEFAULT_CONFIG = "configs/stage1_evidence.yaml"

RULE_SETS = {  # config each rule runs under (D5: forgetting only for perturbation)
    "identity": {"plasticity.forgetting": False},
    "three_factor": {"plasticity.forgetting": False},
    "stdp": {"plasticity.forgetting": False},
    "perturbation": {"plasticity.forgetting": True, "plasticity.noise_mode": "matched",
                     "plasticity.forget_target": "newborn"},
}


def csv_list(t):
    return lambda s: [t(x) for x in str(s).split(",") if x != ""]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=DEFAULT_CONFIG)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--rules", type=csv_list(str), default=["identity", "three_factor", "perturbation"])
    p.add_argument("--delays", type=csv_list(float), default=[250, 500, 1000, 2000, 4000])
    p.add_argument("--fixed-delay", type=float, default=1000.0)
    p.add_argument("--n-samples", type=int, default=64)
    p.add_argument("--n-tune-seeds", type=int, default=16)
    p.add_argument("--n-test-seeds", type=int, default=64)
    p.add_argument("--max-batch", type=int, default=1024, help="lifetimes per device call")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default="runs/rule_search")
    p.add_argument("--smoke-test", action="store_true", help="2 samples, 2 seeds, 6 trials, 1 delay")
    p.add_argument("--genome-run", default=None, metavar="RUN_DIR",
                   help="search rule params on a FIXED evolved genome: RUN_DIR/best_genome.npz, "
                        "config from RUN_DIR/config.yaml (+ --set) unless --config is given")
    p.add_argument("--plastic", default="all", choices=["all", "hid_out", "into_out", "upstream"],
                   help="with --genome-run: keep plasticity only on this pathway subset")
    return p.parse_args()


def overrides(sets):
    import yaml
    out = {}
    for kv in sets:
        k, v = kv.split("=", 1)
        out[k] = yaml.safe_load(v)
    return out


def main():
    a = parse_args()
    if a.smoke_test:
        a.n_samples, a.n_tune_seeds, a.n_test_seeds = 2, 2, 2
        a.delays, a.fixed_delay = [250.0], 250.0
        a.set = a.set + ["task.n_trials=6", "task.criterion_window=2", "task.final_window=2"]
    if a.fixed_delay not in a.delays:
        raise SystemExit(f"--fixed-delay {a.fixed_delay} must be one of --delays")
    out = Path(a.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    genome = None
    if a.genome_run:
        from esp.infra.logger import load_genome
        rd = Path(a.genome_run)
        cfg_path = a.config if a.config != DEFAULT_CONFIG else rd / "config.yaml"
        base = load_config(cfg_path, overrides(a.set))
        genome = search.restrict_plastic(load_genome(rd / "best_genome.npz"), base, a.plastic)
        print(f"[search] fixed genome {rd} (plastic: {a.plastic})", flush=True)
    else:
        base = load_config(a.config, overrides(a.set))
    n_trials = base.task.n_trials
    print(f"[search] devices={jax.devices()} rules={a.rules} delays={a.delays} "
          f"samples={a.n_samples} tune_seeds={a.n_tune_seeds} test_seeds={a.n_test_seeds}", flush=True)

    root = jax.random.PRNGKey(a.seed)
    tune_keys = jax.random.split(jax.random.fold_in(root, 0), a.n_tune_seeds)
    test_keys = jax.random.split(jax.random.fold_in(root, 1), a.n_test_seeds)
    results, sample_rows, curves, t0 = {"args": vars(a), "config": to_dict(base), "rules": {}}, [], {}, time.time()

    for ri, rule in enumerate(a.rules):
        cfg_r = replace(base, **{"plasticity.rule": rule, **RULE_SETS[rule]})
        rp, decay, table = search.sample(rule, jax.random.fold_in(jax.random.fold_in(root, 2), ri),
                                         a.n_samples, cfg_r)
        tunable = bool(search.SPACES[rule])
        R = results["rules"][rule] = {"space": search.SPACES[rule], "delays": {}}

        def run(cfg, rp_, dec_, keys):
            ev = (search.make_genome_evaluator(cfg, genome) if genome is not None
                  else search.make_evaluator(cfg))
            chunk = max(1, min(dec_.shape[0], a.max_batch // keys.shape[0]))
            return search.evaluate(ev, rp_, dec_, keys, chunk)

        best = {}
        for d in a.delays:
            cfg = replace(cfg_r, **{"task.delay_ms": d})
            if tunable:
                ts = time.time()
                summ = search.summarise(run(cfg, rp, decay, tune_keys), n_trials)
                b = search.best_index(summ)
                best[d] = b
                for i in range(a.n_samples):
                    sample_rows.append({"rule": rule, "delay_ms": d, "sample": i,
                                        **{k: float(table[k][i]) for k in search.PARAM_NAMES},
                                        **{k: float(v[i]) for k, v in summ.items()},
                                        "selected": i == b})
                print(f"[tune] {rule:13s} delay {d:6.0f}  best #{b:2d} reach {summ['reach_frac'][b]:.2f} "
                      f"final {summ['final_acc'][b]:.2f}  (median over sets: reach "
                      f"{np.median(summ['reach_frac']):.2f}, final {np.median(summ['final_acc']):.2f})"
                      f"  {time.time() - ts:.0f}s", flush=True)

        protocols = {"tuned": best, "fixed": {d: best.get(a.fixed_delay) for d in a.delays}} \
            if tunable else {"none": {d: 0 for d in a.delays}}
        for proto, pick in protocols.items():
            for d in a.delays:
                cfg = replace(cfg_r, **{"task.delay_ms": d})
                i = pick[d]
                if proto == "fixed" and d == a.fixed_delay:   # same set, same seeds as tuned
                    R["delays"][str(int(d))][proto] = R["delays"][str(int(d))]["tuned"]
                    curves[f"{rule}_{int(d)}_{proto}"] = curves[f"{rule}_{int(d)}_tuned"]
                    continue
                sel = jax.tree_util.tree_map(lambda x: x[i:i + 1], rp)
                res = run(cfg, sel, decay[i:i + 1], test_keys)
                summ = {k: float(v[0]) for k, v in search.summarise(res, n_trials).items()}
                params = {k: float(table[k][i]) for k in search.SPACES[rule]}
                R["delays"].setdefault(str(int(d)), {})[proto] = {"sample": i, "params": params, **summ}
                curves[f"{rule}_{int(d)}_{proto}"] = res["outcomes"][0]
                print(f"[test] {rule:13s} delay {d:6.0f} {proto:5s} reach {summ['reach_frac']:.2f} "
                      f"median_ttc {summ['median_ttc']:5.0f} final {summ['final_acc']:.2f} "
                      f"silent {summ.get('frac_silent_decisions', float('nan')):.2f}  "
                      f"({time.time() - t0:.0f}s total)", flush=True)
            ok = [d for d in a.delays if R["delays"][str(int(d))][proto]["reach_frac"] >= 0.5]
            R.setdefault("breaking_delay_ms", {})[proto] = max(ok) if ok else None

    results["elapsed_s"] = time.time() - t0
    (out / "results.json").write_text(json.dumps(results, indent=1, default=float))
    np.savez_compressed(out / "curves.npz", **curves)
    if sample_rows:
        with (out / "samples.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sample_rows[0]))
            w.writeheader()
            w.writerows(sample_rows)
    emit_forge(out, results, curves, n_trials)
    msg = "; ".join(f"{r}: break {v.get('breaking_delay_ms')}" for r, v in results["rules"].items())
    print(f"[search] done in {results['elapsed_s']:.0f}s — {msg}")
    ntfy(f"rule_search done ({results['elapsed_s'] / 60:.0f} min): {msg}", title="esp W5")


def emit_forge(out: Path, results: dict, curves: dict, n_trials: int, smooth: int = 10):
    """forge-queue result contract: records.csv, metrics.json, series.csv."""
    cols = ["run_id", "rule", "delay_ms", "protocol", "sample", "reach_frac", "median_ttc",
            "final_acc", "accuracy", "frac_silent_decisions"]
    rows, metrics = [], {}
    for rule, R in results["rules"].items():
        for d, protos in R["delays"].items():
            for proto, s in protos.items():
                rid = f"{rule}_{d}_{proto}"
                rows.append([rid, rule, d, proto] + [s.get(c, "") for c in cols[4:]])
                for k in ("reach_frac", "median_ttc", "final_acc"):
                    metrics[f"{rid}_{k}"] = s[k]
        for proto, v in R.get("breaking_delay_ms", {}).items():
            metrics[f"{rule}_{proto}_breaking_delay_ms"] = -1 if v is None else v
    with (out / "records.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float))
    # Accuracy vs trial: running mean over `smooth` trials, mean ± std across test seeds.
    names = sorted(curves)
    k = np.ones(smooth) / smooth
    with (out / "series.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["trial"] + [c for n in names for c in (f"{n}_acc", f"{n}_acc_std")])
        sm = {n: np.array([np.convolve(o, k, "valid") for o in curves[n]]) for n in names}
        for t in range(n_trials - smooth + 1):
            w.writerow([t + smooth] + [x for n in names
                                       for x in (round(float(sm[n][:, t].mean()), 4),
                                                 round(float(sm[n][:, t].std()), 4))])


if __name__ == "__main__":
    main()

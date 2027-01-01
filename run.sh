#!/usr/bin/env bash
# run.sh — forge-queue entrypoint for esp.
#
# The watcher has already pinned a GPU (CUDA_VISIBLE_DEVICES), activated the
# venv, and cd'd here. Contract: forge-queue backend/docs/conventions.md.
#
# Job-spec params:
#   mode:   evolve (default) | benchmark | search (Stage 1 rule meta-param search)
#           | npcheck (hand-set rule on fixed random networks, scripts/diag/np_check.py)
#           | corridor (navigation arms on fixed random networks, scripts/diag/corridor_check.py)
#   config: base YAML — passed as --config, not flattened: esp configs are nested.
#           Empty = per-mode default (evolve/benchmark: configs/stage0_reflex.yaml,
#           search: configs/stage1_evidence.yaml).
#   set:    space-separated dotted overrides, e.g.
#           "plasticity.rule=three_factor evo.population_size=512"
#           (dots can't survive FORGE_PARAM_* env names, hence this param)
#   <flag>: any other param becomes --<flag> <value> for the chosen script;
#           booleans: true -> bare flag, false -> omitted.
set -euo pipefail

cd "${FORGE_PROJECT_DIR:-$(cd "$(dirname "$0")" && pwd)}"

# Pull, then re-exec: bash reads a script incrementally from the file it opened,
# and git replaces files rather than editing them in place, so without the exec
# the rest of THIS job would run the pre-pull run.sh (seen 14 Dec 2026: a new
# benchmark param was dropped by the old filter list).
if [ -z "${ESP_RUNSH_PULLED:-}" ]; then
    git pull --ff-only 2>&1 || echo "[run.sh] WARN: git pull failed, using current code"
    export ESP_RUNSH_PULLED=1
    exec bash "$0" "$@"
fi
echo "[run.sh] commit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown) gpu=${FORGE_GPU:-?}"

MODE="${FORGE_PARAM_MODE:-evolve}"
case "$MODE" in
    evolve)    SCRIPT=scripts/run_experiment.py ;;
    benchmark) SCRIPT=scripts/benchmark.py ;;
    search)    SCRIPT=scripts/rule_search.py ;;
    npcheck)   SCRIPT=scripts/diag/np_check.py ;;
    corridor)  SCRIPT=scripts/diag/corridor_check.py ;;
    *) echo "[run.sh] unknown mode '$MODE' (evolve|benchmark|search|npcheck|corridor)"; exit 2 ;;
esac

readarray -t ARGS < <(MODE="$MODE" python3 - <<'PY'
import os, shlex

params = {k[len("FORGE_PARAM_"):].lower().replace("_", "-"): v
          for k, v in os.environ.items() if k.startswith("FORGE_PARAM_")}
params.pop("mode", None)
mode = os.environ["MODE"]

# Flags each script accepts; the dashboard submits every form field, so params
# belonging to the other mode are dropped here rather than crashing argparse.
ACCEPTS = {
    "evolve": {"n-replicates", "seed", "pop-size", "n-generations", "n-evals", "rule",
               "horizon", "checkpoint-every", "early-stop-window", "resume", "smoke-test", "quiet",
               "final-evals"},
    "search": {"rules", "delays", "fixed-delay", "n-samples", "n-tune-seeds", "n-test-seeds",
               "max-batch", "seed", "smoke-test", "genome-run", "plastic"},
    "npcheck": {"rule", "etas", "tau-elig", "tau-pre", "tau-post", "baseline-trials", "nets",
                "trials", "seed", "sigmas", "both-mappings"},
    "corridor": {"arms", "etas", "tau-elig", "tau-post", "nets", "trials", "seed"},
    "benchmark": {"hidden", "pop", "rules", "unroll", "noise", "forgetting", "forget-target", "noise-dist", "n-evals", "repeats", "allow-cpu"},
}[mode]

default_cfg = {"search": "configs/stage1_evidence.yaml",
               "npcheck": "configs/stage2_test.yaml",
               "corridor": "configs/stage3b_corridor.yaml"}.get(mode, "configs/stage0_reflex.yaml")
out = ["--config", params.pop("config", "") or default_cfg]
sets = shlex.split(params.pop("set", ""))
# Form toggles that are config keys, not script flags (empty = keep the config's value).
TOGGLES = {"bounds": "plasticity.bounds", "edge-ops": "evo.edge_ops",
           "edge-churn": "evo.edge_churn", "prune-isolated": "evo.prune_isolated",
           "edge-frac": "evo.edge_frac", "dist-frac": "evo.dist_frac", "rate-frac": "evo.rate_frac",
           "penalty-warmup-gens": "evo.penalty_warmup_gens"}
for name, key in TOGGLES.items():
    v = str(params.pop(name, "") or "").strip()
    if v and mode in ("evolve", "search", "npcheck", "corridor"):
        sets.append(f"{key}={v.lower() if v.lower() in ('true', 'false') else v}")
if mode in ("evolve", "search", "npcheck", "corridor"):
    for kv in sets:
        out += ["--set", kv]
elif sets:
    import sys; print(f"# WARN: 'set' ignored in benchmark mode: {sets}", file=sys.stderr)
for k in [k for k in params if k not in ACCEPTS]:
    import sys; print(f"# dropping param '{k}' (not used by {mode})", file=sys.stderr)
    params.pop(k)
for k, v in params.items():
    s = str(v).strip().lower()
    if s in ("true", "false"):
        if s == "true":
            out.append(f"--{k}")
    elif v not in (None, ""):
        out += [f"--{k}", str(v)]
print("\n".join(out))
PY
)

if [ -n "${FORGE_RUN_DIR:-}" ]; then
    if [ "$MODE" = evolve ] || [ "$MODE" = search ] || [ "$MODE" = npcheck ] || [ "$MODE" = corridor ]; then
        ARGS+=(--output-dir "$FORGE_RUN_DIR")
    else
        ARGS+=(--out "$FORGE_RUN_DIR/bench.csv")
    fi
fi

echo "[run.sh] $SCRIPT ${ARGS[*]}"
set +e
python3 -u "$SCRIPT" "${ARGS[@]}"
rc=$?
set -e

if [ "$MODE" = evolve ] && [ -n "${FORGE_RUN_DIR:-}" ]; then
    python3 scripts/forge_emit.py "$FORGE_RUN_DIR" || echo "[run.sh] WARN: forge_emit failed"
fi

exit "$rc"

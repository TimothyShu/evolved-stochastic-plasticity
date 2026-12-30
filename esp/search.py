"""
search.py — Stage 1 no-evolution evaluation + rule meta-parameter random search (plan D7).

The network is the hand-designed topology (genome.decoder: designed); each lifetime
draws its own network sample and initial weights from its seed. Rule meta-parameters
are supplied directly in physical units (RuleParams) instead of decoded from genes,
so search ranges are not tied to the evolution gene ranges (e.g. τ_elig up to 10 s).

    space = SPACES[rule]                     name -> (lo, hi), sampled log-uniform
    rp, decay, table = sample(rule, key, n, cfg)
    ev = make_evaluator(cfg)                 jit((rp[S], decay[S]), keys[K]) -> {k: [S, K]}

Every sample is evaluated on the SAME seeds (common random numbers), so differences
between samples are not seed noise. Tuning and test seeds are disjoint.
"""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np

from .config import ExperimentConfig
from .genome import designed as dsg
from .genome.direct import N_RULE_PARAMS
from .plasticity import RuleParams

# Log-uniform ranges (ms for taus; baseline_trials in trials). Params a rule doesn't
# use are absent and held at DEFAULTS. Ranges recorded in the plan (D7).
SPACES: dict[str, dict[str, tuple[float, float]]] = {
    "identity": {},
    "three_factor": {
        "tau_pre": (10.0, 200.0),
        "tau_post": (10.0, 200.0),
        "tau_elig": (50.0, 10000.0),
        "eta": (1e-5, 1e-1),            # 19 Dec: lower edge 1e-4 → 1e-5, matching the evolved
                                        # arm's log-η gene (soft bounds need η ≪ B)
        "a_minus": (0.25, 2.0),
        "baseline_trials": (2.0, 50.0),
    },
    "perturbation": {
        "tau_elig": (100.0, 10000.0),   # noise-trace τ_n (floored at 10·Δ = 100 ms anyway)
        "eta": (1e-2, 1e2),
        "tau_prior": (2e3, 1e6),        # forgetting τ (lifetime ≈ 500–1200 s)
        "baseline_trials": (2.0, 50.0),
    },
    "node_perturbation": {
        "tau_pre": (10.0, 200.0),
        "tau_post": (50.0, 2000.0),     # ⟨z⟩ window (np_signal deviation only)
        "tau_elig": (50.0, 10000.0),
        "eta": (1e-5, 1e-1),
        "baseline_trials": (2.0, 50.0),
    },
    "stdp": {
        "tau_pre": (10.0, 200.0),
        "tau_post": (10.0, 200.0),
        "eta": (1e-4, 1e-1),
        "a_minus": (0.25, 2.0),
    },
}

DEFAULTS = {"tau_pre": 20.0, "tau_post": 20.0, "tau_elig": 1000.0, "eta": 0.0,
            "a_minus": 1.0, "tau_prior": 1e5, "k_r": 0.0, "k_s": 0.0, "tau_r": 20.0, "tau_s": 20.0,
            "gamma": 0.0, "tau_c": 30.0, "kappa": 2.0, "k_da": 0.0}
RP_FIELDS = RuleParams._fields
PARAM_NAMES = RP_FIELDS + ("baseline_trials",)


def to_rule_params(table: dict[str, np.ndarray], cfg: ExperimentConfig):
    """{name: [S]} physical values -> (RuleParams of [S] arrays, baseline decay [S]).
    Taus floored at tau_floor_factor·dt, as in genome decoding."""
    S = len(next(iter(table.values())))
    floor = cfg.genome.tau_floor_factor * cfg.dt
    cols = {}
    for f in RP_FIELDS:
        v = np.asarray(table.get(f, np.full(S, DEFAULTS[f])), np.float32)
        cols[f] = np.maximum(v, floor) if f.startswith("tau") else v
    bt = np.asarray(table.get("baseline_trials",
                              np.full(S, cfg.neuromod.baseline_trials)), np.float64)
    decay = np.where(bt > 0, np.exp(-1.0 / np.maximum(bt, 1e-9)), 0.0).astype(np.float32)
    # baseline_trials 0 = no baseline: decay 0 would make r̄ = last reward, not 0. Refuse.
    if np.any(bt <= 0):
        raise ValueError("search needs baseline_trials > 0 (set neuromod.baseline_trials)")
    return RuleParams(**{f: jnp.asarray(cols[f]) for f in RP_FIELDS}), jnp.asarray(decay)


def sample(rule: str, key: jax.Array, n: int, cfg: ExperimentConfig):
    """n log-uniform samples of the rule's space -> (RuleParams [n], decay [n], table)."""
    space = SPACES[rule]
    u = np.asarray(jax.random.uniform(key, (n, max(len(space), 1))))
    table = {}
    for j, (name, (lo, hi)) in enumerate(space.items()):
        table[name] = np.exp(math.log(lo) + u[:, j] * (math.log(hi) - math.log(lo)))
    if not table:
        table = {"eta": np.zeros(n)}
    if "baseline_trials" not in table:
        table["baseline_trials"] = np.full(n, cfg.neuromod.baseline_trials)
    full = {f: np.asarray(table.get(f, np.full(n, DEFAULTS.get(f, np.nan))), np.float64)
            for f in PARAM_NAMES}
    rp, decay = to_rule_params(full, cfg)
    return rp, decay, full


KEEP = ("reached", "trials_to_criterion", "final_acc", "accuracy", "frac_silent_decisions",
        "acc_responded", "rate_hidden_hz", "net_abs_dw", "outcomes")


PLASTIC_SETS = ("all", "hid_out", "into_out", "upstream")


def restrict_plastic(genome, cfg: ExperimentConfig, which: str):
    """Keep the genome's plastic flags only on a pathway subset:
    hid_out = hidden → output; into_out = every synapse into outputs; upstream = the rest."""
    if which == "all":
        return genome
    H, NI, N = cfg.genome.n_hidden_max, cfg.n_in, cfg.n_neurons
    rows = jnp.arange(cfg.n_pre)[:, None]
    cols = jnp.arange(N)[None, :]
    into_out = jnp.broadcast_to(cols >= H, (cfg.n_pre, N))
    hid_out = into_out & (rows >= NI) & (rows < NI + H)
    mask = {"hid_out": hid_out, "into_out": into_out, "upstream": ~into_out}[which]
    return genome._replace(plastic=genome.plastic & mask)


def make_genome_evaluator(cfg: ExperimentConfig, genome):
    """As make_evaluator, but every lifetime runs the SAME evolved genome (its own
    weights if heritable, else drawn per lifetime) — for testing what a rule can learn
    on a fixed evolved structure."""
    from .rollout import lifetime

    def one(rp, decay, key):
        _, m, _ = lifetime(genome, key, cfg, rp=rp, baseline_decay=decay)
        return {k: m[k] for k in KEEP if k in m}

    over_seeds = jax.vmap(one, in_axes=(None, None, 0))
    return jax.jit(jax.vmap(over_seeds, in_axes=(0, 0, None)))


@functools.lru_cache(maxsize=None)
def make_evaluator(cfg: ExperimentConfig):
    """jit(rp [S], decay [S], keys [K]) -> {metric: [S, K, ...]}. Seed k fixes both the
    network sample and the lifetime randomness, identically for every rule sample."""
    from .rollout import lifetime   # local: rollout imports a lot
    if cfg.genome.decoder != "designed":
        raise ValueError("Stage 1 search runs the designed topology (genome.decoder: designed)")
    rule0 = jnp.zeros(N_RULE_PARAMS)

    def one(rp, decay, key):
        kg, kl = jax.random.split(key)
        g = dsg.build_genome(kg, cfg, rule=rule0)
        _, m, _ = lifetime(g, kl, cfg, rp=rp, baseline_decay=decay)
        return {k: m[k] for k in KEEP if k in m}

    over_seeds = jax.vmap(one, in_axes=(None, None, 0))
    return jax.jit(jax.vmap(over_seeds, in_axes=(0, 0, None)))


def evaluate(evaluator, rp: RuleParams, decay, keys, chunk: int):
    """Run S samples × K seeds in sample-chunks of `chunk` (fixed shape: one compile;
    the last chunk is padded by repeating sample 0 and the padding dropped)."""
    S = decay.shape[0]
    out = []
    for lo in range(0, S, chunk):
        idx = np.arange(lo, lo + chunk)
        idx = np.where(idx < S, idx, 0)
        sub = jax.tree_util.tree_map(lambda x: x[idx], rp)
        res = evaluator(sub, decay[idx], keys)
        n = min(chunk, S - lo)
        out.append(jax.tree_util.tree_map(lambda x: np.asarray(x)[:n], res))
    return {k: np.concatenate([o[k] for o in out]) for k in out[0]}


def summarise(res: dict, n_trials: int) -> dict:
    """Per-sample summary over seeds (axis 1). Median trials-to-criterion counts
    non-reaching lifetimes as n_trials (so it is ≥ the true median, never flattering)."""
    ttc = np.where(res["reached"] > 0, res["trials_to_criterion"], n_trials)
    s = {
        "reach_frac": res["reached"].mean(1),
        "median_ttc": np.median(ttc, 1),
        "final_acc": res["final_acc"].mean(1),
        "accuracy": res["accuracy"].mean(1),
    }
    for k in ("frac_silent_decisions", "acc_responded", "rate_hidden_hz", "net_abs_dw"):
        if k in res:
            s[k] = res[k].mean(1)
    return s


def best_index(summary: dict) -> int:
    """Selection: highest reach fraction; ties broken by final accuracy, then speed."""
    order = np.lexsort((summary["median_ttc"], -summary["final_acc"], -summary["reach_frac"]))
    return int(order[0])

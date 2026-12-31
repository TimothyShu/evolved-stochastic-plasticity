"""
genome/direct.py — Direct (padded, fixed-capacity) encoding.

    random_genome(key, cfg) -> Genome
    decode(genome, key, cfg) -> Phenotype

Layout
------
Neurons: N = n_hidden_max + n_out slots; outputs are the last n_out (always
active, excitatory). Weight-like arrays are [n_pre, N] with the presynaptic axis
ordered (input channels ‖ neurons): row i < n_in is input channel i, row n_in+j
is neuron j.

Heritability (validity control, plan §6 Stage 2)
------------------------------------------------
Heritable: topology (active, edge_mask), E/I types (⇒ synaptic signs, Dale's
law), positions, per-synapse plasticity flags, rule meta-parameters.
Weights: heritable only if cfg.genome.inherit_weights. Otherwise `decode` draws
magnitudes from a fixed, non-heritable |N(0, w_init_std)| every lifetime and the
`w` field is ignored (and not mutated), so no weight information can be
smuggled through the init distribution. Signs remain inherited via E/I type —
structural information, declared as such.

Firewall (plan §4)
------------------
plastic_mask = genome.plastic ∧ connected ∧ ¬grounding. Grounding rows (the
reward/interoceptive input channels) are excluded by construction, so no genome
and no rule can make them plastic.
"""

from __future__ import annotations

from typing import NamedTuple

import math

import jax
import jax.numpy as jnp

from ..config import ExperimentConfig, adaptation_jump
from ..plasticity import RuleParams

N_RULE_PARAMS = 14  # tau_pre, tau_post, tau_elig, eta, a_minus, tau_prior, k_r, k_s, tau_r,
                    # tau_s, gamma, tau_c, kappa, k_da — normalised to [0, 1]
N_PRE_DA = 13       # genes that existed before k_da (own streams)
N_PRE_SNR = 10      # genes that existed before the credit_snr genes (own streams)
N_LEGACY_RULE = 5   # genes that existed before tau_prior; their RNG streams are kept unchanged
N_PRE_META = 6      # genes that existed before metaplasticity (own streams, likewise)


class Genome(NamedTuple):
    active: jnp.ndarray     # [N] bool
    inhib: jnp.ndarray      # [N] bool — Dale's law type (True = inhibitory)
    position: jnp.ndarray   # [N, 2] in [0, 1]² (wiring cost; spatial decoder later)
    edge_mask: jnp.ndarray  # [n_pre, N] bool
    plastic: jnp.ndarray    # [n_pre, N] bool — heritable plasticity flag
    w: jnp.ndarray          # [n_pre, N] magnitudes (used iff inherit_weights)
    rule: jnp.ndarray       # [N_RULE_PARAMS] in [0, 1]


class Phenotype(NamedTuple):
    w0: jnp.ndarray            # [n_pre, N] initial magnitudes, exactly 0 off-edge
    sign_pre: jnp.ndarray      # [n_pre] Dale sign of each presynaptic source (+1 inputs)
    plastic_mask: jnp.ndarray  # [n_pre, N] bool — the firewall
    active: jnp.ndarray        # [N] bool
    rp: RuleParams
    delta_theta: jnp.ndarray   # [N] per-spike threshold jump (v_th units); 0 = LIF
    w_std: jnp.ndarray         # [n_pre, N] birth std per synapse (matched-forgetting target)


# ── index helpers ────────────────────────────────────────────────────────────

def hidden_slots(cfg: ExperimentConfig) -> jnp.ndarray:
    return jnp.arange(cfg.n_neurons) < cfg.genome.n_hidden_max


def output_slots(cfg: ExperimentConfig) -> jnp.ndarray:
    return ~hidden_slots(cfg)


def grounding_rows(cfg: ExperimentConfig) -> jnp.ndarray:
    """[n_pre] bool: reward/interoceptive input channels (never plastic)."""
    start = cfg.n_obs * cfg.io.in_pop
    idx = jnp.arange(cfg.n_pre)
    return (idx >= start) & (idx < cfg.n_in)


def pre_active(genome: Genome, cfg: ExperimentConfig) -> jnp.ndarray:
    return jnp.concatenate([jnp.ones(cfg.n_in, bool), genome.active])


def da_columns(cfg: ExperimentConfig) -> jnp.ndarray:
    """[N] bool: the dopamine pool's columns."""
    from ..neuromod import da_slots
    return da_slots(cfg)


def da_innate(cfg: ExperimentConfig) -> jnp.ndarray:
    """[n_pre, N] bool: the innate grounding → pool block (neuromod.da_reward_w > 0)."""
    return grounding_rows(cfg)[:, None] & da_columns(cfg)[None, :]


def allowed_edges(cfg: ExperimentConfig):
    """[n_pre, N] bool of slots the architecture permits, or None if all are allowed
    (genome.input_to_out = False forbids input → output; out_projects = False forbids
    every edge from an output neuron)."""
    gc = cfg.genome
    if gc.topology == "lattice":   # local ∪ shortcut slots (global priors applied there)
        from . import lattice
        return lattice.allowed(cfg)
    innate = cfg.neuromod.da_reward_w > 0
    if gc.input_to_out and gc.out_projects and not innate:
        return None
    H = gc.n_hidden_max
    pre = jnp.arange(cfg.n_pre)[:, None]
    cols = jnp.arange(cfg.n_neurons)[None, :] >= H
    ok = jnp.ones((cfg.n_pre, cfg.n_neurons), bool)
    if not gc.input_to_out:
        ok = ok & ~((pre < cfg.n_in) & cols)
    if not gc.out_projects:
        ok = ok & ~(pre >= cfg.n_in + H)
    if innate:   # no evolvable input → pool edge (the grounding block is set in decode)
        ok = ok & ~((pre < cfg.n_in) & da_columns(cfg)[None, :])
    return ok


def connected(genome: Genome, cfg: ExperimentConfig) -> jnp.ndarray:
    """[n_pre, N] bool: edges whose both endpoints are active (and the slot is allowed)."""
    c = genome.edge_mask & pre_active(genome, cfg)[:, None] & genome.active[None, :]
    allowed = allowed_edges(cfg)
    return c if allowed is None else c & allowed


# ── structural invariant (ported from ctrnn_evo.prune_isolated) ─────────────

def prune_isolated(genome: Genome, cfg: ExperimentConfig) -> Genome:
    """Deactivate hidden neurons lacking an in-edge or out-edge (self-loops don't
    count) from another active node, iterated to a fixed point — removing one
    neuron can orphan its neighbours (ctrnn_evo's single pass missed this
    cascade). Then clear dead edges."""
    hidden = hidden_slots(cfg)
    not_self = ~jnp.eye(cfg.n_pre, cfg.n_neurons, k=-cfg.n_in, dtype=bool)

    def prune_once(active):
        g = genome._replace(active=active)
        conn = connected(g, cfg) & not_self
        has_in = jnp.any(conn, axis=0)
        has_out = jnp.any(conn[cfg.n_in:, :], axis=1)
        return active & ((has_in & has_out) | ~hidden)

    def cond(s):
        prev, cur = s
        return jnp.any(prev != cur)

    def body(s):
        _, cur = s
        return cur, prune_once(cur)

    _, active = jax.lax.while_loop(cond, body, (genome.active, prune_once(genome.active)))
    g = genome._replace(active=active)
    return g._replace(edge_mask=connected(g, cfg))


def random_genome(key: jax.Array, cfg: ExperimentConfig) -> Genome:
    gc = cfg.genome
    N, n_pre = cfg.n_neurons, cfg.n_pre
    k = jax.random.split(key, 7)

    perm = jax.random.permutation(k[0], gc.n_hidden_max)
    hidden_on = jnp.zeros(gc.n_hidden_max, bool).at[perm[: gc.init_hidden_active]].set(True)
    active = jnp.concatenate([hidden_on, jnp.ones(gc.n_out, bool)])

    inhib = (jax.random.uniform(k[1], (N,)) < gc.frac_inhibitory) & hidden_slots(cfg)
    position = jax.random.uniform(k[2], (N, 2))
    w = jnp.abs(jax.random.normal(k[3], (n_pre, N))) * gc.w_init_std
    edge_mask = jax.random.uniform(k[4], (n_pre, N)) < gc.init_edge_density
    plastic = jnp.ones((n_pre, N), bool)
    if gc.init_plastic_frac < 1.0:   # own fold: the other genome fields are unchanged
        plastic = jax.random.uniform(jax.random.fold_in(k[4], 0x504C), (n_pre, N)) < gc.init_plastic_frac
    # tau_prior gene from the (previously unused) k[6], so the first five genes —
    # and every pre-forgetting run — are bit-identical to before.
    rule = jnp.concatenate([jax.random.uniform(k[5], (N_LEGACY_RULE,)),
                            jax.random.uniform(k[6], (N_PRE_META - N_LEGACY_RULE,)),
                            jax.random.uniform(jax.random.fold_in(k[6], 0x4D45),
                                               (N_PRE_SNR - N_PRE_META,)),
                            jax.random.uniform(jax.random.fold_in(k[6], 0x534E),
                                               (N_PRE_DA - N_PRE_SNR,)),
                            jax.random.uniform(jax.random.fold_in(k[6], 0x4441),
                                               (N_RULE_PARAMS - N_PRE_DA,))])

    if gc.topology == "lattice":   # own key folds: the free-topology streams are untouched
        from . import lattice
        position = lattice.positions(cfg)
        local = lattice.local_mask(cfg)
        io = jnp.zeros_like(local).at[: cfg.n_in].set(True).at[:, gc.n_hidden_max:].set(True)
        dens = jnp.where(io, gc.init_edge_density, gc.lattice_local_density)
        u = jax.random.uniform(jax.random.fold_in(k[4], 0x4C41), (n_pre, N))
        edge_mask = (local & (u < dens)) | lattice.pick_n(
            jax.random.fold_in(k[4], 0x5343), lattice.shortcut_mask(cfg), gc.lattice_init_shortcuts)

    if cfg.neuromod.da_reward_w > 0:   # the pool is born a pure reward relay
        edge_mask = edge_mask & ~da_columns(cfg)[None, :]
    g = Genome(active, inhib, position, edge_mask, plastic, w, rule)
    g = g._replace(edge_mask=connected(g, cfg))
    if gc.topology == "lattice":
        return g
    g = prune_isolated(g, cfg)
    if cfg.neuromod.da_reward_w > 0:   # the innate wiring is not in edge_mask: keep the pool alive
        g = g._replace(active=g.active | da_columns(cfg))
    return g


# ── decode ───────────────────────────────────────────────────────────────────

def _log_interp(u, lo, hi):
    return jnp.exp(jnp.log(lo) + u * (jnp.log(hi) - jnp.log(lo)))


def decode_rule(rule: jnp.ndarray, cfg: ExperimentConfig) -> RuleParams:
    """Map normalised genes to physical units; evolved taus clipped to ≥ floor·dt."""
    gc = cfg.genome
    floor = gc.tau_floor_factor * cfg.dt
    u = jnp.clip(rule, 0.0, 1.0)
    tau_pre = jnp.maximum(_log_interp(u[0], *gc.tau_trace_range), floor)
    tau_post = jnp.maximum(_log_interp(u[1], *gc.tau_trace_range), floor)
    tau_elig = jnp.maximum(_log_interp(u[2], *gc.tau_elig_range), floor)
    eta = (_log_interp(u[3], *gc.eta_range) if gc.eta_scale == "log"
           else gc.eta_range[0] + u[3] * (gc.eta_range[1] - gc.eta_range[0]))
    a_minus = 2.0 * u[4]
    tau_prior = jnp.maximum(_log_interp(u[5], *gc.tau_prior_range), floor)
    if u.shape[-1] < N_PRE_SNR:   # genome saved before metaplasticity genes existed
        return RuleParams(tau_pre, tau_post, tau_elig, eta, a_minus, tau_prior)
    klo, khi = gc.meta_k_range
    k_r, k_s = klo + u[6] * (khi - klo), klo + u[7] * (khi - klo)
    tau_r, tau_s = _log_interp(u[8], *gc.meta_tau_range), _log_interp(u[9], *gc.meta_tau_range)
    if u.shape[-1] < N_PRE_DA:
        return RuleParams(tau_pre, tau_post, tau_elig, eta, a_minus, tau_prior, k_r, k_s, tau_r, tau_s)
    glo, ghi = gc.meta_gamma_range
    gamma = glo + u[10] * (ghi - glo)
    tau_c = _log_interp(u[11], *gc.meta_tau_c_range)
    klo2, khi2 = gc.meta_kappa_range
    kappa = klo2 + u[12] * (khi2 - klo2)
    if u.shape[-1] < N_RULE_PARAMS:
        return RuleParams(tau_pre, tau_post, tau_elig, eta, a_minus, tau_prior, k_r, k_s, tau_r, tau_s,
                          gamma, tau_c, kappa)
    dlo, dhi = gc.da_k_range
    k_da = dlo + u[13] * (dhi - dlo)
    return RuleParams(tau_pre, tau_post, tau_elig, eta, a_minus, tau_prior, k_r, k_s, tau_r, tau_s,
                      gamma, tau_c, kappa, k_da)


def decode(genome: Genome, key: jax.Array, cfg: ExperimentConfig) -> Phenotype:
    gc = cfg.genome
    conn = connected(genome, cfg)
    designed = gc.decoder == "designed"
    if designed:
        from . import designed as dsg   # local: designed imports this module
        w_std = dsg.weight_std(genome, cfg)
    else:
        w_std = jnp.full(genome.w.shape, gc.w_init_std, jnp.float32)
    if gc.inherit_weights:
        w0 = genome.w
    elif designed:
        w0 = jnp.abs(jax.random.normal(key, genome.w.shape)) * w_std
        if gc.design_go_fixed:
            w0 = jnp.where(dsg.go_block(cfg), w_std * math.sqrt(2.0 / math.pi), w0)
    else:
        w0 = jnp.abs(jax.random.normal(key, genome.w.shape)) * gc.w_init_std
    w0 = jnp.clip(w0, 0.0, cfg.plasticity.w_max) * conn
    if cfg.neuromod.da_reward_w > 0:   # innate reward → pool wiring (grounding rows are frozen below)
        w0 = jnp.where(da_innate(cfg), cfg.neuromod.da_reward_w, w0)

    # Dale's law: sign is per presynaptic source, so it is a vector, not a matrix.
    # Connectivity needs no separate array: w0 is 0 off-edge and plastic_mask is
    # False there, so non-edges stay exactly 0 for the whole lifetime.
    sign_pre = jnp.concatenate([jnp.ones(cfg.n_in), jnp.where(genome.inhib, -1.0, 1.0)])

    plastic_mask = genome.plastic & conn & ~grounding_rows(cfg)[:, None]
    if cfg.plasticity.rule == "identity":
        plastic_mask = jnp.zeros_like(plastic_mask)

    # Direct encoding: every neuron adaptive (Stage 0 behaviour). Designed topologies
    # (Stage 1) set a LIF/ALIF mix; Stage 2 makes Δθ a per-neuron gene.
    if designed:
        delta_theta = dsg.delta_theta(cfg)
    else:
        delta_theta = jnp.full(cfg.n_neurons, adaptation_jump(cfg.alif, cfg.dt), jnp.float32)
    if not gc.out_adaptive:   # outputs LIF: no memory of their own
        delta_theta = jnp.where(jnp.arange(cfg.n_neurons) >= cfg.genome.n_hidden_max, 0.0, delta_theta)
    return Phenotype(w0, sign_pre, plastic_mask, genome.active, decode_rule(genome.rule, cfg),
                     delta_theta, w_std)

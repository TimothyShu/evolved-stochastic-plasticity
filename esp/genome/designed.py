"""
genome/designed.py — Hand-designed Stage 1 topology (plan D4), expressed as a Genome
so the rest of the pipeline (decode, rollout, firewall) is unchanged.

Layout (genome.decoder = "designed"):
    hidden slots [0, n_lif)               LIF  (Δθ = 0)
    hidden slots [n_lif, n_hidden_max)    ALIF (Δθ = alif.delta_theta·v_th)
    output slots (last n_out)             LIF  — adaptation would suppress the GO response
    E/I: frac_inhibitory of hidden neurons inhibitory (Dale); outputs excitatory.

Edges (drawn per lifetime from the key — each lifetime is an independent network
sample; weights are redrawn every lifetime anyway):
    every input channel → hidden          with prob design_p_in
    hidden → hidden (no self-loops)       with prob design_p_rec
    hidden → outputs                      with prob design_p_out
    GO input channels → outputs           all (frozen scaffold: outputs fire at GO
                                          from birth; without it r = 0 every trial)
    output → other outputs                if design_wta > 0: frozen mutual inhibition
                                          (outputs then typed inhibitory; they project
                                          nowhere else). Otherwise nothing out of outputs.

Plastic (D4b): every edge except the GO→output scaffold; with design_readout_only,
only hidden→output edges (the reservoir control).

Weight scale per pathway (fan-ins differ ~10×, so one scale can't fit all):
std(w) = w_init_std × scale_pathway × (inh_gain if the source is inhibitory).
The same per-synapse std is the newborn target for matched forgetting.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp

from ..config import ExperimentConfig, adaptation_jump
from .direct import N_RULE_PARAMS, Genome, hidden_slots


def _go_rows(cfg: ExperimentConfig) -> jnp.ndarray:
    """[n_pre] bool: input channels of the GO observation dimension."""
    gc, ip = cfg.genome, cfg.io.in_pop
    idx = jnp.arange(cfg.n_pre)
    if gc.design_go_channel < 0:
        return jnp.zeros(cfg.n_pre, bool)
    lo = gc.design_go_channel * ip
    return (idx >= lo) & (idx < lo + ip)


def _blocks(cfg: ExperimentConfig):
    n_in, N = cfg.n_in, cfg.n_neurons
    hid = hidden_slots(cfg)
    is_in_row = jnp.arange(cfg.n_pre) < n_in
    hid_row = jnp.concatenate([jnp.zeros(n_in, bool), hid])
    out_col = ~hid
    return is_in_row, hid_row, hid, out_col


def build_genome(key: jax.Array, cfg: ExperimentConfig, rule: jnp.ndarray | None = None) -> Genome:
    gc = cfg.genome
    if gc.decoder != "designed":
        raise ValueError("build_genome needs genome.decoder: designed")
    N, n_pre = cfg.n_neurons, cfg.n_pre
    k_in, k_rec, k_out, k_ei, k_rule = jax.random.split(key, 5)
    is_in_row, hid_row, hid_col, out_col = _blocks(cfg)

    u = lambda k: jax.random.uniform(k, (n_pre, N))
    in_hid = is_in_row[:, None] & hid_col[None, :] & (u(k_in) < gc.design_p_in)
    no_self = ~jnp.eye(n_pre, N, k=-cfg.n_in, dtype=bool)
    rec = hid_row[:, None] & hid_col[None, :] & no_self & (u(k_rec) < gc.design_p_rec)
    readout = hid_row[:, None] & out_col[None, :] & (u(k_out) < gc.design_p_out)
    go_out = go_block(cfg)
    edges = in_hid | rec | readout | go_out
    wta = _wta_block(cfg)
    edges = edges | wta

    plastic = readout if gc.design_readout_only else (edges & ~go_out & ~wta)

    n_hid = gc.n_hidden_max
    n_inh = int(round(gc.frac_inhibitory * n_hid))
    perm = jax.random.permutation(k_ei, n_hid)
    inhib_h = jnp.zeros(n_hid, bool).at[perm[:n_inh]].set(True)
    inhib = jnp.concatenate([inhib_h, jnp.full(gc.n_out, gc.design_wta > 0)])

    if rule is None:
        rule = jax.random.uniform(k_rule, (N_RULE_PARAMS,))
    return Genome(active=jnp.ones(N, bool), inhib=inhib, position=jnp.zeros((N, 2)),
                  edge_mask=edges, plastic=plastic, w=jnp.zeros((n_pre, N)), rule=rule)


def go_block(cfg: ExperimentConfig) -> jnp.ndarray:
    """[n_pre, N] GO input → output scaffold edges (split: channel i → output i mod n_out)."""
    _, _, _, out_col = _blocks(cfg)
    blk = _go_rows(cfg)[:, None] & out_col[None, :]
    if cfg.genome.design_go_split:
        n_out = cfg.genome.n_out
        ch = jnp.arange(cfg.n_pre) % n_out
        col = jnp.arange(cfg.n_neurons) - (cfg.n_neurons - n_out)
        blk = blk & (ch[:, None] == col[None, :])
    return blk


def _wta_block(cfg: ExperimentConfig) -> jnp.ndarray:
    """[n_pre, N] output → other-output edges (empty when design_wta == 0)."""
    if cfg.genome.design_wta <= 0:
        return jnp.zeros((cfg.n_pre, cfg.n_neurons), bool)
    _, hid_row, hid_col, out_col = _blocks(cfg)
    out_row = jnp.concatenate([jnp.zeros(cfg.n_in, bool), ~hid_col])
    no_self = ~jnp.eye(cfg.n_pre, cfg.n_neurons, k=-cfg.n_in, dtype=bool)
    return out_row[:, None] & out_col[None, :] & no_self


def delta_theta(cfg: ExperimentConfig) -> jnp.ndarray:
    """[N] per-spike threshold jump: LIF hidden, ALIF hidden, LIF outputs."""
    gc = cfg.genome
    jump = adaptation_jump(cfg.alif, cfg.dt)
    idx = jnp.arange(cfg.n_neurons)
    alif = (idx >= gc.design_n_lif) & (idx < gc.n_hidden_max)
    return jnp.where(alif, jump, 0.0).astype(jnp.float32)


def weight_std(genome: Genome, cfg: ExperimentConfig) -> jnp.ndarray:
    """[n_pre, N] birth std per synapse (also the matched-forgetting target)."""
    gc = cfg.genome
    is_in_row, hid_row, hid_col, out_col = _blocks(cfg)
    go = go_block(cfg)
    scale = jnp.where(is_in_row[:, None] & hid_col[None, :], gc.design_scale_in, 0.0)
    scale = jnp.where(hid_row[:, None] & hid_col[None, :], gc.design_scale_rec, scale)
    scale = jnp.where(hid_row[:, None] & out_col[None, :], gc.design_scale_out, scale)
    scale = jnp.where(go, gc.design_scale_go, scale)
    inh_row = jnp.concatenate([jnp.zeros(cfg.n_in, bool), genome.inhib])
    scale = scale * jnp.where(inh_row, gc.design_inh_gain, 1.0)[:, None]
    scale = jnp.where(_wta_block(cfg), gc.design_wta, scale)
    return gc.w_init_std * scale

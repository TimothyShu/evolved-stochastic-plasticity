"""
genome/lattice.py — Layered-lattice topology prior for the direct encoding (Stage 2b).

The hidden slots form `lattice_layers` square grids of side `lattice_side`
(n_hidden_max = layers·side²; hidden slot j sits in layer j // side², at grid cell
(j mod side², row-major)). Layer indices: inputs −1, hidden 0 … L−1, outputs L.

Edge classes (static masks over [n_pre, N], computed once per config):

  local     — inputs → layer 0 (all pairs);
              layer a → layer a (lattice_recurrent; Chebyshev grid distance ≤ r, no self);
              layer a → layer a+1 (lattice_feedforward; distance ≤ r);
              layer a → layer a−1 (lattice_feedback; distance ≤ r);
              layer L−1 → outputs (all pairs).
  shortcut  — every forward edge that skips at least one layer: inputs → layer ≥ 1,
              inputs → outputs, layer a → layer b ≥ a+2, layer a ≤ L−2 → outputs.
              At most `lattice_max_shortcuts` may exist (hard cap, enforced after every
              mutation), and evo.shortcut_frac charges for each one.

Anything else (non-local same/adjacent-layer edges, backward skips, every edge FROM
an output) is forbidden. The genome's global priors still apply on top
(genome.input_to_out = False removes input → output shortcuts).
"""

from __future__ import annotations

import numpy as np

import jax
import jax.numpy as jnp

_CACHE: dict = {}


def enabled(cfg) -> bool:
    return cfg.genome.topology == "lattice"


def _layers_and_cells(cfg):
    """Per pre row and per post column: (layer, grid row, grid col); −1 cells off-grid."""
    gc = cfg.genome
    L, s, H = gc.lattice_layers, gc.lattice_side, gc.n_hidden_max
    j = np.arange(cfg.n_neurons)
    hidden = j < H
    layer_n = np.where(hidden, j // (s * s), L)
    cell = np.where(hidden, j % (s * s), -1)
    row_n = np.where(hidden, cell // s, -1)
    col_n = np.where(hidden, cell % s, -1)
    layer_p = np.concatenate([np.full(cfg.n_in, -1), layer_n])
    row_p = np.concatenate([np.full(cfg.n_in, -1), row_n])
    col_p = np.concatenate([np.full(cfg.n_in, -1), col_n])
    return (layer_p, row_p, col_p), (layer_n, row_n, col_n)


def masks(cfg):
    """(local, shortcut) as numpy bool [n_pre, N], already intersected with the global
    architecture priors. Cached per config (configs are frozen and hashable)."""
    if cfg in _CACHE:
        return _CACHE[cfg]
    gc = cfg.genome
    L, r = gc.lattice_layers, gc.lattice_radius
    (lp, rp, cp), (ln, rn, cn) = _layers_and_cells(cfg)
    lp, rp, cp = lp[:, None], rp[:, None], cp[:, None]
    ln, rn, cn = ln[None, :], rn[None, :], cn[None, :]

    hid_p, hid_n = (lp >= 0) & (lp < L), (ln >= 0) & (ln < L)
    near = np.maximum(np.abs(rp - rn), np.abs(cp - cn)) <= r
    hh = hid_p & hid_n & near
    self_edge = np.arange(cfg.n_pre)[:, None] - cfg.n_in == np.arange(cfg.n_neurons)[None, :]

    local = (lp == -1) & (ln == 0)
    local |= (lp == L - 1) & (ln == L)
    if gc.lattice_recurrent:
        local |= hh & (ln == lp) & ~self_edge
    if gc.lattice_feedforward:
        local |= hh & (ln == lp + 1)
    if gc.lattice_feedback:
        local |= hh & (ln == lp - 1)
    shortcut = (ln >= lp + 2) & (lp < L)   # forward skips; outputs (layer L) never project

    if not gc.input_to_out:
        io = (lp == -1) & (ln == L)
        local, shortcut = local & ~io, shortcut & ~io
    out = (local, shortcut)
    _CACHE[cfg] = out
    return out


def allowed(cfg) -> jnp.ndarray:
    local, shortcut = masks(cfg)
    return jnp.asarray(local | shortcut)


def local_mask(cfg) -> jnp.ndarray:
    return jnp.asarray(masks(cfg)[0])


def shortcut_mask(cfg) -> jnp.ndarray:
    return jnp.asarray(masks(cfg)[1])


def positions(cfg) -> jnp.ndarray:
    """[N, 2] grid coordinates in [0, 1]² for hidden slots (layers share the plane);
    outputs at the centre. Informational only — the lattice decides wiring, not these."""
    gc = cfg.genome
    s = gc.lattice_side
    _, (ln, rn, cn) = _layers_and_cells(cfg)
    denom = max(s - 1, 1)
    pos = np.stack([rn / denom, cn / denom], axis=1).astype(np.float32)
    pos[ln == gc.lattice_layers] = 0.5
    return jnp.asarray(pos)


def pick_n(key, eligible, n):
    """n positions chosen uniformly without replacement from `eligible` (n may be traced)."""
    noise = jnp.where(eligible, jax.random.uniform(key, eligible.shape), -1.0)
    order = jnp.argsort(-noise.ravel())
    take = jnp.arange(order.shape[0]) < n
    chosen = jnp.zeros(order.shape, bool).at[order].set(take)
    return chosen.reshape(eligible.shape) & eligible


def cap_shortcuts(key, edge_mask, cfg):
    """Drop random shortcut edges until at most lattice_max_shortcuts remain."""
    sc = edge_mask & shortcut_mask(cfg)
    excess = jnp.maximum(jnp.sum(sc) - cfg.genome.lattice_max_shortcuts, 0)
    return edge_mask & ~pick_n(key, sc, excess)


def n_shortcuts(edge_mask, cfg) -> jnp.ndarray:
    return jnp.sum(edge_mask & shortcut_mask(cfg))

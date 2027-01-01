"""
plasticity.py — Online weight updates inside the lifetime scan.

    init_traces(cfg) -> traces
    update(traces, pre, post, modulator, w, noise, rp, cfg) -> (traces, dw)
    apply(w, dw, plastic_mask, cfg) -> w

The rule is a deterministic function of its inputs; stochasticity enters only
through the `noise` array, sampled by the rollout scan from the carried key.
`noise=None` (when cfg.plasticity.noise_sigma == 0) skips the N² draw entirely.

The firewall (plan §4) lives in `apply`: dw is multiplied by `plastic_mask`
before it touches w, so frozen entries (grounding pathway, non-edges) are
bit-identical across the whole lifetime regardless of what the rule computes.

Weights are non-negative magnitudes; Dale's sign is applied downstream by the
phenotype, so LTP on an inhibitory synapse strengthens inhibition.

Rules
-----
identity      dw = 0 (Stage 0).
three_factor  Spike-native pair-based STDP feeding an eligibility trace, gated
              by the third factor m (Stage 1):
                  x̃_pre = d_pre·x_pre,  x̃_post = d_post·x_post   (decay to now)
                  stdp    = x̃_pre ⊗ post − a_minus · pre ⊗ x̃_post   (window e^(−Δt/τ))
                  x_pre  <- x̃_pre + pre,  x_post <- x̃_post + post
                  e      <- d_e·e + stdp
                  dw      = η·m·e  (+ σ·√dt·ξ,  ξ ~ N(0, 1))
              Noise std scales as √dt so σ is a per-√ms diffusion coefficient
              and the weight random walk is dt-invariant.
stdp          Pure pair-based STDP — no eligibility trace, no third factor:
                  dw = η·stdp
              Same x_pre/x_post traces and window (τ_pre, τ_post, a_minus); τ_elig is
              unused and the modulator is ignored, so learning is purely local and
              unsupervised. Carries no [n_pre, N] trace (cheaper). Note η is not
              comparable across rules: three_factor applies η to an accumulated
              trace (~τ_elig/dt pairings), stdp to each step's pairings.
              Net drift for uncorrelated firing ∝ τ_pre − a_minus·τ_post, so additive
              STDP is stable only if a_minus·τ_post > τ_pre (Song et al. 2000).
node_perturbation  Neuron-noise reinforcement (Fiete & Seung 2006; Miconi 2017). The rollout
              adds σ·√dt·ξ_j(t) to each neuron's membrane input; per substep
                  x_pre <- d_pre·x_pre + pre            (filtered presynaptic activity)
                  d_j    = ξ_j            (np_signal noise)   or
                           z_j − ⟨z_j⟩    (np_signal deviation; ⟨z⟩ = EMA over τ_post)
                  e     <- d_e·e + x_pre ⊗ d
                  dw     = η·m·e
              With δ = r − r̄, E[δ·e_ij] follows ∂R/∂w_ij: credit goes to synapses whose
              post neuron's exploratory deviation co-occurred with better-than-expected
              reward, and averages out for neurons that did not affect the outcome.
              Every term is local to the synapse except the broadcast δ.
perturbation  Weight-perturbation reinforcement (REINFORCE; Williams 1992, Seung 2003).
              The forgetting noise doubles as exploration. Per env step k (Δ = dt·substeps):
                  w += η·δ_k·n            credit perturbations in effect during step k
                  w  = forget(w) (+kick)  new kick b·ξ, first felt in step k+1
                  n  = λ·n + b·ξ          leaky trace of applied kicks, λ = e^(−Δ/τ_n)
              With δ = r − r̄,  E[δ·ε] = Σ_ε·∇R: on average a reward-gradient step.
              τ_n is the τ_elig gene (floored at 10·Δ); it should match the reward
              baseline (neuromod.baseline_tau), since δ only reports change relative
              to r̄. No STDP: x_pre/x_post unused; `Traces.elig` holds n. Requires
              plasticity.forgetting with noise. SNR per synapse ~ 1/N_syn (Werfel et
              al. 2005), so it slows with network size.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax.numpy as jnp

from .config import ExperimentConfig


class RuleParams(NamedTuple):
    """Decoded (physical-unit) rule meta-parameters; evolved, frozen per lifetime."""
    tau_pre: jnp.ndarray
    tau_post: jnp.ndarray
    tau_elig: jnp.ndarray
    eta: jnp.ndarray
    a_minus: jnp.ndarray
    tau_prior: jnp.ndarray   # forgetting time constant (used iff cfg.plasticity.forgetting)
    # metaplasticity (used iff cfg.plasticity.meta; see esp/meta.py). Defaults = neutral.
    k_r: jnp.ndarray = 0.0      # log-step gain on the neuron's reward-when-active rate r̄_j
    k_s: jnp.ndarray = 0.0      # log-step gain on global surprise S = EMA|δ|
    tau_r: jnp.ndarray = 20.0   # r̄_j EMA time constant (trials)
    tau_s: jnp.ndarray = 20.0   # S EMA time constant (trials)
    # credit_snr metaplasticity (v2). Defaults = neutral (γ = 0 → gain 1).
    gamma: jnp.ndarray = 0.0    # exponent on the thresholded credit SNR ρ̃_j
    tau_c: jnp.ndarray = 30.0   # credit-statistics EMA window (trials)
    kappa: jnp.ndarray = 2.0    # noise-floor threshold, z-score units
    # dopamine (Stage 3b): step multiplier on synapses onto the dopamine pool (0 = frozen)
    k_da: jnp.ndarray = 0.0


class Traces(NamedTuple):
    x_pre: jnp.ndarray    # [n_pre]
    x_post: jnp.ndarray   # [N]
    elig: jnp.ndarray     # [n_pre, N]  (shape (0, 0) for identity: nothing carried)
    rise: jnp.ndarray | None = None   # [n_pre, N] first stage, only with plasticity.elig_rise_ms > 0


RULES = ("identity", "three_factor", "stdp", "perturbation", "node_perturbation")


def _stdp_term(x_pre, x_post, pre, post, rp: RuleParams):
    """Pair-based STDP for this step. Traces must already be decayed to the current
    step and must NOT yet include this step's spikes, so a pre→post gap of Δt steps
    contributes exactly e^(−Δt·dt/τ_pre) (LTP) and post→pre −a₋·e^(−Δt·dt/τ_post) (LTD);
    same-step coincidences contribute nothing. (Using undecayed traces would shift
    the window by one step — an O(dt/τ) gain error.)"""
    return jnp.outer(x_pre, post) - rp.a_minus * jnp.outer(pre, x_post)


def init_traces(cfg: ExperimentConfig) -> Traces:
    rule = cfg.plasticity.rule
    empty = jnp.zeros((0, 0), jnp.float32)
    if rule in ("identity", "perturbation"):
        z = jnp.zeros((0,), jnp.float32)
        noise_trace = jnp.zeros((cfg.n_pre, cfg.n_neurons), jnp.float32) if rule == "perturbation" else empty
        return Traces(z, z, noise_trace)
    return Traces(
        x_pre=jnp.zeros(cfg.n_pre, jnp.float32),
        x_post=jnp.zeros(cfg.n_neurons, jnp.float32),
        elig=(jnp.zeros((cfg.n_pre, cfg.n_neurons), jnp.float32)
              if rule in ("three_factor", "node_perturbation") else empty),
        rise=(jnp.zeros((cfg.n_pre, cfg.n_neurons), jnp.float32)
              if cfg.plasticity.elig_rise_ms > 0 else None),
    )


def update(
    traces: Traces,
    pre: jnp.ndarray,           # [n_pre]
    post: jnp.ndarray,          # [N]
    modulator: jnp.ndarray,     # scalar third factor
    w: jnp.ndarray,             # [n_pre, N] (unused by current rules; weight-dependent rules)
    noise: jnp.ndarray | None,  # [n_pre, N] standard normal, or None
    rp: RuleParams,
    cfg: ExperimentConfig,
    node_noise: jnp.ndarray | None = None,   # [N] ξ this step (node_perturbation)
    post_gain: jnp.ndarray | None = None,    # [N] per-post-neuron step multiplier (metaplasticity)
) -> tuple[Traces, jnp.ndarray]:
    rule = cfg.plasticity.rule
    if rule in ("identity", "perturbation"):   # perturbation learns per env step (credit_noise)
        dw = jnp.zeros_like(w)
    elif rule == "three_factor":
        dt = cfg.dt
        d_pre, d_post, d_e = (jnp.exp(-dt / t) for t in (rp.tau_pre, rp.tau_post, rp.tau_elig))
        x_pre, x_post = d_pre * traces.x_pre, d_post * traces.x_post   # decayed to now
        stdp = _stdp_term(x_pre, x_post, pre, post, rp)
        traces = Traces(x_pre=x_pre + pre, x_post=x_post + post, elig=d_e * traces.elig + stdp)
        dw = rp.eta * modulator * traces.elig
        if post_gain is not None:
            dw = dw * post_gain[None, :]
    elif rule == "node_perturbation":
        dt = cfg.dt
        d_pre, d_post, d_e = (jnp.exp(-dt / t) for t in (rp.tau_pre, rp.tau_post, rp.tau_elig))
        x_pre = d_pre * traces.x_pre + pre
        mean = d_post * traces.x_post + (1.0 - d_post) * post    # ⟨z⟩, spikes per step
        dev = node_noise if cfg.plasticity.np_signal == "noise" else post - mean
        new = jnp.outer(x_pre, dev)
        rise = traces.rise
        if cfg.plasticity.elig_rise_ms > 0:   # coincidences enter e gradually, area unchanged
            d_r = math.exp(-dt / cfg.plasticity.elig_rise_ms)
            new, rise = (1.0 - d_r) * rise, d_r * rise + new
        traces = Traces(x_pre=x_pre, x_post=mean, elig=d_e * traces.elig + new, rise=rise)
        dw = rp.eta * modulator * traces.elig
        if post_gain is not None:
            dw = dw * post_gain[None, :]
    elif rule == "stdp":
        dt = cfg.dt
        d_pre, d_post = jnp.exp(-dt / rp.tau_pre), jnp.exp(-dt / rp.tau_post)
        x_pre, x_post = d_pre * traces.x_pre, d_post * traces.x_post
        stdp = _stdp_term(x_pre, x_post, pre, post, rp)
        traces = traces._replace(x_pre=x_pre + pre, x_post=x_post + post)
        dw = rp.eta * stdp
    else:
        raise ValueError(f"unknown plasticity rule '{rule}'")

    if noise is not None and not cfg.plasticity.forgetting:
        dw = dw + cfg.plasticity.noise_sigma * math.sqrt(cfg.dt) * noise
    return traces, dw


def soft_bound(w_std: jnp.ndarray, cfg: ExperimentConfig) -> jnp.ndarray:
    """Per-synapse soft-bound ceiling B = min(factor·√(2/π)·w_std, w_max) (B/2 = birth mean
    when factor = 2)."""
    pc = cfg.plasticity
    B = jnp.minimum(pc.soft_bound_factor * math.sqrt(2.0 / math.pi) * w_std, pc.w_max)
    return jnp.maximum(B, 1e-12)   # off-edge w_std = 0: keep the division finite


def apply(w: jnp.ndarray, dw: jnp.ndarray, plastic_mask: jnp.ndarray, cfg: ExperimentConfig,
          B: jnp.ndarray | None = None) -> jnp.ndarray:
    """Firewall: only plastic_mask entries can change; result clipped to [0, w_max].

    bounds "soft" (B required, see soft_bound): Δw ← Δw·(B − w)⁺/B if Δw > 0, Δw·w/B if
    Δw < 0. Depression shrinks w geometrically (never below 0 for |Δw| ≤ B), so nothing
    is truncated; a synapse born above B can only depress until it is back in [0, B].
    E[Δw_eff] = 0 at w* = B·E[Δw⁺]/(E[Δw⁺] + E[Δw⁻]) = B/2 whenever E[Δw] = 0."""
    if cfg.plasticity.bounds == "soft":
        if B is None:
            raise ValueError("bounds 'soft' needs the per-synapse ceiling B (plasticity.soft_bound)")
        dw = jnp.where(dw > 0, dw * jnp.maximum(B - w, 0.0), dw * w) / B
    w_new = jnp.clip(w + dw, 0.0, cfg.plasticity.w_max)
    return jnp.where(plastic_mask, w_new, w)


def forget_coeffs(rp: RuleParams, cfg: ExperimentConfig, interval: float, w_std=None):
    """(a, b) for the reflected AR(1) step over `interval` ms:  w <- |a·w + b·ξ|.
    w_std: per-synapse birth std (designed topologies); default the global w_init_std."""
    a = jnp.exp(-interval / rp.tau_prior)
    if cfg.plasticity.noise_mode == "matched":
        s = cfg.genome.w_init_std if w_std is None else w_std
        b = s * jnp.sqrt(1.0 - a * a)
    else:
        b = jnp.asarray(cfg.plasticity.noise_sigma * math.sqrt(interval))
    return a, b


def _reflect(w: jnp.ndarray, w_max: float) -> jnp.ndarray:
    """Reflect into [0, w_max] (valid while a single step ≪ w_max)."""
    w = jnp.abs(w)
    return w_max - jnp.abs(w_max - w)


def forget(
    w: jnp.ndarray,
    noise: jnp.ndarray | None,
    plastic_mask: jnp.ndarray,
    rp: RuleParams,
    cfg: ExperimentConfig,
    interval: float,
    w0: jnp.ndarray | None = None,
    w_std: jnp.ndarray | None = None,
) -> jnp.ndarray:
    """Forgetting over `interval` ms (firewalled by plastic_mask); target per
    cfg.plasticity.forget_target — see config.PlasticityConfig.

    own_init:  w <- reflect(w0 + a·(w − w0) + b·ξ)       (w0 = this lifetime's birth weights)
    none:      w <- reflect(w + b·ξ)                      (no decay; τ_prior unused)
    newborn (below):
        w <- min(|a·w + b·ξ|, w_max),   a = exp(-interval/τ_prior)

    The AR(1) kernel is symmetric under w -> -w, so its reflection at 0 is Markov
    with stationary law |N(0, b²/(1−a²))| exactly — for "matched", |N(0, w_init_std)|,
    the birth distribution — for ANY interval, not only as interval -> 0. So the
    step can be taken once per env step (the rollout does) with no change to the
    target distribution; the decay is exact at each update, and the only
    approximation is decay/learning interleaving within an interval, O(interval/τ_prior)
    (≤ 1% at the 10·interval floor enforced in config). w_max is a safety rail.
    """
    target = cfg.plasticity.forget_target
    w_max = cfg.plasticity.w_max
    a, b = forget_coeffs(rp, cfg, interval, w_std)
    if target == "newborn":
        w_new = a * w
        if noise is not None:
            w_new = w_new + b * noise
        w_new = jnp.minimum(jnp.abs(w_new), w_max)
    elif target == "own_init":
        w_new = w0 + a * (w - w0)
        if noise is not None:
            w_new = w_new + b * noise
        w_new = _reflect(w_new, w_max)
    elif target == "none":
        w_new = _reflect(w + b * noise, w_max)
    else:
        raise ValueError(f"unknown forget_target '{target}'")
    return jnp.where(plastic_mask, w_new, w)


# ── weight perturbation (rule "perturbation") ───────────────────────────────

def noise_trace_decay(rp: RuleParams, interval: float) -> jnp.ndarray:
    """λ = exp(−Δ/τ_n), τ_n = max(τ_elig gene, 10·Δ) — the trace is only sampled every Δ."""
    return jnp.exp(-interval / jnp.maximum(rp.tau_elig, 10.0 * interval))


def credit_noise(w, noise_trace, modulator, plastic_mask, rp: RuleParams, cfg: ExperimentConfig,
                 B=None):
    """w += η·δ·n on plastic synapses (clipped to [0, w_max])."""
    return apply(w, rp.eta * modulator * noise_trace, plastic_mask, cfg, B)


def update_noise_trace(noise_trace, kick, rp: RuleParams, interval: float):
    """n <- λ·n + kick, where kick = b·ξ is the noise actually applied this env step."""
    return noise_trace_decay(rp, interval) * noise_trace + kick

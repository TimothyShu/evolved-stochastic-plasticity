"""
config.py — Experiment configuration.

One frozen (hashable) dataclass tree, loaded from YAML. An experiment is a
selection of one implementation per module (plan §3) plus hyperparameters.

Units: time in ms, rates in Hz. Membrane potential is dimensionless with the
baseline threshold v_th = 1.

The dt fidelity rule (plan §5) is enforced in ExperimentConfig.__post_init__:
    dt <= tau / 10   for every time constant tau in the system
    t_ref >= dt      (refractory is a duration, not a time constant)
Evolved time constants cannot be checked here; genome.decode clips them to
>= 10·dt instead (see GenomeConfig.tau_floor_factor).
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class ALIFConfig:
    tau_m: float = 20.0     # membrane time constant (ms)
    tau_a: float = 2000.0   # threshold-adaptation time constant (ms); D1 (Stage 0 yaml pins 700)
    t_ref: float = 2.0      # absolute refractory period (ms) — a duration
    v_th: float = 1.0       # baseline threshold (dimensionless)
    # Adaptation strength = per-spike threshold jump Δθ, as a fraction of v_th (D1).
    # θ = v_th + a,  a <- ρ·a + Δθ·v_th·z  (ρ = e^(−dt/τ_a)). Δθ = 0 gives plain LIF.
    # Per-neuron in the phenotype; this is the value for adaptive neurons.
    delta_theta: float | None = None   # default 0.1 when neither field is set
    # Legacy LSNN form (Stage 0 runs): θ = v_th + β·a, a <- ρ·a + (1−ρ)·z — identical
    # dynamics with Δθ·v_th = β(1−ρ). Kept so saved configs with `beta` still load.
    beta: float | None = None


@dataclass(frozen=True)
class IOConfig:
    encoder: str = "poisson"    # obs in [0,1] -> Bernoulli spikes, p = r_max·obs·dt
    decoder: str = "argmax"     # argmax: filtered output traces -> discrete action
                                # counts: per-env-step output spike counts (evidence task)
    in_pop: int = 8             # input channels per observation dimension (population code)
    r_max: float = 100.0        # max input rate (Hz)
    tau_readout: float = 20.0   # output trace filter (ms)
    n_reward_channels: int = 0  # grounding inputs (reward/interoceptive); frozen by plastic_mask
    out_pool: int = 1           # output neurons per action: action a = outputs [a·pool, (a+1)·pool);
                                # decoders sum each pool (population vote). 1 = one neuron/action.
    # How long a reward is presented on the grounding channels (ms). 0 = one env step (the
    # step after the reward; legacy). Only the input pulse is held: fitness still counts
    # each reward once.
    reward_hold_ms: float = 0.0


@dataclass(frozen=True)
class PlasticityConfig:
    rule: str = "identity"      # identity | three_factor | stdp (pure) | perturbation (noise-credit)
                                # | node_perturbation (neuron-noise credit, Fiete & Seung 2006)
    w_max: float = 2.0          # weight-magnitude ceiling (units of v_th jump per spike)
    # Learning-update bounds. hard: w <- clip(w + Δw, 0, w_max). With Dale-signed (≥ 0)
    # weights and zero-mean Δw this ratchets upward whenever w ≲ sd(Δw) (truncated
    # depression; confirmed 17 Dec). soft: depression ∝ w/B, potentiation ∝ (B − w)/B, so
    # the floor is never hit and zero-mean updates revert to B/2 (= the birth mean).
    # B_ij = min(soft_bound_factor·√(2/π)·w_std_ij, w_max); √(2/π)·w_std = birth mean.
    # Applies to learning updates only (forgetting keeps its own reflected walk).
    bounds: str = "hard"        # hard | soft
    soft_bound_factor: float = 2.0
    noise_sigma: float = 0.0    # std of additive weight noise per √ms (0 => no noise drawn)
    # Forgetting (decay to the newborn state). When on, each plastic weight follows a
    # reflected AR(1)/OU process  w <- |a·w + b·ξ|,  a = exp(-Δ/τ_prior)  (τ_prior evolved),
    # applied once per env step (Δ = dt·substeps) — exact for any Δ; see plasticity.forget.
    # noise_mode "matched": b = w_init_std·√(1−a²) — the stationary law is then exactly
    # |N(0, w_init_std)|, the distribution weights are drawn from at birth. An unreinforced
    # synapse becomes statistically indistinguishable from a newborn one.
    # noise_mode "fixed": b = noise_sigma·√Δ (decouples temperature from memory lifetime).
    forgetting: bool = False
    noise_mode: str = "fixed"   # fixed | matched ("matched" requires forget_target "newborn")
    # What an unreinforced plastic synapse forgets TOWARD (all use the per-env-step update):
    #   newborn   decay to the birth DISTRIBUTION: reflected OU, stationary |N(0, w_init_std)|
    #             under "matched" noise. Synapse identity is randomised; population stats fixed.
    #   own_init  decay to this synapse's OWN birth value w0 (its per-lifetime default):
    #             w <- w0 + a·(w − w0) + b·ξ. With noise_sigma 0, a deterministic return.
    #   none      no decay — pure bounded random walk w <- reflect(w + b·ξ) on [0, w_max].
    #             Mean-preserving away from the bounds, but its long-run law is uniform on
    #             [0, w_max] (mean w_max/2 ≫ birth mean): expect slow upward drift.
    forget_target: str = "newborn"
    # Kick distribution for all per-step weight noise (see esp/noise.py):
    # rademacher = packed ±1, ~free; gaussian = exact normal, ~10× the cost on CPU.
    noise_dist: str = "rademacher"
    # node_perturbation: every neuron gets an exploratory input current np_sigma·√dt·ξ_j(t)
    # (ξ ~ N(0,1), v_th units per √ms). Eligibility pairs filtered presynaptic activity with
    # the post neuron's own exploration signal — np_signal "noise": ξ_j itself (exact node
    # perturbation); "deviation": z_j − ⟨z_j⟩, its spikes minus their running mean over
    # τ_post (Miconi 2017 style: no access to the noise needed). Local; δ is the only global.
    np_sigma: float = 0.0
    np_signal: str = "noise"
    # Eligibility rise time (node_perturbation): a pre/post coincidence becomes eligible only
    # gradually, over ~this many ms, before decaying with τ_elig. 0 = at once. Needed when δ
    # rises together with the burst a NEW input causes (navigation with a critic): without it
    # the burst takes the credit due to the earlier action (scripts/diag/credit_overlap.py).
    elig_rise_ms: float = 0.0
    # Metaplasticity (Stage 3, esp/meta.py): each post neuron j scales its own step,
    #   η_j = η · exp(clip(k_s·S − k_r·(r̄_j − ½), ±meta_log_gain_max)),
    # r̄_j = reward rate weighted by j's own spikes per trial (EMA over tau_r trials),
    # S = EMA|δ| (tau_s trials). k_r, k_s, tau_r, tau_s are evolved rule genes. Local:
    # each neuron uses only its own spike count and the two broadcast signals r, δ.
    # k_r > 0 = consolidate when firing is rewarded, explore when it is not.
    meta: bool = False
    meta_log_gain_max: float = 4.0
    # meta_signal: reward_rate (v1, genes k_r k_s tau_r tau_s) | credit_snr (v2, genes gamma
    # tau_c kappa): η_j = η·clip(ρ̃_j^γ, 0, e^L), ρ̃_j = max(0, ρ_j − κ/√n_eff), ρ_j = credit
    # SNR |E[δ(a_j − ⟨a_j⟩)]| / √E[(δ(a_j − ⟨a_j⟩))²] over ~τ_c trials (see esp/meta.py).
    meta_signal: str = "reward_rate"


@dataclass(frozen=True)
class NeuromodConfig:
    kind: str = "external"      # external scalar δ (Stages 1–2)
    baseline_tau: float = 0.0   # >0: δ = r − running mean (ms); 0: δ = r  (single-trial tasks)
    # Trial tasks: δ = r − r̄ on reward events only; r̄ is an EMA over events with this
    # time constant in trials (0: δ = r). Using baseline_tau there would subtract r̄ on
    # every silent env step — a continuous, eligibility-gated depression.
    baseline_trials: float = 0.0
    # kind "dopamine" (Stage 3b): the modulator is produced by the network itself. The last
    # n_da hidden slots form a dopamine pool (always active); each env step
    #   f ← a·f + (1−a)·rate_DA,  b ← c·b + (1−c)·f (bias-corrected),  m = (f − b) / da_ref_hz
    # with a = exp(−env_dt/da_tau_ms), c = exp(−env_dt/da_tau_base_ms). Reward reaches the
    # pool only through the grounding channels (io.n_reward_channels), whose synapses are
    # frozen (the firewall). Synapses ONTO the pool learn at k_da × the normal step (k_da an
    # evolved gene in [−1, 1]; 0 = frozen).
    n_da: int = 8
    da_tau_ms: float = 50.0
    da_tau_base_ms: float = 2000.0
    da_ref_hz: float = 20.0
    # Innate reward wiring: > 0 = every grounding input drives every pool neuron with this
    # fixed weight (frozen, not evolvable); direct observation → pool edges are forbidden and
    # the pool is born without hidden/output afferents, so at birth it relays reward only.
    # Evolution may add hidden → pool edges (reward prediction). 0 = off (evolved wiring).
    da_reward_w: float = 0.0
    # What the pool's rate is compared with. tonic: its own slow average (da_tau_base_ms).
    # phase (DIAGNOSTIC, not biological): its average at the same time-in-trial over the last
    # ~baseline_trials trials, so E[m] → 0 at every moment of the trial — what an ideal,
    # time-only critic would deliver. Tests whether a critic could rescue the pool.
    # external (CONTROL): same network and pool wiring, but the broadcast signal is the external
    # δ = r − r̄ — separates the cost of the pool's signal from the cost of its wiring.
    da_baseline: str = "tonic"
    # Learned reward prediction inside δ (esp/critic.py; kind external for now). none: δ = r − r̄,
    # one running average. td: δ = r + γV(now) − V(before), V learned from the inputs by a local
    # rule (REPLACES r̄: subtracting both would count the prediction twice). progress (CONTROL,
    # not learned): the task says whether each move went closer (+1) or further (−1), minus its
    # running mean — an upper bound on what any critic could deliver (corridor only).
    critic: str = "none"
    critic_x: float = 0.9           # target: share of the reward response one move earlier
    critic_mu: float = 0.3          # critic learning rate
    critic_tau_ms: float = 600.0    # closeness trace: how far back a reward reaches directly
    critic_v_ms: float = 50.0       # smoothing of the inputs read by the critic


@dataclass(frozen=True)
class GenomeConfig:
    decoder: str = "direct"     # direct | designed (Stage 1 hand-designed topology, see genome/designed.py)
    # designed topology (D4) — used only when decoder == "designed"
    design_n_lif: int = 50          # hidden slots [0, n_lif) are LIF, the rest ALIF
    design_p_in: float = 1.0        # input channel → hidden connection prob
    design_p_rec: float = 0.10      # hidden → hidden (no self-loops)
    design_p_out: float = 1.0       # hidden → output
    design_go_channel: int = 2      # obs dim of the GO cue (evidence: L, R, GO, noise); -1 = none
    design_scale_in: float = 1.0    # per-pathway birth-std multipliers (× w_init_std);
    design_scale_rec: float = 1.0   #   calibrated in W4 (scripts/calibrate_design.py)
    design_scale_out: float = 1.0
    design_scale_go: float = 1.0
    design_inh_gain: float = 4.0    # inhibitory sources ×g: 0.8·1 = 0.2·4 balances mean E/I
    design_readout_only: bool = False   # D4b control: only hidden → output plastic
    # Output competition: frozen mutual inhibition between output neurons (× w_init_std);
    # 0 = off. Outputs then project only to each other, inhibitorily (sign per source).
    design_wta: float = 0.0
    # GO → output scaffold weights: deterministic and identical (= the half-normal mean
    # w_std·√(2/π)) instead of random, so neither output starts with a GO-drive advantage.
    design_go_fixed: bool = False
    # Split the GO population: channel i drives output (i mod n_out) only, so each output
    # gets PRIVATE Poisson drive — independent noise makes the initial choice stochastic
    # (≈50/50 exploration) instead of a deterministic function of shared input.
    design_go_split: bool = False
    # GO input → hidden scale (None = design_scale_in). GO drives the whole hidden layer
    # to ~90 Hz, so the adaptation memory is a ~1–2% modulation of the GO response.
    design_scale_go_hid: float | None = None
    n_hidden_max: int = 64          # hidden slots (padded)
    n_out: int = 2                  # output neurons (last slots)
    init_hidden_active: int = 32
    init_edge_density: float = 0.15
    inherit_weights: bool = False   # False: weights redrawn every lifetime (non-heritable dist)
    w_init_std: float = 0.3         # fixed, non-heritable init distribution |N(0, std)|
    frac_inhibitory: float = 0.2    # E/I split at init (Dale's law; types are heritable)
    # Evolved plasticity time constants are clipped to >= tau_floor_factor·dt
    tau_floor_factor: float = 10.0
    tau_trace_range: tuple = (10.0, 200.0)   # pre/post trace taus (ms)
    meta_k_range: tuple = (-4.0, 4.0)        # k_r, k_s (linear; signed so evolution picks the sign)
    meta_tau_range: tuple = (2.0, 100.0)     # tau_r, tau_s in trials (log)
    meta_gamma_range: tuple = (-2.0, 2.0)    # credit_snr exponent γ (linear, signed)
    meta_tau_c_range: tuple = (5.0, 100.0)   # credit_snr window τ_c in trials (log)
    meta_kappa_range: tuple = (0.0, 4.0)     # credit_snr threshold κ, z-score (linear)
    da_k_range: tuple = (-1.0, 1.0)          # dopamine: step multiplier k_da on synapses onto the pool
    tau_elig_range: tuple = (20.0, 2000.0)   # eligibility trace tau (ms)
    eta_range: tuple = (0.0, 0.05)           # learning rate
    # Initial fraction of synapses flagged plastic (1.0 = all, Stage 0–2 default). < 1 lets
    # selection decide WHERE plasticity lives (with plastic_flip_prob as the drift rate).
    init_plastic_frac: float = 1.0
    # Architecture priors (Stage 2, 22 Dec). With both off, cues can only reach the outputs
    # through the hidden layer and the outputs hold no memory of their own — blocking the
    # "presence code in the output pools" shortcut evolution found at 3 cues.
    input_to_out: bool = True       # allow direct input → output edges
    out_adaptive: bool = True       # output neurons adaptive (False: Δθ = 0 on outputs)
    out_projects: bool = True       # allow edges FROM output neurons (False: pure readout layer)
    # Topology prior (Stage 2b, genome/lattice.py). free = any slot (Stage 0–2). lattice =
    # hidden slots on lattice_layers grids of lattice_side² (n_hidden_max must equal
    # layers·side²): dense local edges (inputs → layer 0, within-layer and adjacent-layer
    # neighbours at Chebyshev distance ≤ lattice_radius, last layer → outputs) plus at most
    # lattice_max_shortcuts forward layer-skipping edges. Outputs never project.
    topology: str = "free"
    lattice_layers: int = 3
    lattice_side: int = 8
    lattice_radius: int = 1             # 1 = 3×3 neighbourhood
    lattice_recurrent: bool = True      # within-layer neighbours
    lattice_feedforward: bool = True    # layer a → a+1 neighbours
    lattice_feedback: bool = False      # layer a → a−1 neighbours
    lattice_local_density: float = 0.5  # birth density of hidden↔hidden local slots
                                        # (input → layer 0 and last layer → outputs use
                                        #  init_edge_density)
    lattice_max_shortcuts: int = 96     # hard cap on layer-skipping edges
    lattice_init_shortcuts: int = 0     # shortcuts at birth (random slots)
    eta_scale: str = "linear"                # linear (Stage 0/1) | log (eta_range must be > 0):
                                             # with soft bounds η must be ≪ B, and a linear gene
                                             # spends almost all its range on η too large to use
    tau_prior_range: tuple = (1e3, 1e6)      # forgetting time constant (ms): 1 s – 1000 s


@dataclass(frozen=True)
class TaskConfig:
    name: str = "reflex"
    horizon: int = 50           # env steps per lifetime (single-trial tasks; trial tasks compute it)
    n_trials: int = 200         # trial tasks: trials per lifetime (D2)
    criterion_window: int = 20  # D6: two consecutive windows of this many trials ...
    criterion_acc: float = 0.8  # ... both at or above this accuracy
    final_window: int = 50      # D6: final accuracy over the last this-many trials
    substeps: int = 10          # neural steps (of dt) per env step
    n_cues: int = 2             # reflex: number of cue options (= obs channels)
    # evidence (Stage 1, D3 — Bellec et al. 2020 timing; all ms, multiples of the env step)
    evidence_cues: int = 7      # cues per trial (odd); 1 = delayed-response diagnostic
    cue_ms: float = 100.0
    cue_gap_ms: float = 50.0
    delay_ms: float = 1000.0    # sweep axis: 250, 500, 1000, 2000, 4000
    go_ms: float = 150.0
    iti_ms: float = 200.0       # gap after the decision; δ is delivered at its start
    reward_delay_ms: float = 0.0  # evidence: reward delivered this long after the decision
                                  # (0 = at the decision step; must leave ≥ 2 ITI steps after it)
    noise_level: float = 0.25   # background-noise channel, fraction of io.r_max
    cue_slots: int = 0              # evidence: fixed cue-period slots, last k active (0 = k slots, legacy)
    cue_schedule: tuple = ()        # evidence: ((trial_start, k), ...) active cues per trial (within-lifetime curriculum)
    reversal_every: int = 0         # evidence: invert the cue→action mapping every N trials (0 = never)
    random_mapping: bool = False    # evidence: cue→action mapping drawn per lifetime (Stage 2 validity control)
    # corridor (Stage 3b navigation, esp/tasks/corridor.py)
    corridor_len: int = 7           # places
    corridor_max_moves: int = 12    # moves per trial
    corridor_layout: str = "goal"   # goal (goal place moves per lifetime) | doors (per-place button map)
    move_ms: float = 300.0          # one decision every move_ms
    switch_every: int = 10      # reflex: cue changes every N env steps
    grace_steps: int = 2        # reflex: env steps after a switch that aren't scored


@dataclass(frozen=True)
class EvoConfig:
    population_size: int = 256
    tournament_size: int = 4
    # Give each genome n_evals/2 lifetimes of each cue→action mapping (task.random_mapping), so
    # an innate cue→action habit scores ~0.5 every time instead of winning by the draw.
    balance_mapping: bool = False
    n_evals: int = 4                # lifetimes per fitness estimate
    n_generations: int = 200
    # Mutation intensities (ported from ctrnn_evo MutationRates)
    weight_sigma: float = 0.1       # only used when genome.inherit_weights
    # Heritable-weight mutation. "additive" (Stage 0): every weight += σ·N, clipped at 0 —
    # the same floor ratchet as hard plasticity bounds (identity null, 21 Dec: rates
    # 15 → 26 Hz in 50 gens), and with σ = 0.1 on ALL ~2000 weights each generation any
    # tuned configuration is destroyed. "multiplicative": w ← w·exp(σ·N), log-symmetric
    # (median-preserving, never crosses 0), applied to each weight with prob weight_mut_prob.
    weight_mut_mode: str = "additive"   # additive | multiplicative
    weight_mut_prob: float = 1.0        # fraction of weights mutated per generation
    rule_sigma: float = 0.1         # in log/normalised rule-param space
    position_sigma: float = 0.05
    type_flip_prob: float = 0.02
    plastic_flip_prob: float = 0.001   # D8: neutral drift τ = 1/(2p) = 500 gens (0.01 → 50; confirmed by identity control)
    add_node_prob: float = 0.05
    remove_node_prob: float = 0.05
    add_edge_prob: float = 0.1      # edge_ops "coin" only
    remove_edge_prob: float = 0.1   # edge_ops "coin" only
    # Edge operators. "coin" (Stage 0 behaviour): ≤ 1 add and ≤ 1 remove per generation,
    # removal refuses edges that would strand a hidden endpoint. That turnover is fixed
    # in absolute terms, so on a 1000s-of-edges genome structure barely moves, and the
    # stranding guard (computed once) is stale when several edges go at once.
    # "churn" (ported from ctrnn_lattice_evo): add Poisson(p·E) and remove Poisson(p·E)
    # with E measured ONCE before either runs → E[ΔE] = 0 at every density (edge count
    # is a driftless walk, so systematic change under a penalty is selection, not
    # operator bias). No stranding guard; prune_isolated handles orphans.
    # Evolutionary curriculum: ((gen_start, k_active_cues), ...) — the evidence task's
    # active cue count per generation range (needs task.cue_slots ≥ max k: fixed timing).
    task_stages: tuple = ()
    edge_ops: str = "coin"          # coin | churn
    edge_churn: float = 0.003       # churn: expected fraction of edges added (and removed) per gen
    # Remove hidden neurons with no in- or no out-edge, iterated to a fixed point. Lossless
    # for the phenotype: an ALIF neuron with no input never spikes (no bias current), and
    # one with no output reaches nothing. Off = such neurons persist and can be rewired.
    prune_isolated: bool = True
    # Percentage-fitness penalties (ported):
    #   f = f_raw · max(0, 1 − ramp·(edge_frac·C_edge/C0_edge + dist_frac·C_dist/C0_wiring
    #                               + rate_frac·rate_hz/C0_rate))
    # The clamp at 0 is load-bearing (ctrnn_lattice_evo): without it a penalty term > 1
    # makes a BETTER network score MORE negative and selection runs backwards.
    # f_raw must be ≥ 0 (true for every esp task).
    edge_frac: float = 0.0
    dist_frac: float = 0.0
    rate_frac: float = 0.0          # activity (spike-rate) cost — the act_frac analogue
    # Lattice topology only: penalty shortcut_frac · n_shortcuts / lattice_max_shortcuts
    # (so a genome at the cap surrenders shortcut_frac of its fitness), and the expected
    # number of shortcuts added (and removed) per mutation — local edges churn at edge_churn.
    shortcut_frac: float = 0.0
    shortcut_churn: float = 1.0
    # Reference costs. None = derived from the config: mean cost of 64 freshly
    # initialised genomes (so frac reads "fitness surrendered at the starting size",
    # comparable across network sizes). Numbers: Stage 0 values, kept for reproducibility.
    C0_edge: float | None = 150.0
    C0_wiring: float | None = 75.0
    C0_rate: float = 10.0           # Hz (mean over active neurons, metric rate_hz)
    penalty_warmup_gens: int = 0
    penalty_cycle_gens: int = 0
    penalty_cycle_free_gens: int = 0
    mutation_warmup_scale: float = 1.0


@dataclass(frozen=True)
class ExperimentConfig:
    name: str = "stage0_reflex"
    seed: int = 0
    dt: float = 1.0             # ms — fidelity constraint, NOT a throughput knob
    scan_unroll: int = 10       # inner-scan unroll: performance only (bit-identical results); ~1.5x on GPU
    alif: ALIFConfig = field(default_factory=ALIFConfig)
    io: IOConfig = field(default_factory=IOConfig)
    plasticity: PlasticityConfig = field(default_factory=PlasticityConfig)
    neuromod: NeuromodConfig = field(default_factory=NeuromodConfig)
    genome: GenomeConfig = field(default_factory=GenomeConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    evo: EvoConfig = field(default_factory=EvoConfig)

    def __post_init__(self):
        check_dt(self)

    # ── derived sizes ────────────────────────────────────────────────────────
    @property
    def n_neurons(self) -> int:
        return self.genome.n_hidden_max + self.genome.n_out

    @property
    def n_actions(self) -> int:
        """Actions = output pools (genome.n_out / io.out_pool)."""
        return self.genome.n_out // self.io.out_pool

    @property
    def n_obs(self) -> int:
        """Observation channels: the task's own count if it defines obs_dim, else n_cues."""
        from . import tasks   # lazy: tasks imports config
        m = tasks.get(self.task.name)
        return int(m.obs_dim(self) if hasattr(m, "obs_dim") else self.task.n_cues)

    @property
    def n_in(self) -> int:
        """Input channels: population-coded obs + grounding (reward) channels."""
        return self.n_obs * self.io.in_pop + self.io.n_reward_channels

    @property
    def n_pre(self) -> int:
        """Presynaptic axis of the weight matrix: input channels then neurons."""
        return self.n_in + self.n_neurons

    @property
    def lifetime_steps(self) -> int:
        """Neural timesteps per lifetime — the scan length (dominant cost)."""
        from . import tasks   # lazy: tasks imports config
        return tasks.horizon(self) * self.task.substeps


def check_dt(cfg: ExperimentConfig) -> None:
    """Plan §5: dt <= tau/10 for every fixed time constant; t_ref >= dt."""
    fixed_taus = {
        "alif.tau_m": cfg.alif.tau_m,
        "alif.tau_a": cfg.alif.tau_a,
        "io.tau_readout": cfg.io.tau_readout,
        "genome.tau_trace_range[0]": cfg.genome.tau_trace_range[0],
        "genome.tau_elig_range[0]": cfg.genome.tau_elig_range[0],
        "genome.tau_prior_range[0]": cfg.genome.tau_prior_range[0],
    }
    if cfg.neuromod.baseline_tau > 0:
        fixed_taus["neuromod.baseline_tau"] = cfg.neuromod.baseline_tau
    bad = {k: v for k, v in fixed_taus.items() if cfg.dt > v / 10.0}
    if bad:
        raise ValueError(
            f"dt={cfg.dt} ms violates dt <= tau/10 for {bad}. "
            "dt is a fidelity constraint; do not coarsen it for throughput."
        )
    if cfg.alif.t_ref < cfg.dt:
        raise ValueError(f"t_ref={cfg.alif.t_ref} ms < dt={cfg.dt} ms: refractory unresolvable")
    al = cfg.alif
    if al.beta is not None and al.delta_theta is not None:
        raise ValueError("set alif.delta_theta or the legacy alif.beta, not both")
    ec = cfg.evo
    if ec.edge_ops not in ("coin", "churn"):
        raise ValueError(f"evo.edge_ops must be coin|churn, got {ec.edge_ops!r}")
    if ec.weight_mut_mode not in ("additive", "multiplicative"):
        raise ValueError(f"evo.weight_mut_mode must be additive|multiplicative, got {ec.weight_mut_mode!r}")
    if not 0.0 <= ec.weight_mut_prob <= 1.0:
        raise ValueError("evo.weight_mut_prob must be in [0, 1]")
    if not 0.0 <= ec.edge_churn <= 1.0:
        raise ValueError(f"evo.edge_churn must be in [0, 1], got {ec.edge_churn}")
    gc = cfg.genome
    if gc.topology not in ("free", "lattice"):
        raise ValueError(f"genome.topology must be free|lattice, got {gc.topology!r}")
    if gc.topology == "lattice":
        if gc.decoder != "direct":
            raise ValueError("genome.topology = lattice needs genome.decoder = direct")
        if gc.lattice_layers < 1 or gc.lattice_side < 1 or gc.lattice_radius < 0:
            raise ValueError("lattice_layers, lattice_side must be >= 1 and lattice_radius >= 0")
        if gc.n_hidden_max != gc.lattice_layers * gc.lattice_side ** 2:
            raise ValueError(f"lattice: n_hidden_max = {gc.n_hidden_max} must equal lattice_layers·"
                             f"lattice_side² = {gc.lattice_layers * gc.lattice_side ** 2}")
        if gc.init_hidden_active != gc.n_hidden_max:
            raise ValueError("lattice: every grid slot is a neuron — init_hidden_active must equal n_hidden_max")
        if ec.edge_ops != "churn" or ec.add_node_prob or ec.remove_node_prob or ec.prune_isolated:
            raise ValueError("lattice: needs evo.edge_ops = churn, node ops off and prune_isolated false "
                             "(the grid is fixed; only edges evolve)")
        if not 0.0 <= gc.lattice_local_density <= 1.0:
            raise ValueError("genome.lattice_local_density must be in [0, 1]")
        if not 0 <= gc.lattice_init_shortcuts <= gc.lattice_max_shortcuts:
            raise ValueError("genome.lattice_init_shortcuts must be in [0, lattice_max_shortcuts]")
    elif ec.shortcut_frac:
        raise ValueError("evo.shortcut_frac only applies to genome.topology = lattice")
    if ec.shortcut_frac < 0 or ec.shortcut_churn < 0:
        raise ValueError("evo.shortcut_frac and evo.shortcut_churn must be >= 0")
    for name in ("edge_frac", "dist_frac", "rate_frac"):
        if getattr(ec, name) < 0:
            raise ValueError(f"evo.{name} = {getattr(ec, name)} < 0 would REWARD the cost")
    for name in ("C0_edge", "C0_wiring", "C0_rate"):
        v = getattr(ec, name)
        if v is not None and v <= 0:
            raise ValueError(f"evo.{name} must be > 0 (a denominator) or None (derived), got {v}")
    if ec.penalty_warmup_gens < 0 or ec.penalty_cycle_gens < 0 or ec.penalty_cycle_free_gens < 0:
        raise ValueError("evo penalty schedule lengths must be >= 0")
    if (ec.penalty_cycle_gens > 0 or ec.penalty_cycle_free_gens > 0) and \
            ec.penalty_cycle_free_gens >= ec.penalty_cycle_gens:
        raise ValueError("evo.penalty_cycle_free_gens must be < penalty_cycle_gens — otherwise the "
                         "penalty is never on and the run silently becomes an unpenalised baseline")
    if ec.mutation_warmup_scale < 1.0:
        raise ValueError("evo.mutation_warmup_scale < 1 would NARROW exploration during warm-up")
    if not 1 <= ec.tournament_size <= ec.population_size:
        raise ValueError(f"evo.tournament_size must be in [1, population_size={ec.population_size}]")
    if not 0.0 <= cfg.genome.init_plastic_frac <= 1.0:
        raise ValueError("genome.init_plastic_frac must be in [0, 1]")
    tc = cfg.task
    ks = [tc.evidence_cues] + [int(k) for _, k in tc.cue_schedule] + \
         [int(k) for _, k in cfg.evo.task_stages]
    if tc.cue_schedule:
        starts = [int(a) for a, _ in tc.cue_schedule]
        if starts[0] != 0 or starts != sorted(starts):
            raise ValueError("task.cue_schedule must start at trial 0 and be sorted")
    if cfg.evo.task_stages:
        gs = [int(a) for a, _ in cfg.evo.task_stages]
        if gs[0] != 0 or gs != sorted(gs):
            raise ValueError("evo.task_stages must start at generation 0 and be sorted")
    if (tc.cue_schedule or cfg.evo.task_stages) and tc.cue_slots < max(ks):
        raise ValueError(f"task.cue_slots = {tc.cue_slots} must be >= every scheduled cue count "
                         f"(max {max(ks)}) so trial timing is fixed across stages")
    if tc.cue_slots and tc.cue_slots < max(ks):
        raise ValueError("task.cue_slots must be >= the active cue count")
    if any(k < 1 or k % 2 == 0 for k in ks):
        raise ValueError(f"active cue counts must be odd and >= 1, got {ks}")
    if cfg.task.reversal_every < 0:
        raise ValueError("task.reversal_every must be >= 0")
    if cfg.genome.eta_scale not in ("linear", "log"):
        raise ValueError(f"genome.eta_scale must be linear|log, got {cfg.genome.eta_scale!r}")
    if cfg.genome.eta_scale == "log" and not 0 < cfg.genome.eta_range[0] < cfg.genome.eta_range[1]:
        raise ValueError("genome.eta_scale 'log' needs 0 < eta_range[0] < eta_range[1]")
    if cfg.plasticity.bounds not in ("hard", "soft"):
        raise ValueError(f"plasticity.bounds must be hard|soft, got {cfg.plasticity.bounds!r}")
    if cfg.plasticity.soft_bound_factor <= 0:
        raise ValueError("plasticity.soft_bound_factor must be > 0")
    if cfg.io.out_pool < 1 or cfg.genome.n_out % cfg.io.out_pool:
        raise ValueError(f"genome.n_out={cfg.genome.n_out} must be a multiple of io.out_pool={cfg.io.out_pool}")
    if (al.delta_theta or 0.0) < 0 or (al.beta or 0.0) < 0:
        raise ValueError("adaptation strength must be >= 0")
    pc = cfg.plasticity
    if pc.rule not in ("identity", "three_factor", "stdp", "perturbation", "node_perturbation"):
        raise ValueError(f"plasticity.rule '{pc.rule}' not in (identity, three_factor, stdp, "
                         "perturbation, node_perturbation)")
    if pc.np_signal not in ("noise", "deviation"):
        raise ValueError("plasticity.np_signal must be noise|deviation")
    if pc.elig_rise_ms < 0 or (pc.elig_rise_ms and pc.rule not in ("node_perturbation", "identity")):
        raise ValueError("plasticity.elig_rise_ms must be >= 0 and needs rule node_perturbation")
    if pc.np_sigma < 0:
        raise ValueError("plasticity.np_sigma must be >= 0")
    if pc.rule == "node_perturbation":
        if pc.forgetting:
            raise ValueError("node_perturbation explores through neuron noise: plasticity.forgetting must be false")
        if pc.np_signal == "noise" and pc.np_sigma == 0:
            raise ValueError("node_perturbation with np_signal noise needs plasticity.np_sigma > 0")
    elif pc.np_sigma:
        raise ValueError("plasticity.np_sigma only applies to rule node_perturbation")
    if pc.meta and pc.rule not in ("three_factor", "node_perturbation"):
        raise ValueError("plasticity.meta needs rule three_factor or node_perturbation")
    nm = cfg.neuromod
    if nm.kind not in ("external", "dopamine"):
        raise ValueError(f"neuromod.kind must be external|dopamine, got {nm.kind!r}")
    if nm.kind == "dopamine":
        if cfg.task.name != "evidence":
            raise ValueError("neuromod.kind = dopamine needs a trial task (evidence)")
        if pc.rule not in ("three_factor", "node_perturbation"):
            raise ValueError("neuromod.kind = dopamine needs rule three_factor or node_perturbation")
        if pc.meta:
            raise ValueError("neuromod.kind = dopamine and plasticity.meta cannot be combined yet")
        if cfg.io.n_reward_channels < 1:
            raise ValueError("neuromod.kind = dopamine needs io.n_reward_channels > 0 (grounding)")
        if not 0 < nm.n_da < cfg.genome.n_hidden_max:
            raise ValueError("neuromod.n_da must be in (0, genome.n_hidden_max)")
        if cfg.genome.decoder != "direct" or cfg.genome.topology != "free":
            raise ValueError("neuromod.kind = dopamine needs genome.decoder direct, topology free")
        if (cfg.genome.init_hidden_active != cfg.genome.n_hidden_max or cfg.evo.add_node_prob
                or cfg.evo.remove_node_prob or cfg.evo.prune_isolated):
            raise ValueError("neuromod.kind = dopamine: the pool slots must always be active — "
                             "init_hidden_active = n_hidden_max, node ops and prune_isolated off")
        if min(nm.da_tau_ms, nm.da_tau_base_ms, nm.da_ref_hz) <= 0:
            raise ValueError("neuromod da_tau_ms, da_tau_base_ms, da_ref_hz must be > 0")
    if nm.da_baseline not in ("tonic", "phase", "external"):
        raise ValueError("neuromod.da_baseline must be tonic|phase|external")
    if nm.da_baseline != "tonic" and (nm.kind != "dopamine" or nm.baseline_trials <= 0):
        raise ValueError("neuromod.da_baseline = phase|external needs kind dopamine and baseline_trials > 0")
    if nm.critic not in ("none", "td", "progress"):
        raise ValueError("neuromod.critic must be none|td|progress")
    if nm.critic != "none":
        if nm.kind != "external":
            raise ValueError("neuromod.critic is not wired into the dopamine pool yet: use kind external")
        if cfg.task.name != "corridor":
            raise ValueError("neuromod.critic needs task corridor")
        if pc.rule not in ("three_factor", "node_perturbation"):
            raise ValueError("neuromod.critic needs rule three_factor or node_perturbation")
        if pc.meta:
            raise ValueError("neuromod.critic and plasticity.meta cannot be combined yet")
        if not 0 < nm.critic_x <= 1 or nm.critic_mu < 0 or min(nm.critic_tau_ms, nm.critic_v_ms) <= 0:
            raise ValueError("neuromod critic_x must be in (0, 1], critic_mu >= 0, critic time constants > 0")
    if tc.name == "corridor":
        if tc.corridor_layout not in ("goal", "doors"):
            raise ValueError("task.corridor_layout must be goal|doors")
        if tc.corridor_len < 3 or tc.corridor_max_moves < 1:
            raise ValueError("task corridor needs corridor_len >= 3 and corridor_max_moves >= 1")
        if cfg.io.decoder != "counts" or cfg.genome.n_out != 2 * cfg.io.out_pool:
            raise ValueError("task corridor needs io.decoder counts and two output pools")
    if nm.da_reward_w < 0 or nm.da_reward_w > pc.w_max:
        raise ValueError("neuromod.da_reward_w must be in [0, plasticity.w_max]")
    if nm.da_reward_w and nm.kind != "dopamine":
        raise ValueError("neuromod.da_reward_w only applies to neuromod.kind = dopamine")
    if cfg.evo.balance_mapping and (not cfg.task.random_mapping or cfg.evo.n_evals % 2):
        raise ValueError("evo.balance_mapping needs task.random_mapping and an even evo.n_evals")
    if cfg.io.reward_hold_ms < 0 or cfg.task.reward_delay_ms < 0:
        raise ValueError("io.reward_hold_ms and task.reward_delay_ms must be >= 0")
    if pc.meta_signal not in ("reward_rate", "credit_snr"):
        raise ValueError("plasticity.meta_signal must be reward_rate|credit_snr")
    if pc.meta_log_gain_max <= 0:
        raise ValueError("plasticity.meta_log_gain_max must be > 0")
    if pc.rule == "perturbation":
        noisy = pc.forgetting and (pc.noise_mode == "matched" or pc.noise_sigma > 0)
        if not noisy:
            raise ValueError("rule 'perturbation' explores with the forgetting noise: set "
                             "plasticity.forgetting: true with noise (matched, or noise_sigma > 0)")
    if pc.noise_dist not in ("rademacher", "gaussian"):
        raise ValueError(f"plasticity.noise_dist '{pc.noise_dist}' not in (rademacher, gaussian)")
    if pc.noise_mode not in ("fixed", "matched"):
        raise ValueError(f"plasticity.noise_mode '{pc.noise_mode}' not in (fixed, matched)")
    if pc.noise_mode == "matched" and not pc.forgetting:
        raise ValueError("noise_mode 'matched' requires plasticity.forgetting: true")
    if pc.forget_target not in ("newborn", "own_init", "none"):
        raise ValueError(f"plasticity.forget_target '{pc.forget_target}' not in (newborn, own_init, none)")
    if pc.forgetting and pc.noise_mode == "matched" and pc.forget_target != "newborn":
        raise ValueError("noise_mode 'matched' is defined only for forget_target 'newborn'; "
                         "use noise_mode 'fixed' with noise_sigma")
    if pc.forgetting and pc.forget_target == "none" and pc.noise_sigma <= 0:
        raise ValueError("forget_target 'none' with noise_sigma 0 does nothing; set noise_sigma > 0")
    if pc.forgetting:
        interval = cfg.dt * cfg.task.substeps
        if cfg.genome.tau_prior_range[0] < 10.0 * interval:
            raise ValueError(f"tau_prior_range[0]={cfg.genome.tau_prior_range[0]} ms < 10 × forgetting "
                             f"interval ({interval} ms = dt·substeps)")
    if cfg.genome.tau_floor_factor < 10.0:
        raise ValueError("tau_floor_factor < 10 would let evolved taus break the dt bound")


# ── YAML I/O ─────────────────────────────────────────────────────────────────

def _build(cls, d: dict[str, Any]):
    kwargs = {}
    fields = {f.name: f for f in dataclasses.fields(cls)}
    for k, v in d.items():
        if k not in fields:
            raise KeyError(f"Unknown config key '{k}' for {cls.__name__}")
        ftype = fields[k].type
        sub = _SUBCONFIGS.get(k) if cls is ExperimentConfig else None
        if sub is not None:
            kwargs[k] = _build(sub, v or {})
        elif isinstance(v, list):
            kwargs[k] = tuple(tuple(x) if isinstance(x, list) else x for x in v)  # hashable
        else:
            kwargs[k] = v
    return cls(**kwargs)


_SUBCONFIGS = {
    "alif": ALIFConfig, "io": IOConfig, "plasticity": PlasticityConfig,
    "neuromod": NeuromodConfig, "genome": GenomeConfig, "task": TaskConfig,
    "evo": EvoConfig,
}


def from_dict(d: dict[str, Any]) -> ExperimentConfig:
    return _build(ExperimentConfig, d)


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> ExperimentConfig:
    """Load YAML; `overrides` uses dotted keys, e.g. {"evo.population_size": 512}."""
    d = yaml.safe_load(Path(path).read_text()) or {}
    for dotted, v in (overrides or {}).items():
        node = d
        *parents, leaf = dotted.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = v
    return from_dict(d)


def to_dict(cfg: ExperimentConfig) -> dict:
    return dataclasses.asdict(cfg)


def replace(cfg: ExperimentConfig, **dotted) -> ExperimentConfig:
    """replace(cfg, **{"evo.population_size": 64}) — dotted-key functional update."""
    d = to_dict(cfg)
    for k, v in dotted.items():
        node = d
        *parents, leaf = k.split(".")
        for p in parents:
            node = node[p]
        node[leaf] = v
    return from_dict(d)


DEFAULT_DELTA_THETA = 0.1   # D1 final (single-neuron memory test, 15 Dec 2026): fraction of v_th


def adaptation_jump(alif: "ALIFConfig", dt: float) -> float:
    """Absolute per-spike threshold jump (v_th units) for an adaptive neuron."""
    if alif.beta is not None:
        return alif.beta * (1.0 - math.exp(-dt / alif.tau_a))
    frac = DEFAULT_DELTA_THETA if alif.delta_theta is None else alif.delta_theta
    return frac * alif.v_th

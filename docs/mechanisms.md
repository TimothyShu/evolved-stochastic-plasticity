# Mechanism registry

Every mechanism built in Stages 1–3 stays in the library as a config switch, including the
ones that did not help on the tasks tested so far. Defaults reproduce the original
behaviour bit for bit (checked against the 31-key reference after every addition). A
mechanism that failed on 1–7-cue evidence or reversal may still matter for larger
networks, harder tasks or multi-task memory — this file is the menu of knobs to try there.

Status key: **adopted** (part of the current baseline), **neutral** (no measurable effect),
**negative** (hurt or was neutralised by evolution on the tasks tested), **untested**.

## Plasticity rules (`plasticity.*`)

| Key | Values (default) | Status | Result so far | Why it may matter later |
|---|---|---|---|---|
| `rule` | identity, three_factor, stdp, perturbation, node_perturbation (identity) | node_perturbation **adopted** | Covariance rule (node_perturbation + deviation) learns on random nets (8/32 vs 0/32 for STDP), graded 3-cue accumulation 4/4; three_factor only shallow/presence code; perturbation (weight noise) at chance | three_factor's coincidence credit may suit timing-precise tasks; keep as comparison |
| `np_signal` | noise, deviation (noise) | deviation **adopted** | noise (credit from injected ξ) did not learn at 200 trials | exact node perturbation is unbiased; could win with longer lifetimes or fewer, larger units |
| `elig_rise_ms` | ≥ 0 (0) | new | navigation, offline estimate: 200 ms cuts the critic's outcome-independent push 16× (1.88 → 0.12 per trial, ⟨z⟩ at 200 ms) | needed when δ coincides with the burst caused by a new input |
| `np_sigma` | ≥ 0 (0) | neutral | 0–0.05 no effect with deviation | explicit exploration if intrinsic variability is too low (quiet or very large networks) |
| `bounds` | hard, soft (hard) | soft **adopted** | hard floor ratchets weights up; soft bounds stable | — |
| `forgetting` | bool (false) | untested in Stage 3 | — | weight decay toward a prior: interference control for multi-task memory |
| `meta`, `meta_signal=reward_rate` | bool, (false) | negative | 3 cues 0.550 vs 0.587; reversal 0.760 vs 0.805; k_r > 0 in 7/7; raises population mean (evolvability) | consolidation when rewarded could protect old memories in multi-task settings; annealing in long lifetimes |
| `meta_signal=credit_snr` | (reward_rate) | negative | 3 cues 0.578 vs 0.587; reversal 0.696 vs 0.805; evolution escaped via the gain cap (γ < 0, high κ) | concentrating learning on relevant neurons should matter more as networks grow and most neurons are irrelevant to any one task |
| `meta_log_gain_max` | > 0 (4) | — | the cap v2 exploited | lower it (or forbid γ < 0 via `genome.meta_gamma_range`) to close the escape hatch |

## IO (`io.*`)

| Key | Values (default) | Status | Notes |
|---|---|---|---|
| `n_reward_channels` | int (0) | used in Stage 3b | grounding inputs carrying reward; their synapses are always frozen (firewall) |
| `reward_hold_ms` | ≥ 0 (0 = one env step) | used in Stage 3b | how long a reward pulse is presented on the grounding inputs; fitness still counts it once |

## Neuromodulation (`neuromod.*`)

| Key | Values (default) | Status | Notes |
|---|---|---|---|
| `kind` | external, dopamine (external) | external adopted; dopamine **negative as built** (1 s delay: 0.481, 0.436 vs external 0.497, 0.523; pool carries the cue burst, not reward) | dopamine (Stage 3b): the last `n_da` hidden slots are a pool whose filtered rate minus a slow tonic baseline is the modulator, every env step; reward reaches it only via frozen grounding inputs; gene `k_da` ∈ [−1, 1] scales plasticity onto the pool |
| `da_baseline` | tonic, phase, external (tonic) | phase, external = **diagnostics** | external = same pool network, external r − r̄ broadcast; phase: compares the pool with its mean at the same time-in-trial: an ideal time-only critic (net push −0.02 vs −0.34 tonic); not biological |
| `da_reward_w` | 0–w_max (0) | untested in evolution | innate frozen reward → pool weight; bans input → pool edges, pool born as a pure reward relay (0.5: m +2.29 correct, −0.06 wrong, ~0 at the cue) |
| `genome.da_k_range` / gene `k_da` | [−1, 1] | **flawed** | reuses the covariance rule on the pool's own synapses, where post deviation ≈ m, so Δw ∝ ~m² and cannot follow the sign of the error; replace with a pre-trace × δ rule |
| `n_da`, `da_tau_ms`, `da_tau_base_ms`, `da_ref_hz` | 8, 50, 2000, 20 | — | pool size, rate filter, tonic-baseline window, scale |
| `baseline_trials` | ≥ 0 (0; Stage 2–3 configs use 10) | adopted | r̄ EMA window in trials |

## Genome and structure (`genome.*`)

| Key | Values (default) | Status | Result so far | Why it may matter later |
|---|---|---|---|---|
| `decoder` | direct, designed (direct) | direct adopted; designed **negative** | hand-built Stage 1 topology at chance under matched conditions | designed scaffolds (WTA, GO split) as fixed modules inside larger evolved networks |
| `topology` + `lattice_*` | free, lattice (free) | **negative** | 3×8×8 lattice failed 1 cue (GO not delivered through depth); shortcuts not selected | spatial structure for large networks; pairs with smooth per-neuron gene maps (future) |
| `input_to_out`, `out_adaptive`, `out_projects` | bool (true) | **negative** as priors | removing these routes removed learning (H2) | a pure readout layer for multi-task readouts once hidden credit works |
| `inherit_weights` | bool (false) | neutral | H1 0.562 vs 0.579 control | Baldwinian vs Lamarckian-style inheritance of learned starts |
| `init_plastic_frac` | 0–1 (1.0) | neutral | plastic fraction drifts neutrally | fixed (non-plastic) cores to stabilise large networks |
| `eta_scale` | linear, log (linear) | log adopted | — | — |
| `meta_*_range` | ranges | — | ranges for metaplasticity genes | narrow / sign-constrain to test specific hypotheses |

## Evolution (`evo.*`)

| Key | Values (default) | Status | Result so far | Why it may matter later |
|---|---|---|---|---|
| `edge_ops` | coin, churn (coin) | churn adopted | balanced add/remove | — |
| `prune_isolated` | bool (true) | off in Stage 2–3 | one-way node death; drifts without selection | sparse large networks |
| `edge_frac`, `dist_frac`, `rate_frac`, `shortcut_frac` | ≥ 0 (0) | mostly unused | rate/shortcut costs had no visible effect | wiring/energy costs for large networks (ctrnn_lattice_evo found pruning costs helpful) |
| `weight_mut_mode`, `weight_mut_prob` | additive/multiplicative, 0–1 | multiplicative sparse fixes the ratchet | additive σ = 0.1 on all weights ratchets | needed whenever weights are inherited |
| `balance_mapping` | bool (false) | new | n_evals/2 lifetimes of each cue→action mapping | a fixed habit scores ~0.5 instead of winning by the draw |
| `task_stages` | ((gen, k), …) | **negative** | 1→7 (three-factor) and 3→5→7 (covariance) both failed to raise capacity | longer stages; multi-task curricula |

## Task (`task.*`)

| Key | Values (default) | Status | Notes |
|---|---|---|---|
| `random_mapping` | bool (false) | adopted | validity control: an inherited policy scores 0.5 |
| `reversal_every` | int (0) | test bed | relearning; the covariance rule shows no entrenchment |
| `cue_slots`, `cue_schedule` | | test bed | fixed slot timing; within-lifetime curricula |
| `reward_delay_ms` | ≥ 0 (0) | test bed | reward arrives this long after the decision (credit-gap test) |

| `name: corridor` (`corridor_len`, `corridor_max_moves`, `corridor_layout`, `move_ms`) | goal, doors (goal) | test bed | navigation with reward only at the goal; `doors` = per-place random button map, so credit must reach each place separately |

## Reward prediction (`neuromod.critic*`, `esp/critic.py`)

| Key | Values (default) | Status | Notes |
|---|---|---|---|
| `critic` | none, td, progress (none) | new | td: δ = r + γV(now) − V(before), V learned by pre-trace × δ (replaces r̄). Scripted walker: V falls by x per move, good vs bad moves d′ 1.2–2.0. progress: unlearned upper-bound control. Not yet wired into the dopamine pool |
| `critic_x`, `critic_mu`, `critic_tau_ms`, `critic_v_ms` | (0.9, 0.3, 600, 50) | hand-set | target fraction per move, learning rate, closeness trace, input smoothing; not genes yet |

## Diagnostics (`scripts/`)

`analyse_best.py` (ablations, margin and minority-position splits, `--from-trial`),
`decodability.py`, `diag/decode_evolved.py`, `diag/oracle_readout.py`,
`diag/np_check.py` (rule on fixed random networks), `diag/lattice_rates.py`,
`diag/corridor_check.py` (navigation arms on fixed random networks),
`rule_search.py` (rule meta-parameters on a fixed genome).

"""
rollout.py — The one composition seam (plan §2).

    rollout(genome, key, cfg) -> (fitness, metrics)

One lifetime: decode → reset → scan over env steps, each an inner scan over
`substeps` neural steps of dt:  encode → ALIF → plasticity → readout.

Data partition = the firewall (plan §4):
  closure (evolved-frozen within a lifetime): phenotype.sign_pre,
      phenotype.plastic_mask, phenotype.rp, phenotype.active
  carry   (plastic):  w, traces, neuron state, modulator state, env state, key
Weights are carry; nothing the network does can reach the closure.

Pure and jit/vmap-able. `make_population_eval` vmaps over (population ×
n_evals lifetimes); each lifetime gets fresh weights when weights are
non-heritable.
"""

from __future__ import annotations

import math

from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import critic as critic_mod, io, meta as meta_mod, metrics as lmetrics, neuromod, noise as noise_mod, plasticity, tasks
from .config import ExperimentConfig
from .genome import Genome, decode
from .substrate import alif


class Carry(NamedTuple):
    neuron: alif.ALIFState
    w: jnp.ndarray
    traces: plasticity.Traces
    mod_state: jnp.ndarray
    m: jnp.ndarray            # current third factor (held across substeps)
    env_state: tuple
    obs: jnp.ndarray
    reward: jnp.ndarray       # last reward (feeds grounding channels)
    readout: jnp.ndarray      # [n_out] filtered output spikes
    step_out: jnp.ndarray     # [n_out] output spikes in the current env step (counts decoder)
    key: jax.Array
    # accumulators
    ret: jnp.ndarray
    n_spikes: jnp.ndarray
    n_silent: jnp.ndarray
    out_total: jnp.ndarray    # output-neuron spikes over the lifetime
    # trial tasks (zero-size for single-trial tasks)
    outcomes: jnp.ndarray     # [n_trials] 0/1 per completed trial
    trial_idx: jnp.ndarray    # int32, trials completed so far
    meta: meta_mod.MetaState  # per-neuron metaplasticity state (inert unless plasticity.meta)
    da_cnt: jnp.ndarray       # dopamine-pool spikes in the current env step (neuromod dopamine)
    ground: jnp.ndarray       # [2] (value, env steps left) of the held grounding pulse
    critic: critic_mod.CriticState  # learned reward prediction (zero-size unless neuromod.critic = td)


def rollout(genome: Genome, key: jax.Array, cfg: ExperimentConfig, flip=None):
    fitness, metrics, _ = lifetime(genome, key, cfg, flip=flip)
    return fitness, metrics


def lifetime(genome: Genome, key: jax.Array, cfg: ExperimentConfig, record: bool = False,
             rp=None, baseline_decay=None, readout_w=None, delta_theta=None, flip=None):
    """rollout plus (phenotype, final carry) — for analysis and tests.

    rp (RuleParams, physical units) replaces the genome's decoded rule params, and
    baseline_decay (scalar, trial tasks) the per-trial r̄ EMA factor — both may be
    traced, for the no-evolution meta-parameter search (esp/search.py).
    readout_w ([H, n_out], diagnostics) replaces the initial hidden → output weights.
    delta_theta ([N], diagnostics) replaces the per-neuron adaptation jump.
    flip (int 0/1, evidence) forces the cue→action mapping instead of drawing it.

    record=True also returns a per-env-step trace dict (diagnostics; costs memory):
      start (bool), a_after_reset (Σ adaptation right after any reset), m (third factor
      set at the end of the step), reward, trace_norm (Σ|eligibility or noise trace|
      right after any reset). record="full" adds spike_counts [T, N] (uint8, per env
      step) and env (the task state after each step) — for decoding analyses;
      record="env" adds only env."""
    full = record == "full"
    task = tasks.get(cfg.task.name)
    trial = tasks.is_trial_task(task)
    n_trials = int(task.n_trials(cfg)) if trial else 0
    horizon = tasks.horizon(cfg)
    designed = cfg.genome.decoder == "designed"
    if cfg.io.decoder == "counts":
        silent_step = lambda a: (jnp.sum(a) == 0).astype(jnp.int32)
    else:
        silent_step = lambda a: (a < 0).astype(jnp.int32)
    pc = cfg.plasticity
    learns = pc.rule != "identity" or pc.noise_sigma > 0 or pc.forgetting
    noisy = pc.noise_sigma > 0 and not pc.forgetting           # per-substep additive noise
    forget_noisy = pc.forgetting and (pc.noise_mode == "matched" or pc.noise_sigma > 0)
    # (forget_target "none" always has noise_sigma > 0 — enforced in config)
    env_interval = cfg.dt * cfg.task.substeps                  # forgetting step (ms)
    perturb = pc.rule == "perturbation"
    # Per-substep plasticity only for spike-driven rules (and legacy fixed noise).
    substep_learns = pc.rule in ("three_factor", "stdp", "node_perturbation") or noisy
    node_noisy = pc.rule == "node_perturbation" and pc.np_sigma > 0
    use_meta = pc.meta and trial
    dopamine = cfg.neuromod.kind == "dopamine"
    if dopamine:
        da_mask = neuromod.da_slots(cfg)
    td, progress = cfg.neuromod.critic == "td", cfg.neuromod.critic == "progress"
    n_crit = critic_mod.n_inputs(cfg)
    env_ms = cfg.dt * cfg.task.substeps
    hold_steps = max(1, int(round(cfg.io.reward_hold_ms / env_ms))) if cfg.io.reward_hold_ms > 0 else 0
    n_out = cfg.genome.n_out

    k_dec, k_env, k_run = jax.random.split(key, 3)
    ph = decode(genome, k_dec, cfg)
    if rp is not None:
        ph = ph._replace(rp=rp)
    if delta_theta is not None:
        ph = ph._replace(delta_theta=jnp.asarray(delta_theta, jnp.float32))
    if readout_w is not None:
        H = cfg.genome.n_hidden_max
        ph = ph._replace(w0=ph.w0.at[cfg.n_in:cfg.n_in + H, H - cfg.n_neurons:].set(readout_w))
    if dopamine:   # synapses ONTO the pool learn at k_da × the normal step; other columns at 1
        da_gain = jnp.where(da_mask, ph.rp.k_da, 1.0).astype(jnp.float32)

    # soft-bound ceiling per synapse (unused under hard bounds); B > 0 off-edge too
    B = (plasticity.soft_bound(ph.w_std, cfg) if cfg.plasticity.bounds == "soft" else None)

    def substep(c: Carry, _):
        k_next, k_enc, k_noise = jax.random.split(c.key, 3)
        x = io.encode(k_enc, c.obs, jnp.where(c.ground[1] > 0, c.ground[0], 0.0) if hold_steps
                      else c.reward, cfg)
        pre = jnp.concatenate([x, c.neuron.z])
        # Dale sign applied to the spike vector: (pre ⊙ s)·W = pre·(diag(s) W).
        # Exact (±1 products), and the matvec streams W directly — no signed copy.
        if node_noisy:   # own key fold: other rules' streams are untouched
            xi = jax.random.normal(jax.random.fold_in(k_noise, 0x4E50), (cfg.n_neurons,))
            i_ext = pc.np_sigma * jnp.sqrt(cfg.dt) * xi
        else:
            xi = i_ext = None
        neuron, z = alif.step(c.neuron, pre * ph.sign_pre, c.w, ph.active, ph.delta_theta,
                              cfg.alif, cfg.dt, i_ext)

        if substep_learns:
            noise = noise_mod.sample(k_noise, c.w.shape, pc.noise_dist) if noisy else None
            traces, dw = plasticity.update(c.traces, pre, z, c.m, c.w, noise, ph.rp, cfg, xi,
                                           c.meta.gain if use_meta else (da_gain if dopamine else None))
            w = plasticity.apply(c.w, dw, ph.plastic_mask, cfg, B)
        else:
            traces, w = c.traces, c.w

        readout = io.update_readout(c.readout, z[-n_out:], cfg)
        c = c._replace(neuron=neuron, w=w, traces=traces, readout=readout, key=k_next,
                       n_spikes=c.n_spikes + jnp.sum(z), step_out=c.step_out + z[-n_out:])
        if use_meta:
            c = c._replace(meta=c.meta._replace(cnt=c.meta.cnt + z))
        if td:
            c = c._replace(critic=c.critic._replace(cnt=c.critic.cnt + x[:n_crit]))
        if dopamine:
            c = c._replace(da_cnt=c.da_cnt + jnp.sum(jnp.where(da_mask, z, 0.0)))
        return c, (z if full else None)

    def forget_step(c: Carry) -> Carry:
        """Once per env step: exact AR(1) over the interval (see plasticity.forget).
        Under 'perturbation' the applied kick b·ξ is also added to the noise trace."""
        k_next, k_f = jax.random.split(c.key)
        xi = noise_mod.sample(k_f, c.w.shape, pc.noise_dist) if forget_noisy else None
        w = plasticity.forget(c.w, xi, ph.plastic_mask, ph.rp, cfg, env_interval, ph.w0,
                              ph.w_std if designed else None)
        c = c._replace(w=w, key=k_next)
        if perturb:
            _, b = plasticity.forget_coeffs(ph.rp, cfg, env_interval, ph.w_std if designed else None)
            n = plasticity.update_noise_trace(c.traces.elig, b * xi, ph.rp, env_interval)
            c = c._replace(traces=c.traces._replace(elig=n))
        return c

    def trial_reset(c: Carry, start) -> Carry:
        """D2: at a trial start, reset neuron state, readout and STDP/eligibility traces.
        Carried: weights, reward baseline, perturbation noise trace (still in effect)."""
        fresh_tr = plasticity.init_traces(cfg)
        if perturb:   # Traces.elig is the noise trace — perturbations persist in w
            fresh_tr = fresh_tr._replace(elig=c.traces.elig)
        sel = lambda new, old: jax.tree_util.tree_map(lambda n, o: jnp.where(start, n, o), new, old)
        return c._replace(neuron=sel(alif.init_state(cfg.n_neurons), c.neuron),
                          readout=sel(jnp.zeros(n_out, jnp.float32), c.readout),
                          traces=sel(fresh_tr, c.traces),
                          meta=meta_mod.reset_trial(c.meta, start) if use_meta else c.meta,
                          critic=critic_mod.reset_trial(c.critic, start) if td else c.critic)

    def env_step(c: Carry, _):
        if trial:
            start = task.events(c.env_state, cfg).start
            c = trial_reset(c, start)
        c = c._replace(step_out=jnp.zeros(n_out, jnp.float32))
        spikes_before = c.n_spikes
        rec_pre = (jnp.sum(c.neuron.a),
                   jnp.sum(jnp.abs(c.traces.elig)) if c.traces.elig.size else jnp.zeros(()))
        c, zs = jax.lax.scan(substep, c, None, length=cfg.task.substeps, unroll=cfg.scan_unroll)
        if pc.forgetting and learns and not perturb:
            c = forget_step(c)
        out_step = jnp.sum(c.step_out)
        hidden_step = c.n_spikes - spikes_before - out_step
        c = c._replace(out_total=c.out_total + out_step)
        action = io.decode(c.readout, cfg, c.step_out)
        env_state, obs, reward, done = task.step(c.env_state, action, cfg)
        if trial:
            ev = task.events(env_state, cfg)
            if dopamine:   # self-generated: from the pool's activity, every env step
                mod_state, m = neuromod.modulate_dopamine(c.mod_state, c.da_cnt, cfg, reward,
                                                          ev.reward_event)
                c = c._replace(da_cnt=jnp.zeros((), jnp.float32))
            elif td:       # δ = r + γV − V_prev every env step; no r̄
                mod_state = c.mod_state
                crit, m = critic_mod.step(c.critic, reward, cfg)
                c = c._replace(critic=crit)
            elif progress:   # control: the task's own closer/further signal, minus its mean
                mod_state, m = neuromod.modulate(c.mod_state, env_state.last_progress, cfg,
                                                 env_state.last_move, baseline_decay)
            else:
                mod_state, m = neuromod.modulate(c.mod_state, reward, cfg, ev.reward_event,
                                                 baseline_decay)
            if use_meta:   # m = δ on the event step
                c = c._replace(meta=meta_mod.on_event(c.meta, ev.reward_event, reward, m, ph.rp,
                                                      pc.meta_log_gain_max, pc.meta_signal))
            i = jnp.minimum(c.trial_idx, n_trials - 1)
            outcomes = c.outcomes.at[i].set(jnp.where(ev.end, ev.correct, c.outcomes[i]))
            c = c._replace(outcomes=outcomes, trial_idx=c.trial_idx + ev.end.astype(jnp.int32))
        else:
            mod_state, m = neuromod.modulate(c.mod_state, reward, cfg)
        c = c._replace(env_state=env_state, obs=obs, reward=reward, mod_state=mod_state, m=m,
                       ret=c.ret + reward, n_silent=c.n_silent + silent_step(action))
        if hold_steps:   # present a reward on the grounding channels for hold_steps env steps
            new = reward > 0
            c = c._replace(ground=jnp.stack([jnp.where(new, reward, c.ground[0]),
                                             jnp.where(new, float(hold_steps),
                                                       jnp.maximum(c.ground[1] - 1.0, 0.0))]))
        if perturb:
            # δ_k credits only kicks that shaped step k's behaviour (applied before it);
            # the new kick is drawn after, so it is first credited by δ_{k+1}.
            c = c._replace(w=plasticity.credit_noise(c.w, c.traces.elig, m, ph.plastic_mask, ph.rp, cfg, B))
            c = forget_step(c)
        if not record:
            return c, None
        ys = {"start": start if trial else jnp.zeros((), bool), "a_after_reset": rec_pre[0],
              "trace_norm": rec_pre[1], "m": m, "reward": reward,
              "hidden_spikes": hidden_step, "out_spikes": out_step}
        if full:   # per-neuron spike counts this env step + the task state after it
            ys["spike_counts"] = jnp.sum(zs, 0).astype(jnp.uint8)
        if td:
            ys["v"] = c.critic.v
        if full or record == "env":   # the task state after each env step (no spike arrays)
            ys["env"] = env_state
        return c, ys

    env_state, obs = task.reset(k_env, cfg)
    if flip is not None:   # the observation does not depend on the mapping
        env_state = env_state._replace(flip=jnp.asarray(flip, jnp.int32))
    zero = jnp.zeros((), jnp.float32)
    c0 = Carry(
        neuron=alif.init_state(cfg.n_neurons), w=ph.w0, traces=plasticity.init_traces(cfg),
        mod_state=neuromod.init(cfg), m=zero, env_state=env_state, obs=obs, reward=zero,
        readout=jnp.zeros(n_out, jnp.float32), step_out=jnp.zeros(n_out, jnp.float32), key=k_run,
        ret=zero, n_spikes=zero, n_silent=jnp.zeros((), jnp.int32), out_total=zero,
        outcomes=jnp.zeros(n_trials, jnp.float32), trial_idx=jnp.zeros((), jnp.int32),
        meta=meta_mod.init(cfg.n_neurons),
        da_cnt=jnp.zeros((), jnp.float32), ground=jnp.zeros(2, jnp.float32),
        critic=critic_mod.init(cfg),
    )
    c, ys = jax.lax.scan(env_step, c0, None, length=horizon)

    fitness = c.ret / task.max_return(cfg)
    T_s = cfg.lifetime_steps * cfg.dt * 1e-3
    n_active = jnp.maximum(jnp.sum(ph.active), 1)
    metrics = {
        "return": c.ret,
        "rate_hz": c.n_spikes / n_active / T_s,
        "rate_hidden_hz": (c.n_spikes - c.out_total)
                          / jnp.maximum(jnp.sum(ph.active[:-n_out]), 1) / T_s,
        "frac_silent": c.n_silent / horizon,
        # Net weight change ‖w_T − w_0‖₁, computed once (not path length, which
        # under noise is dominated by the random walk and cost a pass per step).
        "net_abs_dw": jnp.sum(jnp.abs(c.w - ph.w0)),
    }
    if trial:
        tc = cfg.task
        ttc = lmetrics.criterion_trial(c.outcomes, tc.criterion_window, tc.criterion_acc)
        metrics.update({
            "accuracy": jnp.mean(c.outcomes),
            "final_acc": lmetrics.final_accuracy(c.outcomes, tc.final_window),
            "trials_to_criterion": ttc,
            "reached": (ttc < n_trials).astype(jnp.float32),
            "trials_completed": c.trial_idx,
            "outcomes": c.outcomes,
        })
        if hasattr(task, "summary"):
            metrics.update(task.summary(c.env_state, cfg))
        if dopamine:
            metrics["da_baseline_hz"] = c.mod_state[1] / (1.0 - math.exp(-env_ms / cfg.neuromod.da_tau_base_ms)
                                                          ** c.mod_state[2])
        if use_meta:   # end-of-lifetime state: did steps shrink once learning succeeded?
            g = meta_mod.gain(c.meta, ph.rp, pc.meta_log_gain_max, pc.meta_signal)
            metrics.update({"meta_gain_mean": jnp.sum(jnp.where(ph.active, g, 0.0)) / n_active,
                            "meta_S": c.meta.S})
            if pc.meta_signal == "credit_snr":   # share of neurons whose gate is open
                _, rt = meta_mod.credit_snr(c.meta, ph.rp)
                metrics["meta_open_frac"] = jnp.sum(ph.active & (rt > 0)) / n_active
    if record:
        return fitness, metrics, (ph, c), ys
    return fitness, metrics, (ph, c)


def make_population_eval(cfg: ExperimentConfig):
    """jit(pop_genomes, key) -> (mean fitness [P], mean metrics {k: [P]}) over n_evals lifetimes."""
    P, E = cfg.evo.population_size, cfg.evo.n_evals

    def per_genome(g, keys):
        if cfg.evo.balance_mapping:
            f, m = jax.vmap(lambda k, fl: rollout(g, k, cfg, fl))(keys, jnp.arange(E) % 2)
        else:
            f, m = jax.vmap(lambda k: rollout(g, k, cfg))(keys)
        return jnp.mean(f), jax.tree_util.tree_map(jnp.mean, m)

    @jax.jit
    def evaluate(pop: Genome, key: jax.Array):
        keys = jax.random.split(key, P * E).reshape(P, E, -1)
        return jax.vmap(per_genome)(pop, keys)

    return evaluate

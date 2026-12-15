import sys, time, jax, jax.numpy as jnp, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from esp.config import load_config
from esp.genome import designed as dsg
from esp.rollout import lifetime
from esp.plasticity import RuleParams
rule = sys.argv[1]; NT = int(sys.argv[2]); etas = [float(x) for x in sys.argv[3].split(",")]
extra = dict(kv.split("=") for kv in sys.argv[4:])
ov = {"plasticity.rule": rule, "task.evidence_cues": 1, "task.delay_ms": 250.0,
      "task.n_trials": NT, "genome.design_readout_only": True}
if rule == "perturbation":
    ov.update({"plasticity.forgetting": True, "plasticity.noise_mode": "matched"})
for k, v in [(k, v) for k, v in extra.items() if "." in k]:
    import yaml; ov[k] = yaml.safe_load(v)
cfg = load_config(str(__import__("pathlib").Path(__file__).resolve().parents[2]) + "/configs/stage1_evidence.yaml", ov)
H = cfg.genome.n_hidden_max
def one(eta, key):
    kg, kl = jax.random.split(key)
    g = dsg.build_genome(kg, cfg, rule=jnp.zeros(6))
    rp = RuleParams(jnp.float32(20.), jnp.float32(20.), jnp.float32(float(extra.get("tau_elig", 500))),
                    jnp.float32(eta), jnp.float32(float(extra.get("a_minus", 1.0))), jnp.float32(float(extra.get("tau_prior", 1e5))))
    _, m, (ph, c) = lifetime(g, kl, cfg, rp=rp, baseline_decay=jnp.float32(np.exp(-1/10)))
    wo = c.w[cfg.n_in:cfg.n_in + H, -2:]
    w0 = ph.w0[cfg.n_in:cfg.n_in + H, -2:]
    return m["outcomes"], m["frac_silent_decisions"], wo.sum(0), w0.sum(0)
f = jax.jit(jax.vmap(jax.vmap(one, (None, 0)), (0, None)))
keys = jax.random.split(jax.random.PRNGKey(0), 6)
t = time.time()
out, sil, ws, w0 = [np.asarray(x) for x in f(jnp.array(etas), keys)]
B = NT // 5
for i, e in enumerate(etas):
    blocks = out[i].reshape(6, 5, B).mean((0, 2))
    print(f"{rule} eta {e:g}: acc by block {np.round(blocks, 2)} silent {sil[i].mean():.2f} "
          f"sum w_out L,R start {w0[i].mean(0).round(1)} end {ws[i].mean(0).round(1)}")
print(f"{time.time()-t:.0f}s")

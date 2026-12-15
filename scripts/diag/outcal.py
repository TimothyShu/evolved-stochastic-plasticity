import sys, jax, jax.numpy as jnp, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from esp.config import load_config
from esp.genome import designed as dsg
from esp.rollout import lifetime
from esp.tasks import evidence as ev
for so in [float(x) for x in sys.argv[1].split(",")]:
  for wta in [float(x) for x in sys.argv[2].split(",")]:
    cfg = load_config(str(__import__("pathlib").Path(__file__).resolve().parents[2]) + "/configs/stage1_evidence.yaml",
        {"plasticity.rule": "identity", "task.evidence_cues": 1, "task.delay_ms": 250.0, "task.n_trials": 60,
         "genome.design_scale_out": so, "genome.design_wta": wta, "genome.design_go_fixed": True, "genome.design_go_split": True, "genome.design_scale_go": float(sys.argv[3])})
    H = cfg.genome.n_hidden_max; tm = ev.timing(cfg)
    def one(key):
        kg, kl = jax.random.split(key)
        g = dsg.build_genome(kg, cfg, rule=jnp.zeros(6))
        _, m, _, ys = lifetime(g, kl, cfg, record="full")
        return ys["spike_counts"]
    sc = np.asarray(jax.jit(jax.vmap(one))(jax.random.split(jax.random.PRNGKey(5), 12))).astype(float)
    T = tm.trial; n = sc.shape[1] // T
    o = sc[:, :n*T].reshape(12, n, T, -1)[:, :, tm.go_start:tm.go_start+tm.go, H:].sum(2)  # [net, trial, 2]
    tie = (o[..., 0] == o[..., 1]); sil = o.sum(-1) == 0
    bias = np.abs((o[..., 0] > o[..., 1]).mean(1) - (o[..., 1] > o[..., 0]).mean(1))
    print(f"scale_out {so:4} wta {wta:3}: out spikes/GO per output {o.mean():5.1f} (max net {o.mean((1,2)).max():5.1f})  "
          f"ties {tie.mean():.2f} (worst net {tie.mean(1).max():.2f})  silent {sil.mean():.2f}  "
          f"side bias |pL-pR| median {np.median(bias):.2f}")

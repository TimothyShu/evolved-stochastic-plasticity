import sys, jax, jax.numpy as jnp, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from esp.config import load_config
from esp.genome import designed as dsg
from esp.rollout import lifetime
from esp.plasticity import RuleParams
from esp.tasks import evidence as ev
te = float(sys.argv[1]); eta = float(sys.argv[2]); wta = float(sys.argv[3]); NT = int(sys.argv[4])
cfg = load_config(str(__import__("pathlib").Path(__file__).resolve().parents[2]) + "/configs/stage1_evidence.yaml",
    {"plasticity.rule": "three_factor", "task.evidence_cues": 1, "task.delay_ms": 250.0,
     "task.n_trials": NT, "genome.design_readout_only": True, "genome.design_wta": wta})
H, nin = cfg.genome.n_hidden_max, cfg.n_in
tm = ev.timing(cfg)
def one(key):
    kg, kl = jax.random.split(key)
    g = dsg.build_genome(kg, cfg, rule=jnp.zeros(6))
    rp = RuleParams(*(jnp.float32(v) for v in (20., 20., te, eta, 1.0, 1e5)))
    _, m, (ph, c), ys = lifetime(g, kl, cfg, record="full", rp=rp, baseline_decay=jnp.float32(np.exp(-.1)))
    return ys["spike_counts"], ys["env"].target, ys["m"], m["outcomes"], c.w, ph.w0
for seed in range(3):
    sc, tg, mm, out, w, w0 = [np.asarray(x) for x in jax.jit(one)(jax.random.PRNGKey(seed))]
    T = tm.trial; n = sc.shape[0] // T
    sc = sc[:n*T].reshape(n, T, -1).astype(float); y = tg[:n*T].reshape(n, T)[:, tm.go_start]
    go = sc[:, tm.go_start:tm.go_start+tm.go, :H].sum(1)
    cue = sc[:, :tm.cue_period, :H].sum(1)
    outc = sc[:, tm.go_start:tm.go_start+tm.go, H:].sum(1)
    choice = np.argmax(outc, 1); tie = outc[:, 0] == outc[:, 1]
    dW = (w - w0)[nin:nin+H, -2:]; d = dW[:, 0] - dW[:, 1]        # learned L-minus-R readout change
    go_dir = go[y == 0].mean(0) - go[y == 1].mean(0)                 # what predicts "L" at GO
    cue_dir = cue[y == 0].mean(0) - cue[y == 1].mean(0)
    cos = lambda a, b: float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    print(f"seed {seed}: acc {out.mean():.2f} ties {tie.mean():.2f} choseL {np.mean(choice==0):.2f} | "
          f"cos(dW_L-R, GO L-R) {cos(d, go_dir):+.2f}  cos(dW, CUE L-R) {cos(d, cue_dir):+.2f}  "
          f"cos(GO dir, CUE dir) {cos(go_dir, cue_dir):+.2f}  |dW| L,R {np.abs(dW).sum(0).round(1)}")

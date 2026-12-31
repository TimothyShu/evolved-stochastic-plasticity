#!/usr/bin/env python3
"""
credit_bias.py — does a teaching signal push weights systematically, regardless of outcome?

For random networks with learning off, accumulates m(t)·E_j(t) per post neuron, E_j = eligibility
trace of (z_j − ⟨z_j⟩) (τ_post 200 ms, τ_elig 3 s; the presynaptic factor is left out). "net push"
= Σ m·E / Σ |m·E|: 0 = unbiased, ±1 = every update goes the same way.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import jax,jax.numpy as jnp,numpy as np
from esp.config import load_config
from esp.genome.direct import random_genome
from esp.plasticity import RuleParams
from esp.rollout import lifetime
from esp.tasks import evidence as ev
f=lambda x:jnp.asarray(x,jnp.float32)
D={"neuromod.kind":"dopamine","neuromod.da_reward_w":.5}
for n,ov,bt in [("external r-rbar",{},10.),("external r only",{},1e6),("pool 2s",D,10.),("pool 60s",{**D,"neuromod.da_tau_base_ms":60000.},10.),("pool phase",{**D,"neuromod.da_baseline":"phase","neuromod.baseline_trials":10.},10.)]:
    c=load_config("configs/stage3b_delay.yaml",{"task.reward_delay_ms":0.,"task.n_trials":60,**ov});tm=ev.timing(c);H=c.genome.n_hidden_max
    def one(k):
        a,b=jax.random.split(k);_,m,_,ys=lifetime(random_genome(a,c),b,c,rp=RuleParams(*(f(v) for v in(20.,200.,3000.,0.,1.,1e5))),baseline_decay=f(np.exp(-1/bt)),record="full");return ys["m"],ys["spike_counts"].astype(jnp.float32)
    M,S=[np.asarray(x) for x in jax.jit(jax.vmap(one))(jax.random.split(jax.random.PRNGKey(0),8))]
    S=np.concatenate([S[:,:,:H-8],S[:,:,H:]],2);d,e=np.exp(-10/200),np.exp(-10/3000)
    mu=np.zeros(S[:,0].shape);E=np.zeros_like(mu);drift=np.zeros_like(mu);var=np.zeros_like(mu);T=tm.trial;at=[]
    for t in range(S.shape[1]):
        mu=d*mu+(1-d)*S[:,t];E=e*E+(S[:,t]-mu)
        if t>=20*T: drift+=M[:,t,None]*E; var+=np.abs(M[:,t,None]*E); 
        if t>=20*T and t%T==tm.go_end+1: at.append(E.mean())
    print("%-16s post-factor trace at reward %+.2f | net push %+.2f of total |push|"%(n,np.mean(at),drift.sum()/var.sum()),flush=True)

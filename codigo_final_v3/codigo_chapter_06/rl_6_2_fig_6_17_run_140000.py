"""Run of 140000 steps of s2_yeh_berkowitz_slab_correction.py (v7.6, displacement frozen in production) whose
numbers are quoted for Figure 6.17 in Section 6.7.4. Usage: python rl_6_2_fig_6_17_run_140000.py"""
import json, numpy as np, matplotlib; matplotlib.use("Agg")
import s2_yeh_berkowitz_slab_correction as s2
res = {}
f = s2.compute_thermodynamics
def g(*a, **kw):
    t = f(*a, **kw); res.update({k: float(v) for k, v in t.items() if np.ndim(v) == 0}); return t
s2.compute_thermodynamics = g
s2.run_slab_simulation(temperature=3.0, steps=140000)
print(json.dumps(res, indent=1))

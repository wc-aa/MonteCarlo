"""Checks the corrected s4 against the original hop rule: stationary coverage at E_nn = 0.25, four seeds.
The coverage is recorded after every event (sample_every=1) and each state is weighted by its residence
time, the interval until the next event."""
import sys, numpy as np
sys.path.insert(0, '.')
import importlib
for mod in ('s4_ads_des_diff_kmc', 's4_ads_des_diff_kmc_original'):
    m = importlib.import_module(mod)
    vals = []
    for seed in (21, 22, 23, 24):
        t, occ, h = m.run_ads_des_diff_kmc(L=20, E_nn=0.25, n_steps=300000, seed=seed, sample_every=1)
        h = np.array(h)
        h = h[len(h) // 2:]
        dt = np.diff(h[:, 0])                        # state recorded after event k lasts until event k + 1
        vals.append(np.sum(h[:-1, 1] * dt) / np.sum(dt))
    v = np.array(vals); print(f"{mod:32s} theta = {v.mean():.4f} +/- {v.std(ddof=1)/2:.4f}", flush=True)

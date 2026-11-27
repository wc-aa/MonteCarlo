"""
Reference Laboratories 6.1 and 6.2 (book runs). Runs the corrected s1_ewald_incremental.py
(k_max = 8, displacement frozen in production, g(r) averaged over production) and
s2_yeh_berkowitz_slab_correction.py (displacement frozen in production, v7.6), with their own parameters and seed 42, and
records the numbers quoted in the book. For s1 it also compares the Ewald energy of the
initial rock-salt lattice with the Madelung sum. Usage: python rl_6_1_6_2_numbers.py [s1|s2|all]
"""
import sys, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import s1_ewald_incremental as s1
import s2_yeh_berkowitz_slab_correction as s2

which = sys.argv[1] if len(sys.argv) > 1 else "all"
out = json.load(open("rl_6_numbers.json")) if os.path.exists("rl_6_numbers.json") else {}

L, n = 8.0, 6
pos, q = s1.generate_soft_rpm_crystal(n, L)
rc, al = L / 2, 3.0 / (L / 2)
for kmax in (5, 8):
    k, w = s1.initialize_k_space(L, al, kmax)
    out[f"s1_E0_ewald_kmax{kmax}"] = float(s1.compute_absolute_total_energy(pos, q, L, rc, al, k, w, 1.0, 1.0)[0])
rep = 0.0
for i in range(len(q) - 1):
    d = pos[i] - pos[i + 1:]; d -= L * np.round(d / L); r = np.linalg.norm(d, axis=1)
    rep += np.sum(4.0 * r[r < rc] ** -12)
out["s1_E0_repulsion"] = rep
out["s1_E0_madelung"] = -len(q) * 1.747565 / (2 * (L / n))


def capture(mod, key):
    f = mod.compute_thermodynamics
    def g(*a, **kw):
        t = f(*a, **kw)
        out[key] = {k: float(v) for k, v in t.items() if np.ndim(v) == 0}
        return t
    mod.compute_thermodynamics = g


capture(s1, "s1"); capture(s2, "s2")
if which in ("s1", "all"):
    s1.run_soft_rpm_benchmark(temperature=5.0, steps=100000, k_max_int=8)
if which in ("s2", "all"):
    s2.run_slab_simulation(temperature=3.0, steps=120000)
json.dump(out, open("rl_6_numbers.json", "w"), indent=1)
print(json.dumps(out, indent=1))

"""
Reference Laboratory of Section 6.7.6 (book run): runs the corrected s3_wolf_vs_ewald.py with its own
parameters (shifted Wolf potential, alpha_w R_c = 1, seed 42) and saves the dashboard that
the script only shows on screen. Usage: python rl_6_3_wolf_vs_ewald_book.py [sweeps]
"""
import sys, json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import s3_wolf_vs_ewald as s3

sweeps = int(sys.argv[1]) if len(sys.argv) > 1 else 15000
plt.show = lambda *a, **k: plt.savefig("rl_6_3_wolf_vs_ewald.png", dpi=150, bbox_inches="tight", facecolor="white")
res = s3.run_comparison(temperature=2.0, sweeps=sweeps, k_max=5, sample_interval_sweeps=5, wolf_form="sp", alpha_w_rc=1.0)
json.dump(res, open("rl_6_3_numbers.json", "w"), indent=1)

"""
Reference Laboratory of Section 11.4.9 (book run): reactive Gibbs ensemble for the isomerization A <-> B
of a Lennard-Jones mixture (engine rx_gibbs.py). B is more attractive (epsilon_B = 1.2, epsilon_A = 1),
beta Delta g° = 0.5 (in the ideal gas A is favored, y_B = 1/(1 + e^0.5) = 0.378), 300 molecules,
initial density 0.3 in both boxes.
(a) Interactions off: both boxes must reach y_B = 0.378 and equal densities (6000 cycles, 10 blocks).
(b) T = 1.10, 1.15, 1.20, 1.25: coexisting vapor and liquid; y_B in each phase and the chemical-equilibrium
    residual ln(rho_B/rho_A) + beta Delta g° + beta(mu_B^ex - mu_A^ex) of Equation (11.52), with the excess
    term from identity tests (should vanish within its error in both phases).
Equilibration 800 cycles, production 3000 cycles in 5 blocks; a cycle is N attempts (70% displacements,
15% identity changes, 15% transfers) plus one volume exchange. Writes rl_11_4_gibbs.csv and
figures/rl_11_4_reactive_gibbs.png/.svg. Usage: python rl_11_4_reactive_gibbs_book.py (about 5 minutes);
python rl_11_4_reactive_gibbs_book.py plot.
"""
import csv
import math
import time
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S
import rx_gibbs as G

N, RHO0, EPS_B, BDG = 300, 0.3, 1.2, 0.5
TEMPS = (1.10, 1.15, 1.20, 1.25)


def main():
    t0 = time.time()
    rows = []
    y_id = 1 / (1 + math.exp(BDG))
    out, acc = G.run(N, RHO0, 1.0, EPS_B, BDG, False, 300, 6000, seed=7, n_blocks=10)
    print(f"(a) Interactions off: y_B = {out[0]['yB']:.4f} +/- {out[0]['yB_err']:.4f} and {out[1]['yB']:.4f} +/- "
          f"{out[1]['yB_err']:.4f} (exact {y_id:.4f}); densities {out[0]['rho']:.4f} and {out[1]['rho']:.4f} (mean 0.3000)")
    print("(b) T     phase    density            y_B                residual of Eq. (11.52)   acceptance: transfer, identity, volume")
    for k, T in enumerate(TEMPS):
        out, acc = G.run(N, RHO0, T, EPS_B, BDG, True, 800, 3000, seed=20 + k)
        for name, o in zip(("vapor", "liquid"), out):
            res_err = o["yB_err"] / (o["yB"] * (1 - o["yB"]))
            print(f"    {T:.2f}  {name:6s}  {o['rho']:.4f} +/- {o['rho_err']:.4f}   {o['yB']:.4f} +/- {o['yB_err']:.4f}   "
                  f"{o['residual']:+.3f} +/- {res_err:.3f}             {acc['transfer']:.4f}, {acc['ident']:.3f}, {acc['vol']:.2f}",
                  flush=True)
            rows.append((T, name, o["rho"], o["rho_err"], o["yB"], o["yB_err"], o["residual"], res_err, o["dmu"]))
    with open("rl_11_4_gibbs.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["T", "phase", "rho", "rho_err", "yB", "yB_err", "residual", "residual_err", "beta_dmu_ex"])
        w.writerows(rows)
    plot()
    print(f"Total running time: {time.time() - t0:.0f} s")


def plot():
    rows = list(csv.reader(open("rl_11_4_gibbs.csv")))[1:]
    S.apply()
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14.0, 4.3))
    for ph, col, mk in (("vapor", S.BLUE, "o"), ("liquid", S.VERMILION, "s")):
        q = np.array([[float(r[0]), float(r[2]), float(r[3]), float(r[4]), float(r[5])] for r in rows if r[1] == ph])
        a.errorbar(q[:, 1], q[:, 0], xerr=q[:, 2], fmt=mk, color=col, mec="black", mew=0.5, ms=7, capsize=0, label=ph)
        b.errorbar(q[:, 0], q[:, 3], yerr=q[:, 4], fmt=mk + "-", color=col, lw=1.6, mec="black", mew=0.5, ms=7, capsize=0, label=ph)
        r = np.array([[float(x[0]), float(x[6]), float(x[7])] for x in rows if x[1] == ph])
        dx = -0.004 if ph == "vapor" else 0.004
        c.errorbar(r[:, 0] + dx, r[:, 1], yerr=r[:, 2], fmt=mk, color=col, mec="black", mew=0.5, ms=7, capsize=0, label=ph)
    b.axhline(1 / (1 + math.exp(BDG)), ls="--", color=S.BLACK, lw=1.4, label="ideal gas")
    a.set_xlabel(r"density $\rho$")
    a.set_ylabel(r"temperature $T$")
    a.set_title("(a) coexisting densities")
    a.legend(loc="upper center", fontsize=9)
    b.set_xlabel(r"temperature $T$")
    b.set_ylabel(r"mole fraction of B, $y_B$")
    b.set_title("(b) composition of each phase")
    b.legend(loc="center right", fontsize=9)
    c.axhline(0.0, color=S.BLACK, lw=1.2)
    c.set_ylim(-0.1, 0.1)
    c.set_xlabel(r"temperature $T$")
    c.set_ylabel("residual of Eq. (11.52)")
    c.set_title("(c) chemical-equilibrium test")
    c.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    S.save(fig, "rl_11_4_reactive_gibbs")


if __name__ == "__main__":
    import sys
    plot() if sys.argv[1:] == ["plot"] else main()

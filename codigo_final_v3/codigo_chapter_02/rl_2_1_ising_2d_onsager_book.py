"""
Reference Laboratory 2.1 (book run): 2D Ising model, Metropolis versus Onsager/Yang.

Runs the author's script s1_ising_2d_metropolis_vs_onsager.py WITHOUT modifying it:
same lattice (L), temperatures, sweeps and functions. This driver only
  (1) fixes the random seeds so the figure is reproducible,
  (2) writes the numbers to a CSV file, and
  (3) draws the figure in the book style (the original ggplot figure is not used).
"""
import csv
import random
import numpy as np
import bookstyle
import matplotlib.pyplot as plt
import s1_ising_2d_metropolis_vs_onsager as ising

SEED = 2026

def main():
    random.seed(SEED)
    np.random.seed(SEED)
    T = ising.temperatures
    rows = []
    for t in T:
        e, m, cv, chi = ising.run_simulation_for_temp(ising.L, ising.J, t, ising.mc_sweeps, ising.eq_sweeps)
        rows.append((t, e, m, cv, chi,
                     ising.exact_energy(t, ising.J, ising.kb),
                     ising.exact_magnetization(t, ising.Tc_exact, ising.kb),
                     ising.exact_specific_heat(t, ising.J, ising.kb)))
    with open("rl_2_1_ising_data.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["T", "E_sim", "M_sim", "Cv_sim", "Chi_sim", "E_exact", "M_exact", "Cv_exact"])
        w.writerows(rows)
    a = np.array(rows)
    Tf = np.linspace(T.min(), T.max(), 600)
    Ef = [ising.exact_energy(t, ising.J) for t in Tf]
    Mf = [ising.exact_magnetization(t, ising.Tc_exact) for t in Tf]
    Cf = [ising.exact_specific_heat(t, ising.J) for t in Tf]

    bookstyle.apply()
    fig, ax = plt.subplots(2, 2, figsize=(7.5, 5.6))
    panels = [
        (ax[0, 0], a[:, 1], Ef, r"$E/NJ$", "(a) Energy per spin"),
        (ax[0, 1], a[:, 2], Mf, r"$\langle|M|\rangle/N$", "(b) Magnetization per spin"),
        (ax[1, 0], a[:, 3], Cf, r"$C_V/Nk_B$", "(c) Specific heat per spin"),
        (ax[1, 1], a[:, 4], None, r"$\chi J/N k_B$", "(d) Susceptibility per spin"),
    ]
    for axis, sim, exact, ylab, title in panels:
        if exact is not None:
            axis.plot(Tf, exact, "-", color=bookstyle.BLUE, lw=1.6, label="Exact (Onsager/Yang)")
        axis.plot(T, sim, "o", color=bookstyle.RED, ms=3.5, label=f"Metropolis MC, L = {ising.L}")
        axis.axvline(ising.Tc_exact, color=bookstyle.GREY, ls="--", lw=0.9)
        axis.set_xlabel(r"$k_BT/J$")
        axis.set_ylabel(ylab)
        axis.set_title(title, loc="left")
    ax[1, 0].set_ylim(0, 3.0)
    ax[0, 0].legend(loc="upper left")
    ax[0, 1].text(ising.Tc_exact + 0.04, 0.95, r"$T_c$", color=bookstyle.GREY)
    fig.tight_layout()
    fig.savefig("rl_2_1_ising_onsager.png")
    print(f"L = {ising.L}, sweeps: {ising.eq_sweeps} equilibration + {ising.mc_sweeps} measurement, "
          f"{len(T)} temperatures, seed = {SEED}")
    i_lo = np.argmin(abs(T - 1.5)); i_hi = np.argmin(abs(T - 3.5))
    print(f"T = {T[i_lo]:.2f}: E/N = {a[i_lo,1]:.4f} (exact {a[i_lo,5]:.4f}); |M|/N = {a[i_lo,2]:.4f} (exact {a[i_lo,6]:.4f})")
    print(f"T = {T[i_hi]:.2f}: E/N = {a[i_hi,1]:.4f} (exact {a[i_hi,5]:.4f})")

if __name__ == "__main__":
    main()

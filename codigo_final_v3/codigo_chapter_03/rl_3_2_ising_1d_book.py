"""
Reference Laboratory 3.2 (book run): 1D Ising chain, Metropolis versus the exact
transfer-matrix solution. Runs the functions of the author's script s11_ising_1d.py
without modifying them (same N, sweeps, and temperatures); this driver fixes the seed,
writes the numbers to a CSV file, and draws energy and specific heat in the book style.
"""
import csv
import numpy as np
import bookstyle
import matplotlib.pyplot as plt
import s11_ising_1d as m

SEED = 2026


def main():
    np.random.seed(SEED)
    rows = []
    for T in m.temperatures:
        e, mag, cv, chi = m.run_simulation(m.N, m.J, m.h, T, m.mc_steps, m.eq_steps)
        rows.append((T, e, cv, m.analytical_energy_h(m.J, m.h, T), m.analytical_specific_heat_h(m.J, m.h, T)))
    with open("rl_3_2_ising_1d_data.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["T", "E_sim", "Cv_sim", "E_exact", "Cv_exact"]); w.writerows(rows)
    a = np.array(rows)
    Tf = np.linspace(m.T_min, m.T_max, 400)
    bookstyle.apply()
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 3.0))
    for axis, col, exact, ylab, title in [(ax[0], 1, [m.analytical_energy_h(m.J, m.h, t) for t in Tf], r"$E/NJ$", "(a) Energy per spin"),
                                          (ax[1], 2, [m.analytical_specific_heat_h(m.J, m.h, t) for t in Tf], r"$C_V/Nk_B$", "(b) Specific heat per spin")]:
        axis.plot(Tf, exact, "-", color=bookstyle.BLUE, lw=1.6, label="Exact (transfer matrix)")
        axis.plot(a[:, 0], a[:, col], "o", color=bookstyle.RED, ms=3.2, label=f"Metropolis MC, N = {m.N}")
        axis.set_xlabel(r"$k_BT/J$"); axis.set_ylabel(ylab); axis.set_title(title, loc="left")
    ax[0].legend(loc="lower right")
    fig.tight_layout(); fig.savefig("rl_3_2_ising_1d.png")
    i = int(np.argmin(abs(a[:, 0] - 1.0)))
    k = int(np.argmax(a[:, 2]))
    print(f"N = {m.N}, h = {m.h}, {m.eq_steps} + {m.mc_steps} sweeps, {len(a)} temperatures, seed = {SEED}")
    print(f"T = {a[i,0]:.3f}: E/N = {a[i,1]:.4f} (exact {a[i,3]:.4f}); Cv/N = {a[i,2]:.4f} (exact {a[i,4]:.4f})")
    print(f"max Cv sim = {a[k,2]:.4f} at T = {a[k,0]:.3f}; exact max on grid = {max(r[4] for r in rows):.4f}")
    print(f"max |E_sim - E_exact| = {np.max(np.abs(a[:,1]-a[:,3])):.4f}")


if __name__ == "__main__":
    main()

"""
Reference Laboratory of Section 12.7.2 (book run): monolayer condensation of the attractive lattice gas
(s8_2d_phase_transition.py, corrected version). At the coexistence chemical potential
mu = -2J fixed by particle-hole symmetry, runs started from the empty and from the full
lattice stay in the dilute and in the dense phase; their coverages are compared with the exact
(1 -/+ M0)/2 from the Onsager-Yang spontaneous magnetization of the equivalent Ising model
(J_I = J/4, k_B Tc = J / [2 ln(1 + sqrt 2)] = 0.5673 J). Above Tc both starts must give 1/2.
L = 48, 3000 sweeps per run below Tc and 6000 above (first fifth discarded inside
run_lattice_gas_gcmc); three seeds below Tc and six above, where the coverage fluctuates slowly.
Writes rl_12_2_coexistence.csv and figures/rl_12_2_coexistence.png/.svg. Usage:
python rl_12_2_lattice_gas_coexistence_book.py (about 23 minutes); add the argument plot to redraw the figure.
"""
import csv, sys
import numpy as np
import mcbook_style as S
import matplotlib.pyplot as plt
sys.path.insert(0, ".")
import s8_2d_phase_transition as s8

J, L, SWEEPS, SEEDS, SEEDS_ABOVE = 1.0, 48, 3000, (1, 2, 3), (1, 2, 3, 4, 5, 6)
TS = (0.40, 0.44, 0.48, 0.52, 0.65)
TC = 1.0 / (2.0 * np.log(1.0 + np.sqrt(2.0)))


def main():
    M = L * L
    rows = []
    for T in TS:
        lo, hi = s8.onsager_yang_coverages(J, 1.0 / T)
        sweeps, seeds = (SWEEPS, SEEDS) if T < TC else (2 * SWEEPS, SEEDS_ABOVE)
        for start, init, exact in (("empty", np.zeros(M, dtype=int), lo), ("full", np.ones(M, dtype=int), hi)):
            v = np.array([s8.run_lattice_gas_gcmc(-2.0 * J, J, 1.0 / T, L, sweeps * M, init, seed=int(1000 * T) + 10 * s + (start == "full"))[0]
                          for s in seeds])
            m, e = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
            rows.append((T, start, m, e, exact))
            print(f"T = {T:.2f}, start {start:5s}: theta = {m:.4f} +/- {e:.4f}   exact {exact:.4f}", flush=True)
    with open("rl_12_2_coexistence.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["T", "start", "theta", "err", "theta_exact"]); w.writerows(rows)
    plot(rows)


def plot(rows):
    S.apply()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    Tf = np.linspace(0.30, TC, 400)
    lo = np.array([s8.onsager_yang_coverages(J, 1 / t)[0] for t in Tf]); hi = 1 - lo
    a1.plot(lo, Tf, "-", color=S.BLACK, lw=1.8, label="Onsager–Yang (exact)")
    a1.plot(hi, Tf, "-", color=S.BLACK, lw=1.8)
    a1.axhline(TC, color=S.GREY, ls=":", lw=1.4)
    for start, mk, c in (("empty", "o", S.BLUE), ("full", "s", S.VERMILION)):
        r = [x for x in rows if x[1] == start]
        a1.errorbar([x[2] for x in r], [x[0] for x in r], xerr=[x[3] for x in r], fmt=mk, color=c, mec="black", mew=0.5,
                    ms=7, capsize=0, label=f"GCMC, {start} start")
    a1.set_xlabel(r"coverage $\theta$"); a1.set_ylabel(r"$k_BT/J$"); a1.set_title(r"(a) coexistence at $\mu = -2J$")
    a1.legend(loc="lower center", fontsize=10)
    for start, mk, c in (("empty", "o", S.BLUE), ("full", "s", S.VERMILION)):
        r = [x for x in rows if x[1] == start]
        a2.errorbar([x[0] for x in r], [x[2] - x[4] for x in r], yerr=[x[3] for x in r], fmt=mk, color=c, mec="black",
                    mew=0.5, ms=7, capsize=0, label=f"{start} start")
    a2.axhline(0, color=S.BLACK, lw=1.2); a2.axvline(TC, color=S.GREY, ls=":", lw=1.4)
    a2.set_xlabel(r"$k_BT/J$"); a2.set_ylabel(r"$\theta - \theta_{\mathrm{exact}}$"); a2.set_title("(b) deviation")
    a2.legend(loc="lower left", fontsize=10)
    fig.tight_layout()
    S.save(fig, "rl_12_2_coexistence")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "plot":
        rows = [(float(r["T"]), r["start"], float(r["theta"]), float(r["err"]), float(r["theta_exact"])) for r in csv.DictReader(open("rl_12_2_coexistence.csv"))]
        plot(rows)
    else:
        main()

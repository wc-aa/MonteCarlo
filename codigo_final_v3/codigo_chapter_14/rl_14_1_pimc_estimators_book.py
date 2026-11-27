"""
Reference Laboratory 14.1 (book run): thermodynamic and centroid-virial energy estimators of the
PIMC ring polymer for the 1D harmonic oscillator at beta = 6 (s4_pimc_staging.py, corrected
version), against the exact energy of the discretized ring for each number of beads M.
Staging moves (L = 8) plus a global shift; 20000 sweeps per run, second half kept; eight seeds per M (errors from the spread over seeds).
Writes rl_14_1_pimc_estimators.csv and Figure 14.13 (figures/fig_14_rl_pimc_estimators).
Usage: python rl_14_1_pimc_estimators_book.py (about 90 seconds); python rl_14_1_pimc_estimators_book.py --plot
redraws the figure from the CSV file.
"""
import csv, sys
import numpy as np
import mcbook_style as S
import matplotlib.pyplot as plt
sys.path.insert(0, ".")
import s4_pimc_staging as s4

BETA = 6.0
MS = (8, 16, 32, 64, 128)
SEEDS = (11, 12, 13, 14, 15, 16, 17, 18)
SWEEPS = 20000


def main():
    rows = []
    for M in MS:
        th, cv, sd_th, sd_cv, x2b, xc2 = [], [], [], [], [], []
        for sd in SEEDS:
            _, paths, _ = s4.run_pimc_staging(beta=BETA, num_beads=M, num_steps=SWEEPS, stage_length=8, seed=1000 * M + sd)
            e_th = s4.thermodynamic_energy_per_config(paths, BETA, M)
            e_cv = s4.centroid_virial_energy_estimator(paths, BETA)
            th.append(e_th.mean()); cv.append(e_cv.mean())
            sd_th.append(e_th.std()); sd_cv.append(e_cv.std())
            x2b.append(np.mean(paths**2)); xc2.append(np.mean(paths.mean(axis=1)**2))
        f = lambda v: (np.mean(v), np.std(v, ddof=1) / np.sqrt(len(v)))
        (mth, eth), (mcv, ecv), (mx2, ex2), (mxc, exc) = f(th), f(cv), f(x2b), f(xc2)
        ex = s4.exact_discrete_energy(BETA, M)
        rows.append((M, ex, mth, eth, mcv, ecv, np.mean(sd_th), np.mean(sd_cv), mx2, ex2, mxc, exc))
        print(f"M = {M:3d}: exact {ex:.5f} | E_th = {mth:.4f} +/- {eth:.4f} ({(mth - ex) / eth:+.1f} s.e.), "
              f"sd per config {np.mean(sd_th):.3f} | E_cv = {mcv:.4f} +/- {ecv:.4f} ({(mcv - ex) / ecv:+.1f} s.e.), "
              f"sd per config {np.mean(sd_cv):.3f} | <x^2> bead {mx2:.4f} +/- {ex2:.4f} | <x_c^2> {mxc:.4f} +/- {exc:.4f} (1/beta = {1 / BETA:.4f})",
              flush=True)
    with open("rl_14_1_pimc_estimators.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["M", "E_exact_discrete", "E_th", "err_th", "E_cv", "err_cv", "sd_th", "sd_cv", "x2_bead", "err_x2", "xc2", "err_xc2"])
        w.writerows(rows)
    plot()


def plot():
    """Figure of the book from rl_14_1_pimc_estimators.csv (P is the number of beads, M in the script)."""
    from matplotlib.ticker import ScalarFormatter, NullFormatter
    a = np.loadtxt("rl_14_1_pimc_estimators.csv", delimiter=",", skiprows=1)
    S.apply()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    mf = np.arange(4, 257)
    a1.plot(1.0 / mf**2, [s4.exact_discrete_energy(BETA, m) for m in mf], "-", color=S.BLACK, lw=1.6,
            label="exact, discretized ring")
    a1.axhline(0.5 / np.tanh(BETA / 2), color=S.GREY, ls=":", lw=1.4, label=r"continuum, $\frac{1}{2}\coth(\beta/2)$")
    a1.errorbar(1.0 / a[:, 0]**2 * 0.97, a[:, 2], yerr=a[:, 3], fmt="s", color=S.VERMILION, mec="black", mew=0.5,
                ms=6, capsize=3, label="thermodynamic")
    a1.errorbar(1.0 / a[:, 0]**2 * 1.03, a[:, 4], yerr=a[:, 5], fmt="o", color=S.BLUE, mec="black", mew=0.5,
                ms=6, capsize=3, label="centroid virial")
    a1.set_xscale("log")
    a1.set_xlabel(r"$1/P^2$"); a1.set_ylabel(r"$E$ ($\hbar\omega$)")
    a1.set_title("(a) mean energy"); a1.legend(fontsize=10, loc="lower left")
    a2.loglog(a[:, 0], a[:, 6], "s-", color=S.VERMILION, mec="black", mew=0.5, ms=6, lw=1.6, label="thermodynamic")
    a2.loglog(a[:, 0], a[:, 7], "o-", color=S.BLUE, mec="black", mew=0.5, ms=6, lw=1.6, label="centroid virial")
    a2.loglog(a[:, 0], a[:, 6][2] * np.sqrt(a[:, 0] / a[2, 0]), ":", color=S.GREY, lw=1.4, label=r"$\propto P^{1/2}$")
    a2.set_xticks([8, 16, 32, 64, 128]); a2.set_yticks([0.2, 0.5, 1.0])
    for ax_ in (a2.xaxis, a2.yaxis):
        ax_.set_major_formatter(ScalarFormatter()); ax_.set_minor_formatter(NullFormatter())
    a2.set_xlabel("number of beads $P$"); a2.set_ylabel("standard deviation per configuration")
    a2.set_title("(b) fluctuation of the estimators"); a2.legend(fontsize=10, loc="upper left")
    fig.tight_layout()
    S.save(fig, "fig_14_rl_pimc_estimators")


if __name__ == "__main__":
    if "--plot" in sys.argv:
        plot()
    else:
        main()

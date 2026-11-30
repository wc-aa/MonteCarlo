"""
Reference Laboratory of Section 11.3.9 (book run): N2 + 3 H2 <=> 2 NH3 with null particles in the
ideal-gas limit, against the exact distribution of the extent of reaction.
Runs the corrected s2_ammonia_synthesis.py and, for comparison, the original version
(s2_ammonia_synthesis_original.py), whose acceptance carries spurious factorials of the
null particles X. Four seeds per K; mean and standard error of <N_NH3>.
Writes rl_11_1_haber.csv and figures/rl_11_1_haber.png/.svg; python rl_11_1_haber_null_particles_book.py plot
redraws the figure from the CSV file.
"""
import csv, math
import numpy as np
import mcbook_style as S
import matplotlib.pyplot as plt
import s2_ammonia_synthesis as fixed
import s2_ammonia_synthesis_original as orig

KS = np.array([1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1])
SEEDS = (101, 102, 103, 104)
ARGS = dict(N_tot=80, rho=0.005, beta=1.0, n_steps=12000, n_eq=3000, trial_ratio=0.4,
            sigmas=[3.7, 2.7, 2.9, 0.0], epsilons=[0.0, 0.0, 0.0, 0.0])


def exact(K, with_x_factorial):
    w = np.array([K**x / (math.factorial(16 - x) * math.factorial(48 - 3 * x) * math.factorial(2 * x)
                          * (math.factorial(16 + 2 * x) if with_x_factorial else 1)) for x in range(17)])
    return float(np.sum(2 * np.arange(17) * w) / w.sum())


def runs(mod, K):
    v = []
    for s in SEEDS:
        np.random.seed(s)
        v.append(mod.run_simulation(Kc=K, **ARGS))
    v = np.array(v)
    return v.mean(), v.std(ddof=1) / np.sqrt(len(v))


def main():
    rows = []
    for K in KS:
        mf, ef = runs(fixed, K); mo, eo = runs(orig, K)
        rows.append((K, mf, ef, exact(K, False), mo, eo, exact(K, True)))
        print("K = %.0e: corrected %.3f +/- %.3f (exact %.3f) | original %.3f +/- %.3f (exact %.3f, its own circular reference %.3f)"
              % (K, mf, ef, exact(K, False), mo, eo, exact(K, False), exact(K, True)), flush=True)
    with open("rl_11_1_haber.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["K", "NH3_corrected", "err_corrected", "NH3_exact", "NH3_original", "err_original", "NH3_original_reference"])
        w.writerows(rows)
    plot()


def plot():
    a = np.array([[float(v) for v in r] for r in list(csv.reader(open("rl_11_1_haber.csv")))[1:]])
    S.apply()
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    kk = np.logspace(-6.3, -0.7, 120)
    ax.semilogx(kk, [exact(k, False) for k in kk], "-", color=S.BLACK, lw=1.6, label="exact (ideal gas)")
    ax.errorbar(a[:, 0], a[:, 1], yerr=a[:, 2], fmt="o", color=S.BLUE, mec="black", mew=0.5, ms=7, capsize=0,
                label="null particles, corrected acceptance")
    ax.errorbar(a[:, 0], a[:, 4], yerr=a[:, 5], fmt="s", mfc="none", mec=S.VERMILION, ecolor=S.VERMILION, mew=1.4,
                ms=8, capsize=0, label=r"original acceptance (spurious factors of X)")
    ax.semilogx(kk, [exact(k, True) for k in kk], ":", color=S.VERMILION, lw=1.4, label="its circular reference")
    ax.set_xlabel(r"$K$ (dimensionless, volume factor absorbed)")
    ax.set_ylabel(r"$\langle N_{\mathrm{NH_3}} \rangle$")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    S.save(fig, "rl_11_1_haber")


if __name__ == "__main__":
    import sys
    plot() if sys.argv[1:] == ["plot"] else main()

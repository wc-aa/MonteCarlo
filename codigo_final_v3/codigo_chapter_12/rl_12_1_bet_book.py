"""
Reference Laboratory of Section 12.5.8 (book run): multilayer adsorption of the BET column model
(s7_bet_multilayer.py, corrected version) against the exact BET isotherm of the same model,
C = exp[-beta (eps_1 - eps_L)], with no fitted parameter.
L = 20 (400 independent columns), 2000 sweeps per point (first fifth discarded), eight seeds
per x; mean and standard error over seeds. Writes rl_12_1_bet.csv and figures/rl_12_1_bet.png/.svg. Usage: python rl_12_1_bet_book.py (about 7 minutes);
python rl_12_1_bet_book.py plot redraws the figure from the CSV file.
"""
import csv, sys
import numpy as np
import mcbook_style as S
import matplotlib.pyplot as plt
sys.path.insert(0, ".")
import s7_bet_multilayer as s7

BETA, EPS1, EPSL, L = 1.0, -2.0, 0.0, 20
X = np.round(np.arange(0.05, 0.801, 0.05), 2)
SEEDS = (1, 2, 3, 4, 5, 6, 7, 8)
STEPS = 2000 * L * L


def main():
    C = s7.bet_C(EPS1, EPSL, BETA)
    rows = []
    for x in X:
        v = np.array([s7.run_bet_gcmc(float(x), EPS1, EPSL, BETA, L=L, n_steps=STEPS, max_layers=200, seed=1000 * s + int(100 * x))
                      for s in SEEDS])
        m, e = v.mean(), v.std(ddof=1) / np.sqrt(len(v))
        ex = s7.bet_isotherm(x, C)
        rows.append((x, m, e, ex))
        print(f"x = {x:.2f}: <n> = {m:.4f} +/- {e:.4f}   BET exact {ex:.4f}   ({(m - ex) / e:+.1f} s.e.)", flush=True)
    with open("rl_12_1_bet.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["x", "n_sim", "err", "n_BET_exact"]); w.writerows(rows)
    plot()


def plot():
    rows = [[float(r[k]) for k in ("x", "n_sim", "err", "n_BET_exact")] for r in csv.DictReader(open("rl_12_1_bet.csv"))]
    a = np.array(rows)
    C = s7.bet_C(EPS1, EPSL, BETA)
    S.apply()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    xf = np.linspace(0.01, 0.82, 200)
    a1.plot(xf, s7.bet_isotherm(xf, C), "-", color=S.BLACK, lw=1.8, label=f"exact BET, $C = e^{{2}} = {C:.2f}$")
    a1.errorbar(a[:, 0], a[:, 1], yerr=a[:, 2], fmt="o", color=S.BLUE, mec="black", mew=0.5, ms=7, capsize=0,
                label="GCMC, column model")
    a1.set_xlabel(r"relative pressure $x = p/p_0$"); a1.set_ylabel(r"$\langle n \rangle$ (layers per site)")
    a1.set_title("(a) isotherm"); a1.legend(loc="upper left")
    a2.axhline(0, color=S.BLACK, lw=1.2)
    a2.errorbar(a[:, 0], (a[:, 1] - a[:, 3]) / a[:, 3], yerr=a[:, 2] / a[:, 3], fmt="o", color=S.BLUE, mec="black",
                mew=0.5, ms=7, capsize=0)
    a2.set_xlabel(r"relative pressure $x = p/p_0$"); a2.set_ylabel("relative deviation from exact BET")
    a2.set_title("(b) deviation")
    fig.tight_layout()
    S.save(fig, "rl_12_1_bet")


if __name__ == "__main__":
    plot() if sys.argv[1:] == ["plot"] else main()

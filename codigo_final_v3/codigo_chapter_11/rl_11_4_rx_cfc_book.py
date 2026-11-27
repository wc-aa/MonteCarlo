"""
Reference Laboratory of Section 11.4.6 (book run): direct reaction moves against a fractional reaction
path for A + B <-> C + D (a model esterification whose products differ in size from the reactants:
sigma_C = 1.5, sigma_D = 0.8, sigma_A = sigma_B = 1) in a Lennard-Jones liquid (engine rx_cfc.py).
64 molecules, initially 20 A, 20 B, 12 C, 12 D; T = 1.5; ln K = 2; NVT; 60% reactive attempts;
equilibration 600 cycles, production 12000 cycles.
(a) Ideal mixture (interactions off): both methods against the exact distribution of N_C.
(b) Interacting liquid at reduced densities 0.5 ... 0.85, three independent runs per point: mean N_C from
    both methods (they must agree within the standard error over the runs),
    acceptance of the reactive steps, and composition changes per 10^4 one-molecule energy
    evaluations (the cost measure of Section 11.7.4).
Writes rl_11_4_rx_cfc.csv and figures/rl_11_4_rx_cfc.png/.svg.
Usage: python rl_11_4_rx_cfc_book.py (about 16 minutes on two processor cores); python rl_11_4_rx_cfc_book.py plot.
"""
import csv
from multiprocessing import Pool
import time
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S
import rx_cfc as R

N0 = (20, 20, 12, 12)
T, LNK = 1.5, 2.0
RHOS = (0.5, 0.65, 0.8, 0.85)
N_EQ, N_PROD = 600, 12000
SEEDS, PROCS = 3, 2


def _job(a):
    mode, rho, seed, inter = a
    return a, R.run(mode, N0, rho, T, LNK, N_EQ, N_PROD, seed=seed, interactions=inter)


def main():
    t0 = time.time()
    rows = []
    nc, p = R.exact_ideal(N0, LNK)
    jobs = [(m, 0.7, 1, False) for m in ("direct", "cfc")] + \
           [(m, rho, 100 * (k + 1) + s, True) for k, rho in enumerate(RHOS) for m in ("direct", "cfc") for s in range(SEEDS)]
    with Pool(PROCS) as pool:
        res = dict(pool.map(_job, jobs))
    print(f"(a) Ideal mixture: exact <N_C> = {nc @ p:.3f}")
    for mode in ("direct", "cfc"):
        r = res[(mode, 0.7, 1, False)]
        h = r["hist"][nc]
        print(f"    {mode:6s}: <N_C> = {r['mean']:.3f} +/- {r['err']:.3f}; largest |P - P_exact| = {np.abs(h - p).max():.4f}; "
              f"composition changes {r['changes']}", flush=True)
        rows.append(("ideal", mode, 0.0, r["mean"], r["err"], 0, r["changes"], 0))
        np.save(f"rl_11_4_rx_cfc_ideal_{mode}.npy", np.vstack([nc, p, h]))
    print(f"(b) Lennard-Jones liquid, T = 1.5, ln K = 2; {SEEDS} independent runs per point (mean and standard error over the runs)")
    print("    density  method  <N_C>            reactive acceptance   changes   changes per 1e4 energy evaluations")
    for k, rho in enumerate(RHOS):
        for mode in ("direct", "cfc"):
            rr = [res[(mode, rho, 100 * (k + 1) + s, True)] for s in range(SEEDS)]
            means = np.array([r["mean"] for r in rr])
            m, e = means.mean(), means.std(ddof=1) / np.sqrt(SEEDS)
            acc = np.mean([r["acc"]["direct"] if mode == "direct" else r["acc"]["level"] for r in rr])
            ch = sum(r["changes"] for r in rr)
            eff = ch / sum(r["energy_per_cycle"] * N_PROD for r in rr) * 1e4
            print(f"    {rho:7.2f}  {mode:6s}  {m:6.2f} +/- {e:.2f}   {acc:19.4f}   {ch:7d}   {eff:10.2f}", flush=True)
            rows.append(("lj", mode, rho, m, e, acc, ch, eff))
    with open("rl_11_4_rx_cfc.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "method", "density", "N_C", "err", "acceptance", "changes", "changes_per_1e4_energies"])
        w.writerows(rows)
    plot()
    print(f"Total running time: {time.time() - t0:.0f} s")


def plot():
    rows = list(csv.reader(open("rl_11_4_rx_cfc.csv")))[1:]
    S.apply()
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14.0, 4.3))
    d = np.load("rl_11_4_rx_cfc_ideal_direct.npy")
    e = np.load("rl_11_4_rx_cfc_ideal_cfc.npy")
    a.bar(d[0], d[1], width=0.75, color=S.SKY, edgecolor=S.BLUE, label="exact")
    a.plot(d[0], d[2], "o", color=S.BLUE, mec="black", mew=0.5, ms=7, label="direct moves")
    a.plot(e[0], e[2], "s", mfc="none", mec=S.VERMILION, mew=1.4, ms=8, label="fractional path")
    a.set_xlim(14.5, 32.5)
    a.set_xlabel(r"$N_C$")
    a.set_ylabel(r"$P(N_C)$")
    a.set_title("(a) ideal mixture")
    a.legend(loc="upper left", fontsize=9)
    for mode, col, mk, lab in (("direct", S.BLUE, "o", "direct moves"), ("cfc", S.VERMILION, "s", "fractional path")):
        q = np.array([[float(r[2]), float(r[3]), float(r[4]), float(r[5]), float(r[7])] for r in rows if r[0] == "lj" and r[1] == mode])
        b.errorbar(q[:, 0], q[:, 1], yerr=q[:, 2], fmt=mk + "-", color=col, lw=1.6, mec="black", mew=0.5, ms=7, capsize=0, label=lab)
        c.semilogy(q[:, 0], np.maximum(q[:, 4], 1e-2), mk + "-", color=col, lw=1.6, mec="black", mew=0.5, ms=7, label=lab)
    b.set_xlabel(r"density $\rho$")
    b.set_ylabel(r"$\langle N_C \rangle$")
    b.set_title("(b) equilibrium composition")
    b.legend(loc="upper right", fontsize=9)
    c.set_xlabel(r"density $\rho$")
    c.set_ylabel(r"changes per $10^4$ energy evaluations")
    c.set_title("(c) cost of a composition change")
    c.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    S.save(fig, "rl_11_4_rx_cfc")


if __name__ == "__main__":
    import sys
    plot() if sys.argv[1:] == ["plot"] else main()

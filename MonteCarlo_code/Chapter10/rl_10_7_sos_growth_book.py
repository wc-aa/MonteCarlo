"""
Reference Laboratory of Section 10.7.4 (book run): SOS growth by KMC (sos_kmc.py).
L = 128 columns, deposition flux F = 1 monolayer per unit time, bond energy beta E_nn = 1, no desorption.
(a) Random deposition (no hops): every column receives a Poisson number of atoms, so the exact roughness is
    w^2 = F t (1 - 1/L). Sixteen replicas.
(b) Hops only (no flux), L = 8: the bond-counting hop rule must sample the equilibrium of the SOS energy
    (E_nn/2) sum |h_{i+1} - h_i|, whose height differences have weight q^|d| with q = exp(-beta E_nn/2)
    (conditioned on a zero sum). Time-weighted and event-weighted histograms against the exact distribution.
(c) Deposition with surface diffusion, hop prefactor k_h = nu_h exp(-beta E_h) = 10, 100, 1000: roughness
    against the deposited thickness, an effective exponent fitted between 2 and 100 ML, and the equilibrium
    roughness of the same SOS surface as a reference. Four replicas per case.
w is reported as the square root of the replica average of w^2. Writes rl_10_7_sos.csv, rl_10_7_steps.csv,
rl_10_7_profiles.csv, and figures/rl_10_7_sos_growth.png/.svg.
Usage: python rl_10_7_sos_growth_book.py (about 10 minutes); python rl_10_7_sos_growth_book.py plot.
"""
import csv
import time
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S
import sos_kmc as m

L = 128
THETA = np.unique(np.round(np.logspace(np.log10(0.5), 2, 18), 2))
CASES = [("random deposition", 0.0), ("k_h = 10", 10.0), ("k_h = 100", 100.0), ("k_h = 1000", 1000.0)]
REPL = 4
REPL_RD = 16
Q = np.exp(-0.5)                        # beta E_nn / 2 with beta E_nn = 1


def main():
    t0 = time.time()
    m.self_test()
    print("Self-test passed: deposited mass = number of deposition events; hops conserve mass")
    rows, prof = [], []
    for c, (label, kh) in enumerate(CASES):
        if c == 1:
            steps()
        W, nev = [], 0
        nrep = REPL_RD if kh == 0.0 else REPL
        for r in range(nrep):
            w, s = m.run(L, THETA, seed=100 * c + r, nu_h=kh, E_h=0.0, E_nn=1.0)
            W.append(w)
            if r == 0:
                prof.append((label, s.h - s.h.mean()))
        W2 = np.array(W) ** 2                     # replica average of w^2; w is reported as its square root
        wm = np.sqrt(W2.mean(axis=0))
        we = W2.std(axis=0, ddof=1) / np.sqrt(nrep) / (2 * wm)
        sel = (THETA >= 2) & (THETA <= 100)
        beta_eff = np.polyfit(np.log(THETA[sel]), np.log(wm[sel]), 1)[0]
        print(f"{label:18s}: w at 1, 10, 100 ML = {wm[np.argmin(abs(THETA - 1))]:.3f}, "
              f"{wm[np.argmin(abs(THETA - 10))]:.3f}, {wm[-1]:.3f} (+/- {we[-1]:.3f}); "
              f"effective exponent (2-100 ML) {beta_eff:.3f}", flush=True)
        if kh == 0.0:
            exact = np.sqrt(THETA * (1 - 1 / L))
            print(f"{'':18s}  exact sqrt(F t (1 - 1/L)) at 1, 10, 100 ML = {exact[np.argmin(abs(THETA - 1))]:.3f}, "
                  f"{exact[np.argmin(abs(THETA - 10))]:.3f}, {exact[-1]:.3f}; largest deviation over {len(THETA)} "
                  f"thicknesses {np.max(np.abs(wm - exact) / we):.1f} standard errors ({nrep} replicas)")
        for th, a, e in zip(THETA, wm, we):
            rows.append((label, kh, th, a, e))
    weq = m.equilibrium_width(L, Q, 20000, seed=7)
    print(f"Equilibrium roughness of the SOS ring, L = {L}, beta E_nn = 1 (20000 exact samples): w_eq = {weq:.2f}")
    rows.append(("equilibrium", 0.0, 0.0, weq, 0.0))
    with open("rl_10_7_sos.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "k_h", "thickness_ML", "w", "w_err"])
        w.writerows(rows)
    with open("rl_10_7_profiles.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case"] + [f"h{i}" for i in range(L)])
        for label, h in prof:
            w.writerow([label] + list(h))
    plot()
    print(f"Total running time: {time.time() - t0:.0f} s")


def steps():
    ex = m.exact_step_distribution(8, Q)
    P_t, s = m.step_histogram(8, 400_000, seed=5, h0=20, time_weighted=True, nu_h=1.0, E_nn=1.0)
    P_e, _ = m.step_histogram(8, 400_000, seed=5, h0=20, time_weighted=False, nu_h=1.0, E_nn=1.0)
    print("Hops only, L = 8, 400000 events (first half discarded): distribution of height differences d")
    print("      d    exact    KMC, time-weighted   KMC, event-weighted")
    for d in range(0, 6):
        print(f"     {d:2d}   {ex[d]:.4f}   {P_t.get(d, 0):.4f}               {P_e.get(d, 0):.4f}")
    dev_t = max(abs(P_t.get(d, 0) - ex[d]) for d in range(-8, 9))
    dev_e = max(abs(P_e.get(d, 0) - ex[d]) for d in range(-8, 9))
    print(f"     largest |difference| for |d| <= 8: time-weighted {dev_t:.4f}, event-weighted {dev_e:.4f}; "
          f"mass {s.h.sum()} = {8 * 20}", flush=True)
    with open("rl_10_7_steps.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["d", "exact", "time_weighted", "event_weighted"])
        for d in range(-8, 9):
            w.writerow([d, ex[d], P_t.get(d, 0), P_e.get(d, 0)])


def plot():
    rows = list(csv.reader(open("rl_10_7_sos.csv")))[1:]
    weq = [float(r[3]) for r in rows if r[0] == "equilibrium"][0]
    st = np.array([[float(v) for v in r] for r in list(csv.reader(open("rl_10_7_steps.csv")))[1:]])
    prof = {r[0]: np.array(r[1:], float) for r in list(csv.reader(open("rl_10_7_profiles.csv")))[1:]}
    S.apply()
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14.5, 4.3), gridspec_kw=dict(width_ratios=[1.2, 1, 1]))
    th = np.logspace(np.log10(0.5), 2, 100)
    a.loglog(th, np.sqrt(th * (1 - 1 / L)), "--", color=S.BLACK, lw=1.6, label=r"exact, $w^2 = Ft\,(1 - 1/L)$")
    a.axhline(weq, ls=":", color=S.BLACK, lw=1.4, label=r"equilibrium SOS, $w_{\rm eq}$")
    cols = {"random deposition": S.GREY, "k_h = 10": S.BLUE, "k_h = 100": S.GREEN, "k_h = 1000": S.VERMILION}
    marks = {"random deposition": "o", "k_h = 10": "s", "k_h = 100": "^", "k_h = 1000": "D"}
    for label, col in cols.items():
        d = np.array([[float(r[2]), float(r[3]), float(r[4])] for r in rows if r[0] == label])
        nice = label if label == "random deposition" else r"$k_h = %s$" % label.split("= ")[1]
        a.errorbar(d[:, 0], d[:, 1], yerr=d[:, 2], fmt=marks[label], color=col, mec="black", mew=0.4, ms=6, capsize=0,
                   label=nice)
    a.set_xlabel("deposited thickness $Ft$ (ML)")
    a.set_ylabel("roughness $w$")
    a.set_title(r"(a) growth, $L = 128$")
    a.legend(loc="lower right", fontsize=9)
    b.semilogy(st[:, 0], st[:, 1], "-", color=S.BLACK, lw=1.4, label="exact equilibrium")
    b.semilogy(st[:, 0], st[:, 2], "o", color=S.BLUE, mec="black", mew=0.5, ms=7, label="KMC, time-weighted")
    b.semilogy(st[:, 0], st[:, 3], "s", mfc="none", mec=S.VERMILION, mew=1.3, ms=8, label="KMC, event-weighted")
    b.set_xlabel(r"height difference $d = h_{i+1} - h_i$")
    b.set_ylabel("probability")
    b.set_title(r"(b) hops only, $L = 8$")
    b.legend(loc="lower center", fontsize=9)
    x = np.arange(L)
    c.step(x, prof["random deposition"], where="mid", color=S.GREY, lw=1.2, label="random deposition")
    c.step(x, prof["k_h = 100"], where="mid", color=S.GREEN, lw=1.6, label=r"$k_h = 100$")
    c.set_xlabel("column $i$")
    c.set_ylabel(r"$h_i - \bar{h}$ (ML)")
    c.set_title("(c) profiles at 100 ML")
    c.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    S.save(fig, "rl_10_7_sos_growth")


if __name__ == "__main__":
    import sys
    plot() if sys.argv[1:] == ["plot"] else main()

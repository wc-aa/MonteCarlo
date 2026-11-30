"""
Reference Laboratory of Section 9.5.3 (book run): explicit Monte Carlo of
(a) the swelling of a weak polyacid gel in equilibrium with a salt reservoir at fixed pH, and
(b) the partitioning of Na+, Ca2+, and Cl- into a rigid pore with ionizable walls,
both compared with the ideal mean-field solution (Flory-Rehner + Donnan + regulation).
Uses run_mc(), mean_field_gel(), and regulated_phase() of gel_pore_mc.py.
Writes rl_9_3_gel.csv, rl_9_3_pore.csv, and figures/rl_9_3_gel_pore.png/.svg.
Usage: python rl_9_3_gel_pore_book.py (runs, about 8 minutes); python rl_9_3_gel_pore_book.py plot (figure only).
"""
import csv
import time
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S
import gel_pore_mc as g

PKA_GEL, N_A, V0 = 5.0, 200, 2000.0
NETWORK = dict(V0=V0, Vp=200.0, v_s=0.018, chi=0.5, N_ch=80.0)
PKA_PORE, N_S, V_PORE = 6.0, 200, 2000.0
C_S, C_CA = 0.01, 0.001
KAPPA = 1.0
PH = np.arange(3.0, 9.01, 0.5)


def main():
    t0 = time.time()
    g.self_test()
    # ---------------------------------------------------------------- (a) gel
    rows_g = []
    print("(a) Weak polyacid gel: N_A = 200, V_0 = 2000 (c_A = 0.10 at V_0), pKa = 5, v_s = 0.018,")
    print("    phi_0 = 0.1, chi = 0.5, N_ch = 80, kappa_c = 1; 1.2 x 10^6 moves per state, 2 x 10^5 discarded")
    print("c_s    pH    Q_MC              Q_mean_field   alpha_MC   alpha_mean_field   <Q_net>   acc(V)")
    for k, cs in enumerate((0.01, 0.10)):
        sp = [(+1, cs), (-1, cs)]
        for j, pH in enumerate(PH):
            r = g.run_mc(pH, sp, N_A, PKA_GEL, V0, kappa_c=KAPPA, network=NETWORK,
                         n_moves=1_200_000, equil=200_000, seed=300 + 20 * k + j)
            mf = g.mean_field_gel(pH, sp, N_A, PKA_GEL, NETWORK)
            rows_g.append((cs, pH, r["V"] / V0, r["V_err"] / V0, mf["V"] / V0, r["alpha"], mf["alpha"], r["Q"]))
            print(f"{cs:4.2f}  {pH:4.1f}  {r['V'] / V0:6.3f} +/- {r['V_err'] / V0:5.3f}   {mf['V'] / V0:6.3f}"
                  f"         {r['alpha']:.3f}      {mf['alpha']:.3f}            {r['Q']:5.2f}    {r['acc_V']:.2f}")
    with open("rl_9_3_gel.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["c_salt", "pH", "Q_MC", "Q_MC_err", "Q_mean_field", "alpha_MC", "alpha_mean_field", "Qnet_mean"])
        w.writerows(rows_g)
    ag = np.array(rows_g)
    dev = np.abs(ag[:, 2] - ag[:, 4]) / ag[:, 4]
    print(f"largest relative deviation of Q from the mean field: {100 * dev.max():.1f} % "
          f"(c_s = {ag[dev.argmax(), 0]:.2f}, pH {ag[dev.argmax(), 1]:.1f})")

    # ---------------------------------------------------------------- (b) pore
    sp = [(+1, C_S), (+2, C_CA), (-1, C_S + 2 * C_CA)]
    rows_p = []
    print("\n(b) Rigid pore: N_S = 200 acid groups in V = 2000 (c = 0.10), pKa = 6; reservoir NaCl 0.01 + CaCl2 0.001;")
    print("    kappa_c = 1; 2 x 10^6 moves per state, 2 x 10^5 discarded")
    print("pH    alpha    K_Na (MF)        K_Ca (MF)          K_Cl (MF)        K_Ca/K_Na^2")
    for j, pH in enumerate(PH):
        r = g.run_mc(pH, sp, N_S, PKA_PORE, V_PORE, kappa_c=KAPPA, n_moves=2_000_000, equil=200_000, seed=500 + j)
        mf = g.regulated_phase(pH, sp, N_S / V_PORE, PKA_PORE)
        K = [c / s[1] for c, s in zip(r["c"], sp)]
        Km = [c / s[1] for c, s in zip(mf["c"], sp)]
        rows_p.append((pH, r["alpha"], mf["alpha"], *K, *Km))
        print(f"{pH:4.1f}  {r['alpha']:.3f}   {K[0]:5.2f} ({Km[0]:5.2f})    {K[1]:6.2f} ({Km[1]:6.2f})"
              f"    {K[2]:5.3f} ({Km[2]:5.3f})     {K[1] / K[0] ** 2:5.2f}")
    with open("rl_9_3_pore.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["pH", "alpha_MC", "alpha_mean_field", "K_Na_MC", "K_Ca_MC", "K_Cl_MC",
                    "K_Na_mean_field", "K_Ca_mean_field", "K_Cl_mean_field"])
        w.writerows(rows_p)
    plot()
    print(f"Total running time: {time.time() - t0:.0f} s")


def plot():
    """Draws the figure from rl_9_3_gel.csv and rl_9_3_pore.csv."""
    ag = np.loadtxt("rl_9_3_gel.csv", delimiter=",", skiprows=1)
    ap = np.loadtxt("rl_9_3_pore.csv", delimiter=",", skiprows=1)
    sp = [(+1, C_S), (+2, C_CA), (-1, C_S + 2 * C_CA)]
    S.apply()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    pf = np.linspace(3.0, 9.0, 61)
    for cs, col, mk in ((0.01, S.VERMILION, "o"), (0.10, S.BLUE, "s")):
        spg = [(+1, cs), (-1, cs)]
        ax1.plot(pf, [g.mean_field_gel(p, spg, N_A, PKA_GEL, NETWORK)["V"] / V0 for p in pf], "-", color=col,
                 label=fr"mean field, $c_s = {cs:.2f}$")
        sel = ag[ag[:, 0] == cs]
        ax1.errorbar(sel[:, 1], sel[:, 2], yerr=sel[:, 3], fmt=mk, color=col, mec="black", mew=0.6, ms=7,
                     capsize=0, label=fr"Monte Carlo, $c_s = {cs:.2f}$")
    ax1.set_xlabel(r"pH$_{\mathrm{res}}$")
    ax1.set_ylabel(r"swelling ratio $Q = V/V_0$")
    ax1.set_title("(a)")
    ax1.legend(loc="upper left", fontsize=10)
    mfp = [g.regulated_phase(p, sp, N_S / V_PORE, PKA_PORE) for p in pf]
    for i, (lab, col, mk) in enumerate(((r"Na$^+$", S.BLUE, "o"), (r"Ca$^{2+}$", S.VERMILION, "s"),
                                        (r"Cl$^-$", S.GREEN, "^"))):
        ax2.semilogy(pf, [m["c"][i] / sp[i][1] for m in mfp], "-", color=col)
        ax2.semilogy(ap[:, 0], ap[:, 3 + i], mk, color=col, mec="black", mew=0.6, ms=7, label=lab)
    ax2.axhline(1.0, color=S.GREY, lw=1.0, ls=":")
    ticks = [0.2, 0.5, 1, 2, 5, 10, 20]
    ax2.set_yticks(ticks)
    ax2.set_yticklabels([f"{t:g}" for t in ticks])
    ax2.minorticks_off()
    ax2.set_xlabel(r"pH$_{\mathrm{res}}$")
    ax2.set_ylabel(r"partition coefficient $K_i$")
    ax2.set_title("(b)")
    ax2.legend(loc="center left")
    fig.tight_layout()
    S.save(fig, "rl_9_3_gel_pore")


if __name__ == "__main__":
    import sys
    plot() if sys.argv[1:] == ["plot"] else main()

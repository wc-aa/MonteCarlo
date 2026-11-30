"""
Reference Laboratory of Section 9.4.6 (book run): Donnan potential and charge regulation
sampled with explicit ion exchanges, compared with the mean-field solutions of Sections
9.4.2-9.4.4.

Part 1: fixed charge. Uses run_gibbs_donnan() of the author's script
s8_donnan_iones_explicitos.py and donnan_potential_mV() of s4_donnan_equilibrio.py without
modifying them (same parameters and seeds as in the original script).
Part 2: charge regulation. The fixed charge is replaced by N_A = 100 acid groups that exchange
protons with the reservoir at the imposed pH (donnan_regulation_mc.py); the mean-field
reference is regulated_acid() of donnan_mean_field.py.
Both parts also report the mean field of the same capacitor Hamiltonian, Phi = kappa_c <Q>.
Writes rl_9_2_donnan.csv, rl_9_2_regulation.csv, and figures/rl_9_2_donnan_regulation.png/.svg.
"""
import csv
import math
import time
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S
import s8_donnan_iones_explicitos as m
import s4_donnan_equilibrio as s4
import donnan_regulation_mc as reg
import donnan_mean_field as tb

KT_MV = 25.693


def capacitor_phi_fixed(c_fix, c_salt, V_in=1000.0, kappa_c=0.08):
    """Phi = kappa_c V_in [c_s e^-Phi - c_s e^Phi - c_fix], solved by bisection."""
    lo, hi = -20.0, 0.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid - kappa_c * V_in * (c_salt * math.exp(-mid) - c_salt * math.exp(mid) - c_fix) > 0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


def main():
    t0 = time.time()
    # ---------------------------------------------------------------- part 1: fixed charge
    c_fix = 0.10
    c_salt = [0.02, 0.05, 0.10, 0.30]
    rows1 = []
    print("Part 1. Fixed charge c_fix = 0.10, kappa_c = 0.08, V_out/V_in = 20")
    print("c_salt   psi_sim(mV)   psi_mean_field(mV)   rel.diff   psi_capacitor_mean_field(mV)")
    for cs in c_salt:
        res = m.run_gibbs_donnan(c_fix, cs, seed=int(cs * 1000) + 1)
        ana = float(s4.donnan_potential_mV(cs, c_fix))
        cap = KT_MV * capacitor_phi_fixed(c_fix, cs)
        rows1.append((cs, res["psi_D_sim"], ana, abs(res["psi_D_sim"] - ana) / abs(ana), cap))
        print(f"{cs:6.2f}   {res['psi_D_sim']:11.2f}   {ana:18.2f}   {100 * rows1[-1][3]:7.1f} %   {cap:14.2f}")
    with open("rl_9_2_donnan.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["c_salt", "psi_D_sim_mV", "psi_D_mean_field_mV", "rel_diff", "psi_D_capacitor_mean_field_mV"])
        w.writerows(rows1)

    # ---------------------------------------------------------------- part 2: charge regulation
    pKa, c_acid = 5.0, 0.10
    pH_grid = np.arange(2.0, 9.01, 0.5)
    rows2 = []
    print("\nPart 2. Charge regulation: N_A = 100 groups (c_A = 0.10), pKa = 5, kappa_c = 0.08,")
    print("grand-canonical reservoir; 3 x 10^5 moves per state, the first 10^5 discarded")
    print("c_salt   pH    alpha_MC          alpha_mean_field   alpha_capacitor_MF   alpha_HH   <Q>")
    for k, cs in enumerate((0.01, 0.10)):
        for j, pH in enumerate(pH_grid):
            r = reg.run_regulated_gel(pH, cs, pKa=pKa, c_acid=c_acid, seed=100 * k + j + 1)
            mf = tb.regulated_acid(pH, pKa, c_acid, cs)["alpha"]
            cap = reg.capacitor_mean_field(pH, cs, pKa=pKa, c_acid=c_acid)["alpha"]
            hh = tb.hh_fraction(pH, pKa)
            rows2.append((cs, pH, r["alpha"], r["alpha_err"], mf, cap, hh, r["Q"]))
            print(f"{cs:6.2f}  {pH:4.1f}  {r['alpha']:.4f} +/- {r['alpha_err']:.4f}   {mf:.4f}"
                  f"             {cap:.4f}               {hh:.4f}   {r['Q']:6.1f}")
    with open("rl_9_2_regulation.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["c_salt", "pH", "alpha_MC", "alpha_MC_err", "alpha_mean_field", "alpha_capacitor_mean_field",
                    "alpha_HH", "Q_mean"])
        w.writerows(rows2)
    a2 = np.array(rows2)
    for cs in (0.01, 0.10):
        sel = a2[a2[:, 0] == cs]
        i = int(np.argmax(np.abs(sel[:, 2] - sel[:, 4])))
        print(f"c_salt = {cs:.2f}: largest |alpha_MC - alpha_mean_field| = {abs(sel[i, 2] - sel[i, 4]):.3f} at pH {sel[i, 1]:.1f};"
              f" largest |alpha_MC - alpha_capacitor_MF| = {np.max(np.abs(sel[:, 2] - sel[:, 5])):.3f}")

    # ---------------------------------------------------------------- figure
    S.apply()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    a1 = np.array(rows1)
    cf = np.logspace(np.log10(0.01), np.log10(0.5), 200)
    ax1.semilogx(cf, s4.donnan_potential_mV(cf, c_fix), "-", color=S.BLUE, label="ideal mean field")
    ax1.semilogx(cf, [KT_MV * capacitor_phi_fixed(c_fix, c) for c in cf], ":", color=S.GREY, lw=2.0,
                 label="mean field, same capacitor energy")
    ax1.semilogx(a1[:, 0], a1[:, 1], "o", color=S.VERMILION, mec="black", mew=0.6, ms=8, label="explicit ion transfers")
    ax1.set_xlabel(r"$c_s$ (reduced units)")
    ax1.set_ylabel(r"$\Delta\psi_D$ (mV)")
    ax1.set_title("(a)")
    ax1.legend(loc="lower right")
    pf = np.linspace(2.0, 9.0, 300)
    ax2.plot(pf, [tb.hh_fraction(p, pKa) for p in pf], "--", color=S.BLACK, lw=1.6, label="Henderson–Hasselbalch")
    for cs, col, mk in ((0.01, S.VERMILION, "o"), (0.10, S.BLUE, "s")):
        sel = a2[a2[:, 0] == cs]
        ax2.plot(pf, [tb.regulated_acid(p, pKa, c_acid, cs)["alpha"] for p in pf], "-", color=col,
                 label=fr"mean field, $c_s = {cs:.2f}$")
        ax2.plot(pf, [reg.capacitor_mean_field(p, cs, pKa=pKa, c_acid=c_acid)["alpha"] for p in pf], ":",
                 color=col, lw=1.6)
        ax2.plot(sel[:, 1], sel[:, 2], mk, color=col, mec="black", mew=0.6, ms=7, label=fr"Monte Carlo, $c_s = {cs:.2f}$")
    ax2.set_xlabel(r"pH$_{\mathrm{res}}$")
    ax2.set_ylabel(r"$\langle\alpha\rangle$")
    ax2.set_title("(b)")
    ax2.legend(loc="upper left", fontsize=10)
    fig.tight_layout()
    S.save(fig, "rl_9_2_donnan_regulation")
    print(f"Total running time: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()

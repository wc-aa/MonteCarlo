"""
Reference Laboratory of Section 11.4.11 (book run): ammonia synthesis N2 + 3 H2 <-> 2 NH3 at high
pressure by reactive NPT Monte Carlo (engine haber_rxnpt.py), stoichiometric feed (40 N2 + 120 H2),
T = 673 and 773 K, P = 100 ... 1000 bar.
(a) Ideal gas (interactions switched off): Rx-NPT against the exact distribution of the extent of
    reaction for the same finite system and against the macroscopic mass-action law.
(b) Single-site Lennard-Jones molecules (Poling et al. 2001): effect of the interactions on the
    equilibrium NH3 mole fraction, measured against (a).
Equilibration 600 cycles (step sizes tuned), production 3000 cycles in 5 blocks; a cycle is N
attempts (30% reactive, 70% displacements) plus one volume move. Writes rl_11_4_haber.csv and
figures/rl_11_4_haber_rxnpt.png/.svg. Usage: python rl_11_4_haber_rxnpt_book.py (about 10 minutes);
python rl_11_4_haber_rxnpt_book.py plot.
"""
import csv
import time
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S
import haber_rxnpt as H

TEMPS = (673.0, 773.0)
PRESS = (100, 200, 300, 500, 700, 1000)


def main():
    t0 = time.time()
    rows = []
    print("(a) Ideal gas: x_NH3 from Rx-NPT, exact finite-system value, macroscopic mass action")
    for T in TEMPS:
        for k, P in enumerate(PRESS):
            m, e, rho, acc = H.run(T, P, False, 300, 3000, seed=int(T) + k)
            _, _, xe = H.ideal_exact(T, P)
            xm = H.ideal_mass_action(T, P)
            print(f"    T = {T:.0f} K, P = {P:5d} bar: {m:.4f} +/- {e:.4f} | exact {xe:.4f} | mass action {xm:.4f} "
                  f"| reaction acceptance {acc['react']:.3f}", flush=True)
            rows.append(("ideal", T, P, m, e, xe, xm, rho))
    print("(b) Single-site Lennard-Jones: x_NH3, number density, acceptances")
    for T in TEMPS:
        for k, P in enumerate(PRESS):
            m, e, rho, acc = H.run(T, P, True, 600, 3000, seed=10 * int(T) + k)
            xe = [r for r in rows if r[0] == "ideal" and r[1] == T and r[2] == P][0][5]
            print(f"    T = {T:.0f} K, P = {P:5d} bar: {m:.4f} +/- {e:.4f} (ideal {xe:.4f}, ratio {m / xe:.3f}) | "
                  f"density {rho:.5f} A^-3 (ideal gas {H.beta_p(P, T):.5f}) | acceptance displacement "
                  f"{acc['disp']:.2f}, reaction {acc['react']:.3f}, volume {acc['vol']:.2f}", flush=True)
            rows.append(("lj", T, P, m, e, xe, H.ideal_mass_action(T, P), rho))
    with open("rl_11_4_haber.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "T", "P", "x_NH3", "err", "x_ideal_exact", "x_mass_action", "density"])
        w.writerows(rows)
    plot()
    print(f"Total running time: {time.time() - t0:.0f} s")


def plot():
    rows = list(csv.reader(open("rl_11_4_haber.csv")))[1:]
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    cols = {673.0: S.BLUE, 773.0: S.VERMILION}
    pp = np.linspace(80, 1050, 80)
    for T in TEMPS:
        c = cols[T]
        a.plot(pp, [H.ideal_mass_action(T, p) for p in pp], "-", color=c, lw=1.6, label=f"mass action, {T:.0f} K")
        d = np.array([[float(r[2]), float(r[3]), float(r[4]), float(r[5])] for r in rows if r[0] == "ideal" and float(r[1]) == T])
        a.errorbar(d[:, 0], d[:, 1], yerr=d[:, 2], fmt="o", color=c, mec="black", mew=0.5, ms=7, capsize=0,
                   label=f"Rx-NPT, ideal, {T:.0f} K")
        a.plot(d[:, 0], d[:, 3], "x", color=S.BLACK, ms=7, mew=1.4)
        l = np.array([[float(r[2]), float(r[3]), float(r[4])] for r in rows if r[0] == "lj" and float(r[1]) == T])
        b.plot(pp, [H.ideal_mass_action(T, p) for p in pp], "--", color=c, lw=1.4, label=f"ideal gas, {T:.0f} K")
        b.errorbar(l[:, 0], l[:, 1], yerr=l[:, 2], fmt="s", color=c, mec="black", mew=0.5, ms=7, capsize=0,
                   label=f"Lennard-Jones, {T:.0f} K")
    a.plot([], [], "x", color=S.BLACK, ms=7, mew=1.4, label="exact, same finite system")
    for ax, ttl in ((a, "(a) ideal gas: validation"), (b, "(b) interacting molecules")):
        ax.set_xlabel("pressure $P$ (bar)")
        ax.set_ylabel(r"$x_{\mathrm{NH_3}}$")
        ax.set_title(ttl)
        ax.set_ylim(0, 1.02)
        ax.legend(loc="upper left", fontsize=8.5)
    fig.tight_layout()
    S.save(fig, "rl_11_4_haber_rxnpt")


if __name__ == "__main__":
    import sys
    plot() if sys.argv[1:] == ["plot"] else main()

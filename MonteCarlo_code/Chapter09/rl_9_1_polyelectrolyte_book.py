"""
Reference Laboratory of Section 9.3.3 (book run): constant-pH Monte Carlo of a weak linear polyacid
with screened (Debye-Hueckel) electrostatics. Uses the functions of the author's script
s3_polielectrolito_cphmc.py without modifying them (same chain, parameters, sweeps, and
seeds); this driver writes the data to rl_9_1_titration.csv and draws figures/rl_9_1_polyelectrolyte.png/.svg.
"""
import csv
import numpy as np
from scipy.optimize import curve_fit
import mcbook_style as S
import matplotlib.pyplot as plt
import s3_polielectrolito_cphmc as m


def main():
    pKa_ref = 4.5
    pH_grid = np.arange(2.0, 9.01, 0.5)
    bare = m.LinearPolyacid(N=20, lambda_B=0.0)
    a_bare = np.array([m.cphmc_chain(bare, pH, pKa_ref, seed=1) for pH in pH_grid])
    chain = m.LinearPolyacid(N=20, spacing=0.25, lambda_B=0.7, kappa=1.0)
    a_pe = np.array([m.cphmc_chain(chain, pH, pKa_ref, seed=2) for pH in pH_grid])
    (pKa_app, n_hill), _ = curve_fit(m.hill, pH_grid, a_pe, p0=[pKa_ref, 1.0])
    rmsd = np.sqrt(np.mean((a_bare - m.hh(pH_grid, pKa_ref))**2))
    with open("rl_9_1_titration.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["pH", "alpha_no_electrostatics", "alpha_polyelectrolyte", "alpha_HH"])
        w.writerows(zip(pH_grid, a_bare, a_pe, m.hh(pH_grid, pKa_ref)))
    print(f"no electrostatics: RMSD vs HH = {rmsd:.3f}; polyelectrolyte: pKa_app = {pKa_app:.2f}, Hill n = {n_hill:.2f}")
    S.apply()
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    pf = np.linspace(2, 9, 300)
    ax.plot(pf, m.hh(pf, pKa_ref), "-", color=S.BLUE, label="Henderson–Hasselbalch")
    ax.plot(pH_grid, a_bare, "o", mfc="white", mec=S.BLUE, mew=1.6, ms=7, label=r"CpHMC, $\lambda_B = 0$")
    ax.plot(pH_grid, a_pe, "s-", color=S.VERMILION, mec="black", mew=0.6, ms=7, lw=1.4,
            label="CpHMC, screened electrostatics")
    ax.axvline(pKa_ref, color=S.GREY, ls=":", lw=1.2)
    ax.set_xlabel("pH"); ax.set_ylabel(r"$\langle\alpha\rangle$")
    ax.legend(loc="lower right")
    fig.tight_layout()
    S.save(fig, "rl_9_1_polyelectrolyte")

if __name__ == "__main__":
    main()

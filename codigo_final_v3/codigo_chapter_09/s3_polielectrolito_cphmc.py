#!/usr/bin/env python3
"""
Chapter 9 — Section 3.1: IMPLICIT-SOLVENT CpHMC for a linear weak
polyelectrolyte.

Constant-pH Monte Carlo of a chain of N titratable monomers at fixed positions
(rigid rod) in an implicit Debye-Hückel solvent. Each MC step tries to
(de)protonate a random monomer and accepts/rejects it with the criterion of
Section 2.2, where dU_elec is now NOT zero: it is the change in screened
electrostatic energy with the other charged monomers.

    u_ij = lambda_B / r_ij * exp(-kappa r_ij)        (Debye-Hückel, in kT)

Result: the "polyelectrolyte effect" (a curve shifted and distorted with respect
to Henderson-Hasselbalch; an apparent pKa that rises with ionization). It
reproduces Reed & Reed (1992) and Landsgesell et al. (2017) qualitatively. With
the electrostatics switched off (lambda_B = 0) the sampling recovers
Henderson-Hasselbalch.

Requirements: numpy, matplotlib, scipy
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

LN10 = np.log(10.0)


class LinearPolyacid:
    """Rigid chain of N equally spaced acid monomers (implicit DH solvent)."""

    def __init__(self, N=20, spacing=0.25, lambda_B=0.7, kappa=1.0):
        # distances in nm:  lambda_B(water, 298 K) ~ 0.71 nm;  kappa = 1/Debye length
        self.N = N
        z = np.arange(N) * spacing
        dr = np.abs(z[:, None] - z[None, :])
        np.fill_diagonal(dr, np.inf)              # no self-interaction
        self.U = lambda_B * np.exp(-kappa * dr) / dr   # u_ij between charged pairs (kT)

    def delta_U_elec(self, alpha, i):
        """Change in electrostatic energy (kT) when monomer i is flipped.
        alpha_i = 1 (deprotonated, charge -1) ; 0 (protonated, neutral)."""
        new_ai = 1 - alpha[i]
        return (new_ai - alpha[i]) * np.dot(self.U[i], alpha)


def cphmc_chain(chain, pH, pKa_ref, n_sweeps=4000, equil=1000, seed=0):
    """CpHMC titration of the chain at a given pH. Returns the mean <alpha>."""
    rng = np.random.default_rng(seed)
    N = chain.N
    alpha = np.zeros(N, dtype=int)               # start fully protonated (neutral)
    samples = []
    for sweep in range(n_sweeps):
        for _ in range(N):                       # one "sweep" = N attempts
            i = rng.integers(N)
            # delta_U_elec already returns the SIGNED energy change of the flip,
            # so both branches use +dU; only the sign of the chemical term changes.
            dU = chain.delta_U_elec(alpha, i)
            if alpha[i] == 1:                    # A- -> HA (protonate site i)
                dG = dU + LN10 * (pH - pKa_ref)
            else:                                # HA -> A- (deprotonate)
                dG = dU - LN10 * (pH - pKa_ref)
            if rng.random() < np.exp(-dG):
                alpha[i] = 1 - alpha[i]
        if sweep >= equil:
            samples.append(alpha.mean())
    return np.mean(samples)


def hh(pH, pKa):
    return 1.0 / (1.0 + 10.0 ** (pKa - pH))


def hill(pH, pKa_app, n):
    return 1.0 / (1.0 + 10.0 ** (n * (pKa_app - pH)))


if __name__ == "__main__":
    pKa_ref = 4.5
    pH_grid = np.arange(2.0, 9.01, 0.5)

    # (a) sanity check: no electrostatics -> Henderson-Hasselbalch
    bare = LinearPolyacid(N=20, lambda_B=0.0)
    a_bare = np.array([cphmc_chain(bare, pH, pKa_ref, seed=1) for pH in pH_grid])

    # (b) polyelectrolyte with screened electrostatics (polyelectrolyte effect)
    chain = LinearPolyacid(N=20, spacing=0.25, lambda_B=0.7, kappa=1.0)
    a_pe = np.array([cphmc_chain(chain, pH, pKa_ref, seed=2) for pH in pH_grid])

    (pKa_app, n_hill), _ = curve_fit(hill, pH_grid, a_pe, p0=[pKa_ref, 1.0])

    pH_fine = np.linspace(2, 9, 300)
    plt.figure(figsize=(6.4, 4.6))
    plt.plot(pH_fine, hh(pH_fine, pKa_ref), "k-", lw=2, label="Henderson-Hasselbalch")
    plt.plot(pH_grid, a_bare, "o", ms=5, mfc="none", label="CpHMC without electrostatics")
    plt.plot(pH_grid, a_pe, "s-", ms=5, c="crimson",
             label=f"CpHMC polyelectrolyte (pKa_app={pKa_app:.2f}, n={n_hill:.2f})")
    plt.axvline(pKa_ref, ls=":", c="gray")
    plt.xlabel("pH"); plt.ylabel(r"$\langle\alpha\rangle$")
    plt.title("Implicit-solvent CpHMC: the polyelectrolyte effect")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig("fig_s3_polielectrolito_cphmc.png", dpi=150)

    print(f"No electrostatics: RMSD vs HH = "
          f"{np.sqrt(np.mean((a_bare-hh(pH_grid,pKa_ref))**2)):.3f}")
    print(f"Polyelectrolyte:   apparent pKa = {pKa_app:.2f} (> pKa_ref={pKa_ref}), "
          f"Hill n = {n_hill:.2f} (< 1)")
    print("Figure saved: fig_s3_polielectrolito_cphmc.png")

#!/usr/bin/env python3
"""
Toolbox (Section 4.2.8): Combining rules for heteronuclear Lennard-Jones parameters.
Contrasts the classical Lorentz-Berthelot rules with the Waldman-Hagler rules:
1. Lorentz-Berthelot (arithmetic/geometric):
   sigma_ij = (sigma_i + sigma_j) / 2,  epsilon_ij = sqrt(epsilon_i epsilon_j)
2. Waldman-Hagler (sixth-power mean):
   sigma_ij = [(sigma_i^6 + sigma_j^6) / 2]^(1/6)
   epsilon_ij = 2 sqrt(epsilon_i epsilon_j) sigma_i^3 sigma_j^3 / (sigma_i^6 + sigma_j^6)
"""

import math


def lorentz_berthelot(eps_i, sig_i, eps_j, sig_j):
    sig_ij = 0.5 * (sig_i + sig_j)
    eps_ij = math.sqrt(eps_i * eps_j)
    return {"sigma_ij": sig_ij, "epsilon_ij": eps_ij}


def waldman_hagler(eps_i, sig_i, eps_j, sig_j):
    sig_ij = ((sig_i**6 + sig_j**6) / 2.0)**(1.0 / 6.0)
    eps_ij = 2.0 * math.sqrt(eps_i * eps_j) * (sig_i**3 * sig_j**3) / (sig_i**6 + sig_j**6)
    return {"sigma_ij": sig_ij, "epsilon_ij": eps_ij}


def main():
    # Two atoms of very different size (helium and xenon)
    # He: sigma = 2.56 A, epsilon/k_B = 10.2 K
    # Xe: sigma = 4.10 A, epsilon/k_B = 221.0 K
    eps_He, sig_He = 10.2, 2.56
    eps_Xe, sig_Xe = 221.0, 4.10

    lb = lorentz_berthelot(eps_He, sig_He, eps_Xe, sig_Xe)
    wh = waldman_hagler(eps_He, sig_He, eps_Xe, sig_Xe)

    print("Combining rules (He-Xe pair):")
    print(f"  Lorentz-Berthelot : sigma_ij = {lb['sigma_ij']:.4f} A | epsilon_ij/k_B = {lb['epsilon_ij']:.2f} K")
    print(f"  Waldman-Hagler    : sigma_ij = {wh['sigma_ij']:.4f} A | epsilon_ij/k_B = {wh['epsilon_ij']:.2f} K")

    # For very different sizes, Waldman-Hagler gives a larger diameter and a shallower well
    assert wh["sigma_ij"] > lb["sigma_ij"], "Waldman-Hagler must give a larger diameter for dissimilar atoms"
    assert wh["epsilon_ij"] < lb["epsilon_ij"], "Waldman-Hagler attenuates the well"
    print("Combining rules checked.")


if __name__ == "__main__":
    main()

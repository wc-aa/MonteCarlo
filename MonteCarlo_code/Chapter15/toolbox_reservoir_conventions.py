"""
Toolbox of Section 15.1.6: a thermodynamic converter and convention auditor.

Solves the Peng-Robinson equation of state for methane at 300 K between 0.1 and 200 bar, computes the
compressibility factor Z and the fugacity coefficient phi, Equation (15.5), and translates the reservoir
state into the inputs of RASPA (P and f), GOMC (mu_GOMC = T ln(z * 1 A^3), in K), Cassandra (mu' in kJ/mol),
and LAMMPS (mu with an explicit thermal wavelength). Checks: the virial limit of ln phi at low pressure, and
the identity of the unclipped insertion ratio across the four conventions for a favorable and an
unfavorable insertion. Draws Figure 15.2 (figures/fig_15_reservoir_conventions).
Usage: python toolbox_reservoir_conventions.py
"""

from __future__ import annotations

import math
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


KB_SI = 1.380649e-23          # J / K
NA_SI = 6.02214076e23         # 1 / mol
H_SI = 6.62607015e-34         # J * s
R_SI = KB_SI * NA_SI          # J / (mol * K)
R_KJ = R_SI * 1.0e-3          # kJ / (mol * K)
R_KCAL = R_SI / 4184.0        # kcal / (mol * K)


def pr_parameters(T: float, Tc: float = 190.564, Pc_pa: float = 4.5992e6, omega: float = 0.01142) -> tuple[float, float]:
    """Peng-Robinson a(T) (J m^3 / mol^2) and b (m^3 / mol); default critical constants of methane."""
    kappa = 0.37464 + 1.54226 * omega - 0.26992 * omega * omega
    alpha = (1.0 + kappa * (1.0 - math.sqrt(T / Tc))) ** 2
    return 0.45724 * (R_SI * Tc) ** 2 / Pc_pa * alpha, 0.07780 * (R_SI * Tc) / Pc_pa


def peng_robinson_fugacity(
    T: float,
    P_pa: float,
    Tc: float = 190.564,
    Pc_pa: float = 4.5992e6,
    omega: float = 0.01142,
) -> dict[str, float]:
    """Compressibility factor Z and fugacity coefficient phi(T, P) of a pure gas from the
    Peng-Robinson cubic equation of state (1976); default parameters of methane (CH4)."""
    a_T, b = pr_parameters(T, Tc, Pc_pa, omega)
    A = a_T * P_pa / (R_SI * T) ** 2
    B = b * P_pa / (R_SI * T)

    c2 = -(1.0 - B)
    c1 = A - 3.0 * B * B - 2.0 * B
    c0 = -(A * B - B * B - B ** 3)

    roots = np.roots([1.0, c2, c1, c0])
    real_roots = [float(r.real) for r in roots if abs(r.imag) < 1e-9 and r.real > B]
    Z = max(real_roots)               # vapor-like root (supercritical methane at 300 K)

    sqrt2 = math.sqrt(2.0)
    term1 = Z - 1.0 - math.log(Z - B)
    term2 = (A / (2.0 * sqrt2 * B)) * math.log((Z + (1.0 + sqrt2) * B) / (Z + (1.0 - sqrt2) * B))
    ln_phi = term1 - term2
    phi = math.exp(ln_phi)
    rho_mol_m3 = P_pa / (Z * R_SI * T)
    return {
        "T": T,
        "P_pa": P_pa,
        "Z": Z,
        "phi": phi,
        "f_pa": phi * P_pa,
        "rho_mol_m3": rho_mol_m3,
        "rho_num_ang3": rho_mol_m3 * NA_SI * 1.0e-30,
    }


def de_broglie_wavelength_angstrom(T: float, mass_amu: float) -> float:
    """Thermal de Broglie wavelength Lambda in angstrom."""
    mass_kg = (mass_amu * 1.0e-3) / NA_SI
    return H_SI / math.sqrt(2.0 * math.pi * mass_kg * KB_SI * T) * 1.0e10


def convert_reservoir_conventions(
    T: float,
    P_pa: float,
    mass_amu: float = 16.0425,
    phi: float | None = None,
    V_ang3: float = 10000.0,
    N_current: int = 25,
    delta_U_K: float = -450.0,
) -> dict[str, float]:
    """Translates the reservoir state (T, P) into the conventions described in Section 15.1.2 for
    RASPA, GOMC, Cassandra, and LAMMPS, and evaluates in each convention the logarithm of the
    unclipped GCMC insertion ratio (Equations 15.4-15.6) and the acceptance min(1, ratio)."""
    if phi is None:
        phi = peng_robinson_fugacity(T=T, P_pa=P_pa)["phi"]

    f_pa = phi * P_pa
    z_ang3 = (f_pa / (KB_SI * T)) * 1.0e-30          # configurational activity z = beta f, 1/A^3
    lambda_ang = de_broglie_wavelength_angstrom(T, mass_amu)

    mu_gomc_K = T * math.log(z_ang3)                  # GOMC as described in the text: Lambda_ref = 1 A
    beta_mu_abs = math.log(z_ang3 * lambda_ang ** 3)  # absolute beta*mu, with Lambda
    mu_lammps_kcal = R_KCAL * T * beta_mu_abs         # LAMMPS units real
    mu_cassandra_kJ = R_KJ * T * beta_mu_abs          # Cassandra, one-site species (Z_frag = 1)

    ln_boltz = -delta_U_K / T
    ln_ratio = {
        "RASPA": math.log(z_ang3 * V_ang3 / (N_current + 1)) + ln_boltz,
        "GOMC": math.log(V_ang3 / (N_current + 1)) + mu_gomc_K / T + ln_boltz,
        "LAMMPS": math.log(V_ang3 / (lambda_ang ** 3 * (N_current + 1))) + mu_lammps_kcal / (R_KCAL * T) + ln_boltz,
        "Cassandra": math.log(V_ang3 / (lambda_ang ** 3 * (N_current + 1))) + mu_cassandra_kJ / (R_KJ * T) + ln_boltz,
    }
    return {
        "T": T, "P_pa": P_pa, "phi": phi, "f_pa": f_pa, "z_ang3": z_ang3, "lambda_ang": lambda_ang,
        "mu_gomc_K": mu_gomc_K, "mu_lammps_kcal": mu_lammps_kcal, "mu_cassandra_kJ": mu_cassandra_kJ,
        "ln_ratio": ln_ratio,
        "alpha_ins": {k: min(1.0, math.exp(v)) for k, v in ln_ratio.items()},
    }


def main() -> None:
    T = 300.0
    print("Peng-Robinson methane at 300 K:")
    print("   P (bar)      Z        phi")
    for P_bar in (0.1, 1.0, 10.0, 50.0, 100.0, 200.0):
        e = peng_robinson_fugacity(T=T, P_pa=P_bar * 1.0e5)
        print(f"  {P_bar:7.1f}  {e['Z']:.5f}  {e['phi']:.5f}")
    low = peng_robinson_fugacity(T=T, P_pa=1.0e4)
    a_T, b = pr_parameters(T)
    B2 = b - a_T / (R_SI * T)
    ln_phi_virial = B2 * 1.0e4 / (R_SI * T)
    print(f"0.1 bar: ln phi = {math.log(low['phi']):.4e}; virial limit B P/(RT) = {ln_phi_virial:.4e}")
    high = peng_robinson_fugacity(T=T, P_pa=1.0e7)
    acc = {}
    for dU in (-450.0, +900.0):
        conv = convert_reservoir_conventions(T=T, P_pa=1.0e7, phi=high["phi"], delta_U_K=dU)
        lr = conv["ln_ratio"]
        acc[dU] = conv["alpha_ins"]
        print(f"100 bar, Delta U = {dU:+.0f} K: ln(ratio) = {lr['RASPA']:.6f}, "
              f"acceptance = {conv['alpha_ins']['RASPA']:.6f}")
        print(f"  spread of ln(ratio) over the four conventions: {max(lr.values()) - min(lr.values()):.1e}")
    print(f"Inputs at 100 bar: phi = {high['phi']:.4f}; Lambda = {conv['lambda_ang']:.4f} A")
    print(f"  mu_GOMC = {conv['mu_gomc_K']:.2f} K; mu_LAMMPS = {conv['mu_lammps_kcal']:.4f} kcal/mol;")
    print(f"  mu_Cassandra = {conv['mu_cassandra_kJ']:.4f} kJ/mol")
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    P = np.linspace(0.1, 200.0, 200)
    ee = [peng_robinson_fugacity(T=T, P_pa=p * 1e5) for p in P]
    a.plot(P, [e["Z"] for e in ee], color=S.BLUE, lw=1.8, label="compressibility $Z$")
    a.plot(P, [e["phi"] for e in ee], color=S.VERMILION, lw=1.8, label=r"fugacity coefficient $\phi$")
    a.axhline(1.0, color=S.GREY, ls=":", lw=1.2)
    a.set_xlabel("pressure (bar)"); a.set_ylabel(r"$Z$, $\phi$"); a.set_title("(a) methane at 300 K, Peng-Robinson")
    a.legend(loc="lower left", fontsize=10)
    names = list(acc[-450.0].keys()); x = np.arange(len(names))
    b.bar(x - 0.18, [acc[-450.0][n] for n in names], 0.36, color=S.BLUE, label=r"$\Delta U = -450$ K")
    b.bar(x + 0.18, [acc[900.0][n] for n in names], 0.36, color=S.VERMILION, label=r"$\Delta U = +900$ K")
    b.set_xticks(x, names); b.set_ylabel("insertion acceptance"); b.set_ylim(0, 1.15)
    b.set_title("(b) same acceptance in every convention"); b.legend(loc="upper right", fontsize=10)
    b.grid(axis="x", visible=False)
    fig.tight_layout()
    S.save(fig, "fig_15_reservoir_conventions")


if __name__ == "__main__":
    main()

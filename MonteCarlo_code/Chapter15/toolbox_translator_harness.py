"""
Toolbox of Section 15.8.4: a multi-engine translator and a cross-cutting validation harness.

A single molecular specification (Lennard-Jones parameters, charges, a bond, a torsional series, and the
reservoir state) is exported to the native units of RASPA (K, A, Pa), Cassandra (K for epsilon, kJ/mol for
dihedrals, A, fixed bond), Towhee (K, A), GOMC (K, kcal/mol, A), LAMMPS real (kcal/mol, A), and GROMACS
(kJ/mol, nm); the script checks that the reduced energy beta U is the same in all of them, Equation (15.41),
to 1e-11, and that three typical translation errors are detected. It then runs reduced versions of the
other seven Toolboxes against their references. No figure. Usage: python toolbox_translator_harness.py
"""

from __future__ import annotations

import copy
import math
import numpy as np

from toolbox_reservoir_conventions import R_KJ, R_KCAL, convert_reservoir_conventions

FE_KELVIN_ANG = 167100.95  # K A / e^2


def build_canonical_molecule_spec() -> dict[str, float]:
    """Engine-independent specification in fundamental units (K, A, e)."""
    return {"eps_K": 118.0, "sigma_ang": 3.85, "q1_e": 0.42, "q2_e": -0.42,
            "k_bond_K_ang2": 32000.0,      # U_bond = (1/2) k_bond (r - r0)^2
            "r0_ang": 1.52, "c1_tors_K": 355.0}   # U_tors = c1 (1 + cos phi)


def export_to_all_six_engines(spec: dict[str, float], T: float = 300.0, P_bar: float = 5.0) -> dict[str, dict]:
    """Parameter dictionaries in the native units and conventions of each package (Appendix 15.A)."""
    conv = convert_reservoir_conventions(T=T, P_pa=P_bar * 1.0e5)
    e, s, k, r0, c1 = spec["eps_K"], spec["sigma_ang"], spec["k_bond_K_ang2"], spec["r0_ang"], spec["c1_tors_K"]
    q = (spec["q1_e"], spec["q2_e"])
    return {
        "RASPA": {"T_K": T, "eps_K": e, "sigma_ang": s, "q": q, "k_bond_K_half": 0.5 * k, "r0_ang": r0, "c1_K": c1, "f_pa": conv["f_pa"]},
        "Cassandra": {"T_K": T, "eps_K": e, "sigma_ang": s, "q": q, "bond": "fixed", "r0_ang": r0, "c1_kJ": c1 * R_KJ,
                      "mu_kJ": conv["mu_cassandra_kJ"]},
        "Towhee": {"T_K": T, "eps_K": e, "sigma_ang": s, "q": q, "k_bond_K_half": 0.5 * k, "r0_ang": r0, "c1_K": c1},
        "GOMC": {"T_K": T, "eps_K": e, "sigma_ang": s, "q": q, "k_bond_kcal_charmm": 0.5 * k * R_KCAL, "r0_ang": r0,
                 "c1_kcal": c1 * R_KCAL, "mu_gomc_K": conv["mu_gomc_K"]},
        "LAMMPS_real": {"T_K": T, "eps_kcal": e * R_KCAL, "sigma_ang": s, "q": q, "k_bond_kcal_half": 0.5 * k * R_KCAL,
                        "r0_ang": r0, "c1_kcal": c1 * R_KCAL, "mu_kcal": conv["mu_lammps_kcal"]},
        "GROMACS": {"T_K": T, "eps_kJ": e * R_KJ, "sigma_nm": 0.1 * s, "q": q, "k_bond_kJ_nm2": k * R_KJ * 100.0,
                    "r0_nm": 0.1 * r0, "c1_kJ": c1 * R_KJ},
    }


def reduced_energy(engine: str, p: dict, r_inter: float, r_bond: float, phi: float) -> tuple[float, float]:
    """beta*U computed from the native parameters of one engine; returns (full, nonbonded + torsion).
    For Cassandra the bond is fixed: the full energy exists only at r_bond = r0 (returned as nan otherwise)."""
    q1, q2 = p["q"]
    if engine == "GROMACS":
        rn, bn = 0.1 * r_inter, 0.1 * r_bond
        sr6 = (p["sigma_nm"] / rn) ** 6
        nb = 4 * p["eps_kJ"] * (sr6 * sr6 - sr6) + 0.1 * FE_KELVIN_ANG * R_KJ * q1 * q2 / rn + p["c1_kJ"] * (1 + math.cos(phi))
        bond = 0.5 * p["k_bond_kJ_nm2"] * (bn - p["r0_nm"]) ** 2
        unit = R_KJ * p["T_K"]
    elif engine == "LAMMPS_real":
        sr6 = (p["sigma_ang"] / r_inter) ** 6
        nb = 4 * p["eps_kcal"] * (sr6 * sr6 - sr6) + FE_KELVIN_ANG * R_KCAL * q1 * q2 / r_inter + p["c1_kcal"] * (1 + math.cos(phi))
        bond = p["k_bond_kcal_half"] * (r_bond - p["r0_ang"]) ** 2
        unit = R_KCAL * p["T_K"]
    elif engine == "GOMC":        # CHARMM-style bonded terms in kcal/mol, epsilon in K
        sr6 = (p["sigma_ang"] / r_inter) ** 6
        nb = (4 * p["eps_K"] * (sr6 * sr6 - sr6) + FE_KELVIN_ANG * q1 * q2 / r_inter) * R_KCAL + p["c1_kcal"] * (1 + math.cos(phi))
        bond = p["k_bond_kcal_charmm"] * (r_bond - p["r0_ang"]) ** 2
        unit = R_KCAL * p["T_K"]
    elif engine == "Cassandra":   # epsilon in K, energies reported in kJ/mol, dihedrals in kJ/mol
        sr6 = (p["sigma_ang"] / r_inter) ** 6
        nb = (4 * p["eps_K"] * (sr6 * sr6 - sr6) + FE_KELVIN_ANG * q1 * q2 / r_inter) * R_KJ + p["c1_kJ"] * (1 + math.cos(phi))
        bond = 0.0 if abs(r_bond - p["r0_ang"]) < 1e-12 else math.nan
        unit = R_KJ * p["T_K"]
    else:                          # RASPA, Towhee: energies in K
        sr6 = (p["sigma_ang"] / r_inter) ** 6
        nb = 4 * p["eps_K"] * (sr6 * sr6 - sr6) + FE_KELVIN_ANG * q1 * q2 / r_inter + p["c1_K"] * (1 + math.cos(phi))
        bond = p["k_bond_K_half"] * (r_bond - p["r0_ang"]) ** 2
        unit = p["T_K"]
    return (nb + bond) / unit, nb / unit


def verify_hamiltonian_invariance(exports: dict, test_configs) -> dict[str, float]:
    """Equation (15.41): maximum discrepancy of beta*U between engines over the test configurations."""
    d_full = d_nb = 0.0
    for r_int, r_bnd, phi in test_configs:
        vals = {k: reduced_energy(k, p, r_int, r_bnd, phi) for k, p in exports.items()}
        full = [v[0] for k, v in vals.items() if k != "Cassandra"]
        nbt = [v[1] for v in vals.values()]
        d_full = max(d_full, max(full) - min(full)); d_nb = max(d_nb, max(nbt) - min(nbt))
    return {"full_5_engines": d_full, "nonbonded_torsion_6_engines": d_nb}


def run_chapter15_validation_harness() -> list[dict[str, object]]:
    """Runs reduced checks of the Toolboxes of the chapter with error-based criteria."""
    import toolbox_raspa_porous_gcmc as t2
    import toolbox_fragment_cbmc as t3
    import toolbox_gibbs_ensemble as t4
    import toolbox_coupled_decoupled_cbmc as t5
    import toolbox_md_mc_boundary as t6
    import toolbox_frozen_energy_audit as t7
    rec = []

    c1 = convert_reservoir_conventions(T=300.0, P_pa=1.0e7, delta_U_K=900.0)
    spread = max(c1["ln_ratio"].values()) - min(c1["ln_ratio"].values())
    rec.append({"toolbox": "15.1.6", "check": "same unclipped insertion ratio in 4 conventions", "value": f"{spread:.1e}", "passed": spread < 1e-12})

    sim = t2.run_porous_gcmc(25.0, block_pockets=True, n_steps=100000, burn_in=10000, seed=31)
    ex = t2.exact_reference(25.0, 300.0, True)
    rec.append({"toolbox": "15.2.7", "check": "<N_abs> at 25 bar vs exact", "value": f"{sim['N_abs']:.3f} +/- {sim['N_abs_err']:.3f} ({ex['N_abs']:.3f})",
                "passed": abs(sim["N_abs"] - ex["N_abs"]) < 3 * sim["N_abs_err"]})

    r3 = t3.exact_boltzmann_observables(80.0)
    c3 = t3.run_fragment_cbmc_chain(n_steps=20000, k_intra=80.0, seed=32)
    rec.append({"toolbox": "15.3.5", "check": "fragment-CBMC mu_ex vs quadrature", "value": f"{c3['mu_ex_widom']:.4f} +/- {c3['mu_err']:.4f} ({r3['mu_ex_exact']:.4f})",
                "passed": abs(c3["mu_ex_widom"] - r3["mu_ex_exact"]) < 3 * c3["mu_err"]})

    g = t4.run_gibbs_ensemble_coexistence(n_cycles=10000, n_equil=2000, seed=33)
    rec.append({"toolbox": "15.4.5", "check": "GEMC mu_liquid = mu_vapor", "value": f"{g['mu_l']:.4f} / {g['mu_v']:.4f}",
                "passed": abs(g["mu_l"] - g["mu_v"]) < 3 * math.hypot(g["mu_l_err"], g["mu_v_err"])})

    c5 = t5.run_coupled_decoupled_cbmc(n_steps=20000, seed=34)
    rec.append({"toolbox": "15.5.5", "check": "coupled-decoupled CBMC <u_ext> vs quadrature", "value": f"{c5['mean_u_ext']:.4f} +/- {c5['u_ext_err']:.4f} ({c5['ref_u_ext']:.4f})",
                "passed": abs(c5["mean_u_ext"] - c5["ref_u_ext"]) < 3 * c5["u_ext_err"]})

    a = t6.run_hybrid_md_gcmc(full_energy=True, n_cycles=20000, seed=35)
    e6 = t6.run_expanded_ensemble_wl_mbar(n_prod=300000, seed=36)
    rec.append({"toolbox": "15.6.3", "check": "<N> with full_energy; Delta F with frozen weights",
                "value": f"{a['mean_N']:.3f} +/- {a['N_err']:.3f} ({a['exact_N_full']:.3f}); {e6['delta_F_mbar']:.4f} +/- {e6['delta_F_err']:.4f} ({e6['delta_F_exact']:.4f})",
                "passed": abs(a["mean_N"] - a["exact_N_full"]) < 3 * a["N_err"] and abs(e6["delta_F_mbar"] - e6["delta_F_exact"]) < 3 * e6["delta_F_err"]})

    mols = [np.array([[2.0, 2.0, 2.0], [3.46, 2.0, 2.0]]), np.array([[6.2, 2.5, 2.1], [7.65, 2.5, 2.1]])]
    qs = [np.array([0.35, -0.35])] * 2
    u_a = t7.frozen_config_energy_audit(mols, qs)["U_Coul"]
    u_b = t7.frozen_config_energy_audit(mols, qs, alpha_ew=0.34, k_max=12)["U_Coul"]
    rec.append({"toolbox": "15.7.5", "check": "Ewald energy independent of alpha", "value": f"{abs(u_a - u_b):.1e} K", "passed": abs(u_a - u_b) < 1e-3})

    exports = export_to_all_six_engines(build_canonical_molecule_spec())
    inv = verify_hamiltonian_invariance(exports, [(4.1, 1.54, 0.7), (3.6, 1.49, -1.2), (6.8, 1.52, 2.1)])
    rec.append({"toolbox": "15.8.4", "check": "beta*U invariance (Equation 15.41)", "value": f"{max(inv.values()):.1e}",
                "passed": max(inv.values()) < 1e-11})
    return rec


def main() -> None:
    spec = build_canonical_molecule_spec()
    exports = export_to_all_six_engines(spec, T=300.0, P_bar=5.0)
    configs = [(4.1, 1.54, 0.7), (3.6, 1.49, -1.2), (6.8, 1.52, 2.1), (9.9, 1.52, math.pi / 3)]
    inv = verify_hamiltonian_invariance(exports, configs)
    print("Translator: max |Delta(beta U)| over four configurations")
    print(f"  full energy, five engines with flexible bonds: {inv['full_5_engines']:.1e}")
    print(f"  nonbonded + torsion, six engines: {inv['nonbonded_torsion_6_engines']:.1e}")
    print("  (Cassandra exports a fixed bond, r0 = 1.52 A)")
    errors = {
        "LAMMPS bond constant without the 1/2": ("LAMMPS_real", "k_bond_kcal_half", 2.0),
        "GOMC torsion in kJ/mol, not kcal/mol": ("GOMC", "c1_kcal", 4.184),
        "GROMACS sigma left in angstrom": ("GROMACS", "sigma_nm", 10.0),
    }
    print("Deliberate translation errors:")
    for label, (eng, key, factor) in errors.items():
        bad = copy.deepcopy(exports); bad[eng][key] *= factor
        d = max(verify_hamiltonian_invariance(bad, configs).values())
        print(f"  {label}: {d:.3g} -> {'detected' if d > 1e-3 else 'missed'}")
    print("Cross-cutting harness of Chapter 15:")
    rec = run_chapter15_validation_harness()
    for r in rec:
        print(f"  Section {r['toolbox']}: {r['check']}")
        print(f"      {r['value']} -> {'PASS' if r['passed'] else 'FAIL'}")
    print(f"{sum(r['passed'] for r in rec)} of {len(rec)} checks passed")


if __name__ == "__main__":
    main()

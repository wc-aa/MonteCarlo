#!/usr/bin/env python3
"""
Toolbox (Section 1.1.7): Thermodynamics of a piston and the ideal gas.
Compares reversible and irreversible (single finite stage) isothermal compression,
showing that W_irrev > W_rev and evaluating the dissipated work.
"""

import math


def compute_ideal_gas_compression_work(n_moles, T_kelvin, V_initial_m3, V_final_m3, P_external_pa=None):
    R = 8.314462618  # J / (mol K)

    # 1. Reversible isothermal work: W_rev = -int P dV = -n R T ln(V_f / V_i)
    # IUPAC convention: compression (V_f < V_i) gives W > 0 (energy entering the system)
    W_rev = -n_moles * R * T_kelvin * math.log(V_final_m3 / V_initial_m3)

    # 2. Irreversible work against a constant external pressure: W_irrev = -P_ext (V_f - V_i)
    if P_external_pa is None:
        # If not given, the final equilibrium pressure is used
        P_external_pa = (n_moles * R * T_kelvin) / V_final_m3

    W_irrev = -P_external_pa * (V_final_m3 - V_initial_m3)

    # Dissipated work (loss of useful work)
    W_dissipated = W_irrev - W_rev

    return {
        "W_reversible_J": W_rev,
        "W_irreversible_J": W_irrev,
        "W_dissipated_J": W_dissipated,
        "P_ext_Pa": P_external_pa,
    }


def main():
    n = 1.0          # 1 mol
    T = 298.15       # 25 C
    V_i = 0.024465   # ~24.46 L at 1 bar
    V_f = V_i / 2.0  # compression to half the volume

    res = compute_ideal_gas_compression_work(n, T, V_i, V_f)
    print(f"Isothermal compression of 1 mol at T = {T} K:")
    print(f"  Reversible work:   {res['W_reversible_J']:.2f} J")
    print(f"  Irreversible work: {res['W_irreversible_J']:.2f} J")
    print(f"  Dissipated work:   {res['W_dissipated_J']:.2f} J")
    assert res["W_irreversible_J"] >= res["W_reversible_J"], "Violation of the second law"
    print("Physical check completed: W_irrev >= W_rev.")


if __name__ == "__main__":
    main()

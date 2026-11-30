#!/usr/bin/env python3
"""
Toolbox (Section 1.3.6): Thermodynamic potentials, Legendre transforms, and Maxwell relations.
Numerically verifies the Maxwell relation that follows from the Helmholtz free energy,
(dS/dV)_T = (dP/dT)_V, for a van der Waals gas. The two sides are computed independently:
the left side from S = -(dA/dT)_V of the van der Waals Helmholtz free energy, the right
side from the equation of state. (The original version computed only the right side and
compared it with its own analytical value, so it did not test the relation itself.)
"""

import math

R = 8.314462618  # J mol^-1 K^-1


def vdw_pressure(T, V, n=1.0, a=0.364, b=4.267e-5):
    # Parameters for CO2: a in Pa m^6 / mol^2, b in m^3 / mol
    return (n * R * T) / (V - n * b) - (a * (n**2)) / (V**2)


def vdw_helmholtz(T, V, n=1.0, a=0.364, b=4.267e-5, cv_over_R=1.5):
    """Helmholtz free energy of the van der Waals gas up to terms linear in T:
    A = -nRT ln(V - nb) - a n^2 / V - n Cv T ln T. Any additional function of T alone
    does not contribute to (dS/dV)_T."""
    return -n * R * T * math.log(V - n * b) - a * n**2 / V - n * cv_over_R * R * T * math.log(T)


def entropy_from_helmholtz(T, V, delta_T=1e-2, **params):
    """S = -(dA/dT)_V by central differences."""
    return -(vdw_helmholtz(T + delta_T, V, **params) - vdw_helmholtz(T - delta_T, V, **params)) / (2.0 * delta_T)


def verify_maxwell_relation(T0=300.0, V0=0.001, delta_T=1e-3, delta_V=1e-6, n=1.0, b=4.267e-5):
    # Left-hand side: (dS/dV)_T from the Helmholtz free energy
    dS_dV_T = (entropy_from_helmholtz(T0, V0 + delta_V) - entropy_from_helmholtz(T0, V0 - delta_V)) / (2.0 * delta_V)
    # Right-hand side: (dP/dT)_V from the equation of state
    dP_dT_V = (vdw_pressure(T0 + delta_T, V0) - vdw_pressure(T0 - delta_T, V0)) / (2.0 * delta_T)
    # Analytical value for van der Waals: n R / (V - n b)
    analytical = n * R / (V0 - n * b)
    return {
        "dS_dV_T": dS_dV_T,
        "dP_dT_V": dP_dT_V,
        "analytical": analytical,
        "relative_difference": abs(dS_dV_T - dP_dT_V) / analytical,
    }


def main():
    res = verify_maxwell_relation()
    print("Check of the Maxwell relation (dS/dV)_T = (dP/dT)_V:")
    print(f"  (dS/dV)_T from A(T,V):  {res['dS_dV_T']:.6f} J K^-1 m^-3")
    print(f"  (dP/dT)_V from P(T,V):  {res['dP_dT_V']:.6f} Pa/K")
    print(f"  Analytical nR/(V - nb): {res['analytical']:.6f}")
    print(f"  Relative difference:    {res['relative_difference']:.2e}")
    assert res["relative_difference"] < 1e-5, "Maxwell relation check failed"
    print("Maxwell relation validated.")


if __name__ == "__main__":
    main()

"""Ideal Donnan equilibrium and charge regulation (Sections 9.4.2-9.4.4): mean-field reference of the
Reference Laboratory of Section 9.4.6 and source of Figure 9.8.

Convention: X > 0 is the magnitude of the fixed negative charge, and
Phi = e (psi_in - psi_res) / (kB T). Hence Phi < 0 in a polyanionic phase.

"""

from __future__ import annotations

import math
import matplotlib.pyplot as plt
import mcbook_style as S


LN10 = math.log(10.0)


def ideal_donnan(fixed_charge: float, salt_reservoir: float) -> tuple[float, float, float]:
    """Returns internal cations, internal anions, and the dimensionless Phi."""
    if fixed_charge < 0.0:
        raise ValueError("fixed_charge is the magnitude X and must be non-negative")
    if salt_reservoir <= 0.0:
        raise ValueError("the 1:1 salt model requires c_s > 0")
    root = math.sqrt(fixed_charge * fixed_charge + 4.0 * salt_reservoir * salt_reservoir)
    c_plus = 0.5 * (fixed_charge + root)
    c_minus = 0.5 * (-fixed_charge + root)
    phi = math.log(c_minus / salt_reservoir)
    return c_plus, c_minus, phi


def hh_fraction(pH: float, pKa: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (pKa - pH))


def regulated_acid(pH_reservoir: float, pKa: float, acid_sites: float,
                   salt_reservoir: float, tolerance: float = 1e-13) -> dict[str, float]:
    """Solves alpha = HH(pH_in), X = C_A alpha by bisection."""
    if acid_sites < 0.0:
        raise ValueError("acid_sites must be non-negative")

    def residual(alpha: float) -> float:
        _, _, phi = ideal_donnan(acid_sites * alpha, salt_reservoir)
        pH_inside = pH_reservoir + phi / LN10
        return alpha - hh_fraction(pH_inside, pKa)

    lower, upper = 0.0, 1.0
    for _ in range(200):
        middle = 0.5 * (lower + upper)
        if residual(middle) > 0.0:
            upper = middle
        else:
            lower = middle
        if upper - lower < tolerance:
            break
    alpha = 0.5 * (lower + upper)
    fixed = acid_sites * alpha
    c_plus, c_minus, phi = ideal_donnan(fixed, salt_reservoir)
    return {
        "alpha": alpha,
        "fixed_charge": fixed,
        "c_plus": c_plus,
        "c_minus": c_minus,
        "phi": phi,
        "pH_inside": pH_reservoir + phi / LN10,
    }


def self_test() -> None:
    for salt in (0.001, 0.01, 0.1, 1.0):
        c_plus, c_minus, phi = ideal_donnan(0.0, salt)
        assert math.isclose(c_plus, salt, rel_tol=1e-13)
        assert math.isclose(c_minus, salt, rel_tol=1e-13)
        assert math.isclose(phi, 0.0, abs_tol=1e-13)

        c_plus, c_minus, phi = ideal_donnan(0.08, salt)
        assert math.isclose(c_plus - c_minus, 0.08, rel_tol=1e-12)
        assert math.isclose(c_plus * c_minus, salt * salt, rel_tol=2e-11)
        assert phi < 0.0

    reference = regulated_acid(5.0, 5.0, 0.0, 0.1)
    assert math.isclose(reference["alpha"], 0.5, rel_tol=1e-11)
    high_salt = regulated_acid(5.0, 5.0, 0.1, 1e6)
    assert math.isclose(high_salt["alpha"], 0.5, rel_tol=1e-7)


def plot() -> None:
    """Figure 9.8: Donnan potential against salt, and regulated ionization against the reservoir pH."""
    S.apply()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    logs = [-4.0 + 0.02 * i for i in range(201)]
    ax1.plot(logs, [ideal_donnan(0.1, 10.0 ** v)[2] for v in logs], "-", color=S.PURPLE)
    ax1.set_xlabel(r"$\log_{10} c_s$")
    ax1.set_ylabel(r"$\Phi = e\psi_D/k_BT$")
    ax1.set_title(r"(a) fixed charge $X = 0.1$")
    pH = [2.0 + 0.02 * i for i in range(351)]
    ax2.plot(pH, [hh_fraction(p, 5.0) for p in pH], "--", color=S.BLACK, lw=1.8, label="no Donnan (Henderson–Hasselbalch)")
    for salt, col in ((0.2, S.BLUE), (0.005, S.VERMILION)):
        ax2.plot(pH, [regulated_acid(p, 5.0, 0.1, salt)["alpha"] for p in pH], "-", color=col,
                 label=fr"regulated, $c_s = {salt:g}$")
    ax2.set_xlabel(r"pH$_{\mathrm{res}}$")
    ax2.set_ylabel(r"deprotonated fraction $\alpha$")
    ax2.set_title(r"(b) regulated polyacid, p$K_a$ = 5, $C_A = 0.1$")
    ax2.legend(loc="lower right", fontsize=10)
    fig.tight_layout()
    S.save(fig, "fig_9_donnan_regulation")


if __name__ == "__main__":
    self_test()
    print("Ideal Donnan, X = 0.1")
    print("c_s      c_plus    c_minus   Phi       pH_in-pH_res")
    for salt in (0.001, 0.01, 0.1, 1.0):
        c_plus, c_minus, phi = ideal_donnan(0.1, salt)
        print(f"{salt:7.4f}  {c_plus:8.5f}  {c_minus:8.5f}  {phi:8.5f}  {phi / LN10:10.5f}")
    print("Charge regulation: pH_res = 5, pKa = 5, C_A = 0.1")
    for salt in (0.005, 0.02, 0.2):
        result = regulated_acid(5.0, 5.0, 0.1, salt)
        print(f"c_s = {salt:5.3f}: alpha = {result['alpha']:.5f}, pH_in = {result['pH_inside']:.5f}")
    plot()

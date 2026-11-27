"""
Toolbox of Section 12.2.6: from (T, p) to fugacity, chemical potential, and GCMC activity.

Implements the seven steps of Section 12.2.5 with the Peng-Robinson equation of state,
Equations (12.23)-(12.28), for a pure substance. The fluid is pedagogical and declared as such
(T_c = 200 K, p_c = 5 MPa, omega = 0.10); a real substance needs traceable critical data. Four
independent checks: the ideal limit phi -> 1 at 10 Pa; every root satisfies the cubic (12.26);
a subcritical saturation pressure at 150 K located by imposing f_l = f_v; and the activities
p/(k_B T) and phi p/(k_B T) between 0.01 and 20 MPa at 300 K. Draws Figure 12.5
(figures/fig_12_pressure_fugacity). Usage: python toolbox_pressure_fugacity.py
"""
from dataclasses import dataclass
from math import exp, log, sqrt

import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S

R = 8.31446261815324  # J mol^-1 K^-1
KB = 1.380649e-23  # J K^-1


@dataclass(frozen=True)
class Fluid:
    name: str
    tc: float  # K
    pc: float  # Pa
    omega: float


DEMO_FLUID = Fluid("illustrative PR fluid", tc=200.0, pc=5.0e6, omega=0.10)


def pr_groups(temperature: float, pressure: float, fluid: Fluid) -> tuple[float, float]:
    """Returns the dimensionless Peng--Robinson groups A and B."""
    tr = temperature / fluid.tc
    kappa = 0.37464 + 1.54226 * fluid.omega - 0.26992 * fluid.omega**2
    alpha = (1.0 + kappa * (1.0 - sqrt(tr))) ** 2
    a = 0.45724 * R**2 * fluid.tc**2 / fluid.pc * alpha
    b = 0.07780 * R * fluid.tc / fluid.pc
    return a * pressure / (R**2 * temperature**2), b * pressure / (R * temperature)


def pr_roots(temperature: float, pressure: float, fluid: Fluid) -> tuple[np.ndarray, float, float]:
    """Admissible real roots Z and groups A, B."""
    a_group, b_group = pr_groups(temperature, pressure, fluid)
    coefficients = [
        1.0,
        -(1.0 - b_group),
        a_group - 3.0 * b_group**2 - 2.0 * b_group,
        -(a_group * b_group - b_group**2 - b_group**3),
    ]
    roots = np.roots(coefficients)
    real = sorted(float(root.real) for root in roots if abs(root.imag) < 1.0e-9)
    admissible = np.asarray([z for z in real if z > b_group], dtype=float)
    if admissible.size == 0:
        raise ValueError("Peng--Robinson did not produce a real root with Z > B")
    return admissible, a_group, b_group


def ln_phi(z_factor: float, a_group: float, b_group: float) -> float:
    """Logarithm of the fugacity coefficient of a pure substance."""
    if b_group < 1.0e-14:
        return 0.0
    numerator = z_factor + (1.0 + sqrt(2.0)) * b_group
    denominator = z_factor + (1.0 - sqrt(2.0)) * b_group
    return (
        z_factor
        - 1.0
        - log(z_factor - b_group)
        - a_group / (2.0 * sqrt(2.0) * b_group) * log(numerator / denominator)
    )


def reservoir_state(
    temperature: float,
    pressure: float,
    fluid: Fluid,
    phase: str = "stable",
    reference_fugacity: float = 1.0e5,
) -> dict[str, float | np.ndarray]:
    """Converts (T,p) into phi, f, molar Delta mu, and z_GC=f/(kBT)."""
    roots, a_group, b_group = pr_roots(temperature, pressure, fluid)
    ln_phis = np.asarray([ln_phi(z, a_group, b_group) for z in roots])
    if phase == "vapor":
        index = roots.size - 1
    elif phase == "liquid":
        index = 0
    elif phase == "stable":
        index = int(np.argmin(ln_phis))
    else:
        raise ValueError("phase must be 'vapor', 'liquid', or 'stable'")
    phi = exp(float(ln_phis[index]))
    fugacity = phi * pressure
    return {
        "roots": roots,
        "ln_phis": ln_phis,
        "z_factor": float(roots[index]),
        "phi": phi,
        "fugacity_pa": fugacity,
        "delta_mu_j_mol": R * temperature * log(fugacity / reference_fugacity),
        "activity_m3": fugacity / (KB * temperature),
    }


def saturation_pressure_pr(temperature: float, fluid: Fluid) -> float:
    """Finds the PR psat by imposing equal fugacities of the extreme roots."""
    def difference(pressure: float) -> float | None:
        roots, a_group, b_group = pr_roots(temperature, pressure, fluid)
        if roots.size != 3:
            return None
        return ln_phi(float(roots[0]), a_group, b_group) - ln_phi(
            float(roots[-1]), a_group, b_group
        )

    pressures = np.geomspace(1.0e3, 0.999 * fluid.pc, 1200)
    previous: tuple[float, float] | None = None
    bracket: tuple[float, float] | None = None
    for pressure in pressures:
        value = difference(float(pressure))
        if value is None:
            continue
        if previous is not None and value * previous[1] <= 0.0:
            bracket = (previous[0], float(pressure))
            break
        previous = (float(pressure), value)
    if bracket is None:
        raise RuntimeError("No two-phase interval was found for this temperature")
    low, high = bracket
    f_low = difference(low)
    assert f_low is not None
    for _ in range(100):
        middle = 0.5 * (low + high)
        f_middle = difference(middle)
        if f_middle is None:
            raise RuntimeError("The three-root region was lost during the bisection")
        if f_low * f_middle <= 0.0:
            high = middle
        else:
            low, f_low = middle, f_middle
    return 0.5 * (low + high)


def cubic_residual(z_factor: float, a_group: float, b_group: float) -> float:
    return (
        z_factor**3
        - (1.0 - b_group) * z_factor**2
        + (a_group - 3.0 * b_group**2 - 2.0 * b_group) * z_factor
        - (a_group * b_group - b_group**2 - b_group**3)
    )


def main():
    temperature = 300.0
    low = reservoir_state(temperature, 10.0, DEMO_FLUID)
    print(f"Ideal limit: phi(300 K, 10 Pa) = {float(low['phi']):.8f}")
    maximum_residual = 0.0
    for pressure in np.geomspace(1.0e3, 20.0e6, 80):
        roots, a_group, b_group = pr_roots(temperature, float(pressure), DEMO_FLUID)
        maximum_residual = max(maximum_residual, max(abs(cubic_residual(float(z), a_group, b_group)) for z in roots))
    print(f"Largest residual of the cubic (12.26) over 80 pressures: {maximum_residual:.1e}")
    psat = saturation_pressure_pr(150.0, DEMO_FLUID)
    vapor = reservoir_state(150.0, psat, DEMO_FLUID, phase="vapor")
    liquid = reservoir_state(150.0, psat, DEMO_FLUID, phase="liquid")
    err = abs(log(float(vapor["fugacity_pa"]) / float(liquid["fugacity_pa"])))
    print(f"Saturation at 150 K: p_sat = {psat / 1e6:.6f} MPa; Z_vapor = {float(vapor['z_factor']):.4f}, "
          f"Z_liquid = {float(liquid['z_factor']):.4f}; |ln(f_v/f_l)| = {err:.1e}")
    print("Activity at 300 K (nm^-3):   p (MPa)   phi      p/kT     phi p/kT")
    for p in (0.1, 1.0, 5.0, 10.0, 20.0):
        st = reservoir_state(temperature, p * 1e6, DEMO_FLUID)
        print(f"                             {p:6.1f}   {float(st['phi']):.4f}   {p * 1e6 / (KB * temperature) / 1e27:7.4f}"
              f"   {float(st['activity_m3']) / 1e27:7.4f}")
    if abs(float(low["phi"]) - 1.0) > 1e-5 or maximum_residual > 1e-9 or err > 1e-9:
        raise AssertionError("A check failed")

    pressures = np.linspace(1.0e4, 20.0e6, 180)
    ideal = pressures / (KB * temperature) / 1e27
    pr = np.array([float(reservoir_state(temperature, float(p), DEMO_FLUID)["activity_m3"]) for p in pressures]) / 1e27
    phis = pr / ideal
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    a.plot(pressures / 1e6, ideal, "--", color=S.BLACK, lw=1.8, label=r"ideal: $z_{GC} = p/k_BT$")
    a.plot(pressures / 1e6, pr, color=S.BLUE, lw=2.4, label=r"Peng–Robinson: $z_{GC} = \phi p/k_BT$")
    a.set_xlabel("pressure $p$ (MPa)")
    a.set_ylabel(r"activity $z_{GC}$ (nm$^{-3}$)")
    a.set_title("(a) reservoir activity at 300 K")
    a.legend(loc="upper left")
    b.plot(pressures / 1e6, phis, color=S.VERMILION, lw=2.4)
    b.axhline(1.0, color=S.BLACK, ls="--", lw=1.4)
    b.set_xlabel("pressure $p$ (MPa)")
    b.set_ylabel(r"fugacity coefficient $\phi$")
    b.set_title("(b) correction relative to the ideal gas")
    fig.tight_layout()
    S.save(fig, "fig_12_pressure_fugacity")


if __name__ == "__main__":
    main()

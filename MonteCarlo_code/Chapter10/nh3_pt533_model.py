"""
NH3 oxidation on Pt(533): reaction network and kinetic parameters of Rafti, Vicente, Albesa, Scheibe,
and Imbihl, Surface Science 606 (2012) 12-20 (Tables 1 and 2), written for a single-site lattice.

Species on a site: * (empty), O, OH, NH3, NH2, NH, N, NO. Elementary steps (k_i = nu_i exp(-E_i/RT)):
  R1   O2(g) + 2*  -> 2 O          k1 = lambda_O2 s01(T) p_O2 (per empty nearest-neighbor pair)
  R1-  2 O -> O2(g) + 2*           k2
  R2   NH3(g) + * -> NH3           k3 = lambda_NH3 s03 p_NH3
  R2-  NH3 -> NH3(g) + *           k4
  R3   NH3 + O <-> NH2 + OH        k5, k6
  R4   NH2 + O <-> NH + OH         k7, k8
  R5   NH + O  <-> N + OH          k9, k10
  R6   NH3 + OH -> NH2 + H2O(g) + *   k11
  R7   NH2 + OH -> NH + H2O(g) + *    k12
  R8   NH + OH  -> N + H2O(g) + *     k13
  R9   2 OH -> O + H2O(g) + *         k14
  R10  2 N -> N2(g) + 2*              k15
  R11  N + O <-> NO + *               k16, k17
  R12  NO -> NO(g) + *                k18
  R13a NO + N -> N2O(g) + 2*          k19
Simplifications with respect to the paper (declared in the text): one adsorption site per species and
free-site factor theta_* = 1 - sum(theta) instead of the saturation prefactors 2.5 and 1.6; no defect
sites (theta_h = 0.0001 in the paper). The O2 sticking coefficient follows the precursor model of
Eq. (10) of the paper, s01 = alpha / [1 + (nu_d/nu_c) exp(-E1/RT)], with alpha = 0.33, nu_d/nu_c = 18, and
E1 = 12 kJ/mol, which makes it decrease with temperature as stated in the paper.
Mean-field equations of this network (MF) and the lattice rates per pair (lattice coordination z = 4)
are chosen so that the lattice model reduces to MF when the adsorbates are well mixed.
"""
import numpy as np
from scipy.integrate import solve_ivp

R_GAS = 8.314462618e-3            # kJ/(mol K)
KB = 1.380649e-23
AMU = 1.66053907e-27
A_SITE = 1.0 / 1.5e19             # m^2 per site (Pt(111)-like site density, 1.5e15 cm^-2)
T_GAS = 300.0
SPECIES = ["O", "OH", "NH3", "NH2", "NH", "N", "NO"]
O, OH, NH3, NH2, NH, N, NO = range(7)

#            E (kJ/mol), nu (s^-1)    from Table 1
TABLE = {"k2": (185, 3.6e13), "k4": (69, 2.0e10), "k5": (55, 3.7e11), "k6": (22, 3.0e11), "k7": (87, 6.1e12),
         "k8": (128, 3.0e11), "k9": (84, 1.0e13), "k10": (57, 3.0e11), "k11": (73, 3.9e12), "k12": (22, 3.4e12),
         "k13": (22, 5.1e11), "k14": (75, 1.0e13), "k15": (100, 2.0e11), "k16": (85, 2.0e15), "k17": (100, 2.0e15),
         "k18": (163, 8.0e14), "k19": (155, 1.1e14)}
ALPHA, NUD_NUC, E1, S03 = 0.33, 18.0, 12.0, 0.47


def impingement(p_mbar, mass_amu):
    """Gas molecules hitting one site per second at pressure p (mbar)."""
    return p_mbar * 100.0 / np.sqrt(2 * np.pi * mass_amu * AMU * KB * T_GAS) * A_SITE


def constants(T, p_O2, p_NH3):
    k = {name: nu * np.exp(-E / (R_GAS * T)) for name, (E, nu) in TABLE.items()}
    s01 = ALPHA / (1.0 + NUD_NUC * np.exp(-E1 / (R_GAS * T)))
    k["k1"] = impingement(p_O2, 32.0) * s01
    k["k3"] = impingement(p_NH3, 17.0) * S03
    return k


def mf_rhs(theta, k):
    """Mean-field equations of the single-site network (coverages in ML, time in s)."""
    th = np.clip(theta, 0, 1)
    o, oh, a3, a2, a1, n, no = th
    e = max(1.0 - th.sum(), 0.0)
    r = {"R1": k["k1"] * e * e, "R1-": k["k2"] * o * o, "R2": k["k3"] * e, "R2-": k["k4"] * a3,
         "R3": k["k5"] * a3 * o, "R3-": k["k6"] * a2 * oh, "R4": k["k7"] * a2 * o, "R4-": k["k8"] * a1 * oh,
         "R5": k["k9"] * a1 * o, "R5-": k["k10"] * n * oh, "R6": k["k11"] * a3 * oh, "R7": k["k12"] * a2 * oh,
         "R8": k["k13"] * a1 * oh, "R9": k["k14"] * oh * oh, "R10": k["k15"] * n * n, "R11": k["k16"] * n * o,
         "R11-": k["k17"] * no * e, "R12": k["k18"] * no, "R13a": k["k19"] * no * n}
    d = np.zeros(7)
    d[O] = 2 * r["R1"] - 2 * r["R1-"] - r["R3"] + r["R3-"] - r["R4"] + r["R4-"] - r["R5"] + r["R5-"] + r["R9"] \
        - r["R11"] + r["R11-"]
    d[OH] = r["R3"] - r["R3-"] + r["R4"] - r["R4-"] + r["R5"] - r["R5-"] - r["R6"] - r["R7"] - r["R8"] - 2 * r["R9"]
    d[NH3] = r["R2"] - r["R2-"] - r["R3"] + r["R3-"] - r["R6"]
    d[NH2] = r["R3"] - r["R3-"] - r["R4"] + r["R4-"] + r["R6"] - r["R7"]
    d[NH] = r["R4"] - r["R4-"] - r["R5"] + r["R5-"] + r["R7"] - r["R8"]
    d[N] = r["R5"] - r["R5-"] + r["R8"] - 2 * r["R10"] - r["R11"] + r["R11-"] - r["R13a"]
    d[NO] = r["R11"] - r["R11-"] - r["R12"] - r["R13a"]
    return d, r


def mf_steady(T, p_O2, p_NH3, t_end=1e4, scale_R11=1.0):
    """Stationary coverages and production rates (per site and second). scale_R11 multiplies k16 and k17."""
    k = constants(T, p_O2, p_NH3)
    k["k16"] *= scale_R11
    k["k17"] *= scale_R11
    sol = solve_ivp(lambda t, y: mf_rhs(y, k)[0], (0, t_end), np.zeros(7), method="LSODA", rtol=1e-8, atol=1e-12)
    th = sol.y[:, -1]
    _, r = mf_rhs(th, k)
    return th, {"N2": r["R10"], "NO": r["R12"], "N2O": r["R13a"], "H2O": r["R6"] + r["R7"] + r["R8"] + r["R9"]}

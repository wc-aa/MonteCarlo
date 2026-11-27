"""
Explicit Monte Carlo of an ionizable phase in equilibrium with a salt reservoir at fixed pH:
(a) a weak polyacid gel whose volume fluctuates (Section 9.5.1), and
(b) a rigid ionizable pore that partitions monovalent and divalent ions (Section 9.5.2).

The state is (V, n_dep, n_1, ..., n_m): the volume of the phase, the number of deprotonated
acid groups out of N_A, and the number of mobile ions of each species inside. Ions are ideal
and exchanged one at a time with an ideal, infinite reservoir (grand-canonical rule); the
protons are exchanged implicitly at the imposed pH. The phase pays a capacitor energy
U = (kappa_c/2) Q^2 for its net charge Q = sum_i z_i n_i - n_dep, as in
s8_donnan_iones_explicitos.py, which keeps it close to electroneutrality.
For the gel, the network contributes the Flory-Rehner free energy
    beta F_net(V) = ((V - V_p)/v_s) [ln(1 - phi) + chi phi]
                    + (3 N_ch/2) [(V/V_0)^(2/3) - 1] - (N_ch/2) ln(V/V_0),   phi = V_p/V,
and a move in ln V is accepted with
    min{1, exp[-beta dF_net - beta dU - beta Pi_res dV + (N_ion + 1) ln(V'/V)]},
where Pi_res = sum_i c_i,res k_B T is the osmotic pressure of the reservoir ions and
N_ion is the number of mobile ions in the gel.

Units: concentrations in mol/L, read as numbers of particles per volume unit
(1 volume unit = 1/(N_Av x 1 mol/L) = 1.66 nm^3), energies in k_B T.
"""
import math
import numpy as np

LN10 = math.log(10.0)


# ----------------------------------------------------------------- network free energy
def f_network(V, V0, Vp, v_s, chi, N_ch):
    phi = Vp / V
    mix = (V - Vp) / v_s * (math.log(1.0 - phi) + chi * phi)
    el = 1.5 * N_ch * ((V / V0) ** (2.0 / 3.0) - 1.0) - 0.5 * N_ch * math.log(V / V0)
    return mix + el


def pi_network(V, V0, Vp, v_s, chi, N_ch):
    """Osmotic pressure of the network (mixing + elastic), in k_B T per volume unit."""
    phi = Vp / V
    return -(math.log(1.0 - phi) + phi + chi * phi * phi) / v_s - N_ch / V * ((V / V0) ** (2.0 / 3.0) - 0.5)


# ----------------------------------------------------------------- Monte Carlo
def run_mc(pH, species, N_A, pKa, V, kappa_c=1.0, network=None, n_moves=400_000, equil=100_000,
           dlnV=0.05, seed=0):
    """species: list of (charge z, reservoir concentration). network: None (rigid phase) or a
    dict with V0, Vp, v_s, chi, N_ch. Returns averages of alpha, V, and the internal concentrations."""
    rng = np.random.default_rng(seed)
    m = len(species)
    z = [s[0] for s in species]
    cres = [s[1] for s in species]
    pi_res = sum(cres)
    n = [int(round(c * V)) for c in cres]
    n_dep = 0
    chem = 10.0 ** (pH - pKa)
    kinds = m + 1 + (1 if network else 0)        # ion species, protonation, volume
    r = rng.random((n_moves, 3))
    acc_v = tries_v = 0
    s_alpha = s_V = 0.0
    s_c = [0.0] * m
    s_Q = 0.0
    n_samp = 0
    a_series = []
    for step in range(n_moves):
        q = sum(z[i] * n[i] for i in range(m)) - n_dep
        k = int(kinds * r[step, 0])
        if k < m:                                 # insertion or removal of one ion of species k
            if r[step, 1] < 0.5:
                dq, ratio, dn = z[k], cres[k] * V / (n[k] + 1), +1
            else:
                dq, ratio, dn = -z[k], (n[k] / (cres[k] * V) if n[k] > 0 else 0.0), -1
            if ratio > 0.0 and r[step, 2] < ratio * math.exp(-0.5 * kappa_c * ((q + dq) ** 2 - q * q)):
                n[k] += dn
        elif k == m:                              # protonation move on a random group
            if r[step, 1] < n_dep / N_A:
                dq, ratio, dd = +1, 1.0 / chem, -1
            else:
                dq, ratio, dd = -1, chem, +1
            if r[step, 2] < ratio * math.exp(-0.5 * kappa_c * ((q + dq) ** 2 - q * q)):
                n_dep += dd
        else:                                     # volume move in ln V
            tries_v += 1
            Vn = V * math.exp(dlnV * (2.0 * r[step, 1] - 1.0))
            if Vn > network["Vp"] * 1.02:
                nion = sum(n)
                arg = (-(f_network(Vn, **network) - f_network(V, **network)) - pi_res * (Vn - V)
                       + (nion + 1) * math.log(Vn / V))
                if arg >= 0.0 or r[step, 2] < math.exp(arg):
                    V = Vn; acc_v += 1
            if step < equil and tries_v % 500 == 0:   # tune the step during equilibration only
                dlnV *= 1.1 if acc_v / tries_v > 0.4 else 0.9
                acc_v = tries_v = 0
        if step == equil:
            acc_v = tries_v = 0
        if step >= equil:
            n_samp += 1
            s_alpha += n_dep; s_V += V; s_Q += q
            for i in range(m):
                s_c[i] += n[i] / V
            if step % 50 == 0:
                a_series.append((n_dep / N_A, V))
    a_series = np.array(a_series)
    blocks = a_series.reshape(20, -1, 2).mean(axis=1)
    err = blocks.std(axis=0, ddof=1) / math.sqrt(20)
    return dict(alpha=s_alpha / n_samp / N_A, V=s_V / n_samp, c=[x / n_samp for x in s_c], Q=s_Q / n_samp,
                alpha_err=err[0], V_err=err[1], acc_V=(acc_v / tries_v if tries_v else None))


# ----------------------------------------------------------------- mean field (ideal Donnan)
def donnan_phi(X, species):
    """Phi = e psi / k_B T of a phase with fixed negative charge X: sum_i z_i c_i e^(-z_i Phi) = X."""
    def g(phi):
        return sum(zz * c * math.exp(-zz * phi) for zz, c in species) - X
    lo, hi = -30.0, 0.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if g(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def regulated_phase(pH, species, c_acid, pKa):
    """alpha = HH(pH_in) with X = c_acid alpha and pH_in = pH + Phi/ln 10, by bisection on alpha."""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        a = 0.5 * (lo + hi)
        phi = donnan_phi(c_acid * a, species)
        if a - 1.0 / (1.0 + 10.0 ** (pKa - pH - phi / LN10)) > 0:
            hi = a
        else:
            lo = a
    a = 0.5 * (lo + hi)
    phi = donnan_phi(c_acid * a, species)
    return dict(alpha=a, phi=phi, c=[c * math.exp(-zz * phi) for zz, c in species])


def mean_field_gel(pH, species, N_A, pKa, network):
    """Swollen volume from the osmotic balance Pi_net + sum_i (c_i,in - c_i,res) = 0."""
    def total(V):
        st = regulated_phase(pH, species, N_A / V, pKa)
        return pi_network(V, **network) + sum(st["c"]) - sum(c for _, c in species), st
    lo, hi = network["Vp"] * 1.05, network["V0"] * 40.0
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        if total(mid)[0] > 0:
            lo = mid
        else:
            hi = mid
    V = math.sqrt(lo * hi)
    st = total(V)[1]
    return dict(V=V, alpha=st["alpha"], phi=st["phi"], c=st["c"])


def self_test():
    # an uncharged rigid phase must hold the reservoir concentrations
    res = run_mc(5.0, [(+1, 0.05), (-1, 0.05)], N_A=1, pKa=50.0, V=1000.0, n_moves=60_000, equil=20_000, seed=5)
    assert all(abs(c - 0.05) < 0.004 for c in res["c"]), res
    # the mean-field Donnan potential reduces to the 1:1 formula
    phi = donnan_phi(0.1, [(+1, 0.01), (-1, 0.01)])
    cm = 0.5 * (-0.1 + math.sqrt(0.01 + 4e-4))
    assert abs(phi - math.log(cm / 0.01)) < 1e-9

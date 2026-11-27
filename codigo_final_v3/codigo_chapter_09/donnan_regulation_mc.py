"""
Charge regulation of a weak polyacid gel in Donnan equilibrium with a salt reservoir,
sampled with explicit ion exchanges and explicit protonation moves.

Model (same reduced units and capacitor energy as s8_donnan_iones_explicitos.py):
  * the gel has volume V_in and N_A acid groups, each protonated (HA) or deprotonated (A-);
  * Na+ and Cl- are counted individually; the reservoir is ideal and infinite, so each ion is
    inserted into or removed from the gel with the grand-canonical rule, which is the limit
    V_out -> infinity of the two-box transfer rule of s8;
  * the gel pays U = (kappa_c/2) Q^2 for a net charge Q = n_Na - n_Cl - n_dep (units of k_B T);
  * a protonation move flips one randomly chosen group; the proton is exchanged with the
    implicit reservoir at the imposed pH, so deprotonation is accepted with
    min{1, 10^(pH - pKa) exp(-beta dU)} and protonation with min{1, 10^(pKa - pH) exp(-beta dU)}.

The mean-field reference is the self-consistent solution of Section 9.4.4 (ideal Donnan
partition + Henderson-Hasselbalch at the internal pH), regulated_acid() of donnan_mean_field.py.
"""
import math
import numpy as np

LN10 = math.log(10.0)


def run_regulated_gel(pH, c_salt, pKa=5.0, c_acid=0.10, V_in=1000.0, kappa_c=0.08,
                      n_moves=300_000, equil=100_000, seed=0):
    """Returns <alpha>, its block error, the internal ion concentrations and <Q>."""
    rng = np.random.default_rng(seed)
    N_A = int(round(c_acid * V_in))
    n_dep = 0                                   # start fully protonated
    n_na = n_cl = int(round(c_salt * V_in))     # start with the reservoir salt concentration
    zs = c_salt * V_in                          # activity factor c_salt * V_in of each ion
    chem = 10.0 ** (pH - pKa)
    r = rng.random((n_moves, 3))
    a_tr, na_tr, cl_tr, q_tr = [], [], [], []
    for step in range(n_moves):
        q = n_na - n_cl - n_dep
        kind = int((3 if N_A else 2) * r[step, 0])  # 0: Na+, 1: Cl-, 2: protonation
        if kind == 2:
            if r[step, 1] < n_dep / N_A:        # chosen group is A-: propose protonation
                dq, ratio = +1, 1.0 / chem
                new = (n_na, n_cl, n_dep - 1)
            else:                               # chosen group is HA: propose deprotonation
                dq, ratio = -1, chem
                new = (n_na, n_cl, n_dep + 1)
        else:
            n = n_na if kind == 0 else n_cl
            z = 1 if kind == 0 else -1
            if r[step, 1] < 0.5:                # insertion
                dq, ratio = z, zs / (n + 1)
                n_new = n + 1
            else:                               # removal
                dq, ratio = -z, (n / zs if n > 0 else 0.0)
                n_new = n - 1
            new = (n_new, n_cl, n_dep) if kind == 0 else (n_na, n_new, n_dep)
        if ratio > 0.0:
            dU = 0.5 * kappa_c * ((q + dq) ** 2 - q ** 2)
            if r[step, 2] < ratio * math.exp(-dU):
                n_na, n_cl, n_dep = new
        if step >= equil:
            a_tr.append(n_dep); na_tr.append(n_na); cl_tr.append(n_cl); q_tr.append(n_na - n_cl - n_dep)
    a = np.array(a_tr) / max(N_A, 1)
    blocks = a.reshape(20, -1).mean(axis=1)
    return dict(alpha=a.mean(), alpha_err=blocks.std(ddof=1) / math.sqrt(20),
                c_na=np.mean(na_tr) / V_in, c_cl=np.mean(cl_tr) / V_in, Q=np.mean(q_tr), N_A=N_A)


def capacitor_mean_field(pH, c_salt, pKa=5.0, c_acid=0.10, V_in=1000.0, kappa_c=0.08):
    """Mean field of the same Hamiltonian: the ions and the protons see Phi = kappa_c <Q>.
    Solves Phi = kappa_c V_in [c_s e^-Phi - c_s e^Phi - c_acid alpha(Phi)] by bisection."""
    def alpha(phi):
        return 1.0 / (1.0 + 10.0 ** (pKa - pH - phi / LN10))

    def f(phi):
        return phi - kappa_c * V_in * (c_salt * math.exp(-phi) - c_salt * math.exp(phi) - c_acid * alpha(phi))
    lo, hi = -20.0, 0.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            hi = mid
        else:
            lo = mid
    phi = 0.5 * (lo + hi)
    return dict(phi=phi, alpha=alpha(phi))


def self_test():
    # without groups and with kappa_c -> 0 the gel must hold the reservoir concentration
    res = run_regulated_gel(5.0, 0.05, c_acid=0.0, kappa_c=0.0, n_moves=60_000, equil=20_000, seed=3)
    assert abs(res["c_na"] - 0.05) < 0.004 and abs(res["c_cl"] - 0.05) < 0.004, res

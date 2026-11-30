#!/usr/bin/env python3
"""
Chapter 9 — Section 4.2: the Donnan equilibrium emerging from a PARTICLE
simulation (not from the mean-field formula of s4).

s4_donnan_equilibrio.py solves the Donnan condition analytically (product
rule + exact electroneutrality). Here, instead, we simulate TWO EXPLICIT
compartments —"in" (the gel, with N_fix fixed negative charges) and "out"
(the salt reservoir, with a much larger volume)— separated by a membrane that
only the mobile ions (Na+, Cl-) can cross. The ions are discrete particles
counted one by one; the Monte Carlo move is the transfer of ONE ion at a time
between compartments, with the two-box particle-exchange acceptance criterion
(Gibbs-ensemble style, Panagiotopoulos 1987):

    acc(X->Y) = min{1, (N_s,X / (N_s,Y+1)) * (V_Y/V_X) * exp(-beta*dU)}

The energy dU is a "capacitor charging" energy: each compartment pays an
electrostatic penalty U = (kappa_c/2) Q^2 for building up a net charge Q
—the discrete, explicit analog of the Poisson energy of a charged region—.
With a large kappa_c (strong coupling / effective screening) this penalty
drives each compartment to quasi-electroneutrality, exactly the condition that
s4 imposes analytically by decree; here it EMERGES from sampling individual
particle exchanges.

Sanity check: the Donnan potential measured from the simulated equilibrium
co-ion concentrations (Cl-, excluded from the polyanionic gel),

    Delta_Psi_D_sim = (kT/e) * ln( [Cl-]_in / [Cl-]_out ),

must agree within ~10-15% with the analytic solution
s4_donnan_equilibrio.donnan_potential_mV(c_salt, c_fix).

Requirements: numpy, matplotlib
"""
import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import s4_donnan_equilibrio as s4

KT_OVER_E_MV = 25.693


def run_gibbs_donnan(c_fix, c_salt, V_in=1000.0, vol_ratio_out=20.0,
                      kappa_c=0.08, n_moves=400_000, equil=100_000, seed=0):
    """
    Explicit-particle simulation of the Donnan equilibrium by ion transfer
    (Gibbs-ensemble style) between two compartments.

    c_fix, c_salt : concentrations (reduced units, the same as s4) that set
                    the particle numbers: N_fix = c_fix*V_in,
                    N_salt = c_salt*V_out (Na+/Cl- pairs of the reservoir).
    V_in          : "volume" of the gel (arbitrary, consistent units).
    vol_ratio_out : V_out/V_in; large so that "out" behaves as an almost
                    infinite reservoir (its concentration barely changes).
    kappa_c       : capacitor stiffness (large => local quasi-electroneutrality,
                    the limit that reproduces the analytic formula of s4).

    Returns a dictionary with the mean equilibrium concentrations and the
    simulated Donnan potential (mV).
    """
    rng = np.random.default_rng(seed)
    V_out = vol_ratio_out * V_in

    N_fix = int(round(c_fix * V_in))                 # fixed charges (-1) in "in"
    N_salt = int(round(c_salt * V_out))               # salt pairs of the reservoir

    # Initial populations: the salt is split in proportion to the volumes and
    # the N_fix compensating counterions (Na+) also start in "in".
    n_cat_in = int(round(N_salt * V_in / (V_in + V_out))) + N_fix
    n_cat_out = N_salt - (n_cat_in - N_fix)
    n_an_in = int(round(N_salt * V_in / (V_in + V_out)))
    n_an_out = N_salt - n_an_in

    N_cat_tot = n_cat_in + n_cat_out                  # = N_salt + N_fix (conserved)
    N_an_tot = n_an_in + n_an_out                      # = N_salt          (conserved)

    def Q_in(nc_in, na_in):
        return nc_in - na_in - N_fix                   # net charge of "in"

    trace_an_in, trace_cat_in = [], []

    for step in range(n_moves):
        species = rng.integers(2)                       # 0: cation, 1: anion
        direction = rng.integers(2)                      # 0: in->out, 1: out->in

        if species == 0:                                 # ---- cation (Na+) ----
            if direction == 0 and n_cat_in > 0:            # in -> out
                Nx, Ny, Vx, Vy = n_cat_in, n_cat_out, V_in, V_out
                q_old = Q_in(n_cat_in, n_an_in)
                q_new = Q_in(n_cat_in - 1, n_an_in)
            elif direction == 1 and n_cat_out > 0:          # out -> in
                Nx, Ny, Vx, Vy = n_cat_out, n_cat_in, V_out, V_in
                q_old = Q_in(n_cat_in, n_an_in)
                q_new = Q_in(n_cat_in + 1, n_an_in)
            else:
                trace_an_in.append(n_an_in); trace_cat_in.append(n_cat_in)
                continue
        else:                                              # ---- anion (Cl-) ----
            if direction == 0 and n_an_in > 0:              # in -> out
                Nx, Ny, Vx, Vy = n_an_in, n_an_out, V_in, V_out
                q_old = Q_in(n_cat_in, n_an_in)
                q_new = Q_in(n_cat_in, n_an_in - 1)
            elif direction == 1 and n_an_out > 0:           # out -> in
                Nx, Ny, Vx, Vy = n_an_out, n_an_in, V_out, V_in
                q_old = Q_in(n_cat_in, n_an_in)
                q_new = Q_in(n_cat_in, n_an_in + 1)
            else:
                trace_an_in.append(n_an_in); trace_cat_in.append(n_cat_in)
                continue

        dU = 0.5 * kappa_c * (q_new ** 2 - q_old ** 2)
        acc = min(1.0, (Nx / (Ny + 1)) * (Vy / Vx) * np.exp(-dU))

        if rng.random() < acc:
            if species == 0:
                if direction == 0:
                    n_cat_in -= 1; n_cat_out += 1
                else:
                    n_cat_in += 1; n_cat_out -= 1
            else:
                if direction == 0:
                    n_an_in -= 1; n_an_out += 1
                else:
                    n_an_in += 1; n_an_out -= 1

        trace_an_in.append(n_an_in)
        trace_cat_in.append(n_cat_in)

    trace_an_in = np.array(trace_an_in[equil:])
    trace_cat_in = np.array(trace_cat_in[equil:])

    c_an_in = trace_an_in.mean() / V_in
    c_an_out = (N_an_tot - trace_an_in.mean()) / V_out
    c_cat_in = trace_cat_in.mean() / V_in
    c_cat_out = (N_cat_tot - trace_cat_in.mean()) / V_out

    psi_D_sim = KT_OVER_E_MV * np.log(c_an_in / c_an_out)   # co-ion = anion

    return dict(c_an_in=c_an_in, c_an_out=c_an_out,
                c_cat_in=c_cat_in, c_cat_out=c_cat_out,
                psi_D_sim=psi_D_sim, N_fix=N_fix, N_salt=N_salt)


if __name__ == "__main__":
    c_fix = 0.10
    c_salt_values = [0.02, 0.05, 0.10, 0.30]

    psi_sim, psi_ana = [], []
    print("c_salt(M)   psi_D_simulated(mV)   psi_D_analytic_s4(mV)   rel.diff")
    for cs in c_salt_values:
        res = run_gibbs_donnan(c_fix, cs, seed=int(cs * 1000) + 1)
        ana = s4.donnan_potential_mV(cs, c_fix)
        rel = abs(res["psi_D_sim"] - ana) / abs(ana)
        psi_sim.append(res["psi_D_sim"]); psi_ana.append(ana)
        print(f"{cs:8.3f}   {res['psi_D_sim']:16.2f}   {ana:18.2f}   {rel*100:8.1f} %")

    psi_sim = np.array(psi_sim); psi_ana = np.array(psi_ana)
    rel_errors = np.abs(psi_sim - psi_ana) / np.abs(psi_ana)
    worst = rel_errors.max() * 100
    print(f"\n[Sanity] worst relative difference, simulation vs. analytic (s4) = "
          f"{worst:.1f} % (target: <= 15 %)")

    cs_fine = np.logspace(np.log10(0.01), np.log10(0.5), 100)
    psi_fine_ana = s4.donnan_potential_mV(cs_fine, c_fix)

    plt.figure(figsize=(6.4, 4.6))
    plt.semilogx(cs_fine, psi_fine_ana, "k-", lw=2,
                 label="Analytic (s4, mean field)")
    plt.semilogx(c_salt_values, psi_sim, "o", ms=8, mfc="crimson", mec="k",
                 label="Particle simulation (Gibbs, this script)")
    plt.axhline(0, c="gray", lw=0.8)
    plt.xlabel(r"$c_{salt}$ (M, reduced units)")
    plt.ylabel(r"$\Delta\Psi_D$ (mV)")
    plt.title("Donnan potential: explicit particles vs. mean field")
    plt.legend(); plt.grid(alpha=0.3, which="both"); plt.tight_layout()
    plt.savefig("fig_s8_donnan_iones_explicitos.png", dpi=150)
    print("Figure saved: fig_s8_donnan_iones_explicitos.png")

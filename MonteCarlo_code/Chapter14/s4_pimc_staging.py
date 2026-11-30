#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chapter 14 - script s4_pimc_staging.py
Path Integral Monte Carlo (PIMC) for the 1D quantum harmonic oscillator,
comparing LOCAL Metropolis moves (bead by bead) with STAGING moves
(reconstruction of whole segments by a Brownian bridge that is exact with
respect to the harmonic part of the action).

The comments and the figure explicitly distinguish three different
statistical objects produced by a PIMC simulation:
  (i)   the distribution of ONE individual replica x_j (which samples
        |psi_0(x)|^2 approximately only in the limit M -> infinity),
  (ii)  the distribution of the CENTROID x_c = (1/M) sum_j x_j of the ring
        polymer (relevant for centroid estimators and RPMD),
  (iii) the thermodynamic energy estimator, built from the averaged
        virial/action of the whole polymer, NOT from a single replica.
The main code reports the total energy with the THERMODYNAMIC estimator
(based on the kinetic-energy operator through finite differences of the
beads), and plots separately the density of ONE replica and that of the
centroid so that the conceptual difference is visible.

CORREGIDO (v6):
- The thermodynamic energy was compared with the continuum energy, (1/2) coth(beta/2) = 0.50248,
  with a tolerance of 0.15 and no error bar. The thermodynamic estimator is exactly
  -d ln Z_M / d beta of the discretized model with M beads, whose value is computed without sampling
  from the normal modes of the ring (exact_discrete_energy): 0.50031 for beta = 6 and M = 32. The
  comparison is now against that value, with a block error.
- The centroid virial estimator was added (centroid_virial_energy_estimator), which Section
  14.4.3 compares with the thermodynamic one: for the harmonic oscillator both have the same
  expected value, but the variance of the thermodynamic estimator grows with M and that of the
  virial estimator does not.
- Panel (b) said that one replica samples |psi_0|^2; at beta = 6 it samples the thermal density
  of the discretized ring (variance 0.50031), and the centroid has exact variance 1/beta.
- Explicit seed in the functions (before: global generator).
"""

import os
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def potential_energy(x):
    return 0.5 * x**2


def thermodynamic_energy_estimator(x_paths, beta, num_beads):
    """Plain thermodynamic estimator: <E> = M/(2 beta) - (M/(2 beta^2)) <sum_j (x_j-x_{j+1})^2>
    + <V> averaged over the beads (standard form of the 1D thermodynamic estimator)."""
    M = num_beads
    diffs = x_paths - np.roll(x_paths, -1, axis=1)
    spring_term = np.mean(np.sum(diffs**2, axis=1))
    kinetic = 0.5 * M / beta - 0.5 * (M / beta**2) * spring_term
    potential = np.mean(np.mean(potential_energy(x_paths), axis=1))
    return kinetic + potential


def centroid_virial_energy_estimator(x_paths, beta):
    """CORREGIDO (v6): centroid virial estimator (1D, m = hbar = 1), per configuration:
    E_cv = 1/(2 beta) + (1/M) sum_j [ (1/2)(x_j - x_c) V'(x_j) + V(x_j) ], with V'(x) = x."""
    xc = x_paths.mean(axis=1, keepdims=True)
    return 0.5 / beta + np.mean(0.5 * (x_paths - xc) * x_paths + potential_energy(x_paths), axis=1)


def thermodynamic_energy_per_config(x_paths, beta, num_beads):
    """CORREGIDO (v6): the same thermodynamic estimator, per configuration (for errors and variance)."""
    M = num_beads
    diffs = x_paths - np.roll(x_paths, -1, axis=1)
    return 0.5 * M / beta - 0.5 * (M / beta**2) * np.sum(diffs**2, axis=1) + np.mean(potential_energy(x_paths), axis=1)


def exact_discrete_energy(beta, num_beads):
    """CORREGIDO (v6): exact energy of the discretized ring (primitive action), E = -d ln Z_M / d beta,
    with Z_M proportional to (M/beta)^(M/2) prod_k lambda_k^(-1/2) and
    lambda_k = (M/beta) 4 sin^2(pi k/M) + beta/M. For the oscillator it equals <x_j^2> = (1/M) sum 1/lambda_k."""
    M = num_beads
    s2 = 4.0 * np.sin(np.pi * np.arange(M) / M)**2
    lam = (M / beta) * s2 + beta / M
    dlam = -(M / beta**2) * s2 + 1.0 / M
    return M / (2.0 * beta) + 0.5 * np.sum(dlam / lam)


def block_error(series, n_blocks=20):
    """CORREGIDO (v6): standard error from block averages."""
    blocks = np.array([b.mean() for b in np.array_split(np.asarray(series), n_blocks)])
    return blocks.std(ddof=1) / np.sqrt(n_blocks)


def autocorrelation_time(series, max_lag=None):
    series = np.asarray(series)
    n = len(series)
    if max_lag is None:
        max_lag = min(n // 4, 2000)
    series = series - np.mean(series)
    var = np.mean(series**2)
    if var < 1e-14:
        return 1.0
    tau_int = 1.0
    for t in range(1, max_lag):
        c_t = np.mean(series[:n - t] * series[t:]) / var
        if c_t <= 0:
            break
        tau_int += 2.0 * c_t
    return tau_int


def run_pimc_local(beta=6.0, num_beads=32, num_steps=4000, delta_local=0.5, delta_global=1.0,
                    record_every=1, seed=None):
    if seed is not None:
        np.random.seed(seed)   # CORREGIDO (v6): explicit seed
    x = np.zeros(num_beads)
    k_spring = num_beads / beta
    potential_coef = beta / num_beads
    centroid_trace = []
    path_snapshots = []

    for step in range(num_steps):
        for j in range(num_beads):
            x_old = x[j]
            x_new = x_old + np.random.uniform(-delta_local, delta_local)
            j_prev, j_next = (j - 1) % num_beads, (j + 1) % num_beads

            s_spring_old = 0.5 * k_spring * ((x_old - x[j_prev])**2 + (x[j_next] - x_old)**2)
            s_spring_new = 0.5 * k_spring * ((x_new - x[j_prev])**2 + (x[j_next] - x_new)**2)
            s_pot_old = potential_coef * potential_energy(x_old)
            s_pot_new = potential_coef * potential_energy(x_new)

            delta_s = (s_spring_new + s_pot_new) - (s_spring_old + s_pot_old)
            if np.random.uniform(0, 1) < np.exp(-delta_s):
                x[j] = x_new

        dx_global = np.random.uniform(-delta_global, delta_global)
        s_pot_old_sum = potential_coef * np.sum(potential_energy(x))
        s_pot_new_sum = potential_coef * np.sum(potential_energy(x + dx_global))
        if np.random.uniform(0, 1) < np.exp(-(s_pot_new_sum - s_pot_old_sum)):
            x = x + dx_global

        centroid_trace.append(np.mean(x))
        if step >= num_steps // 2:
            path_snapshots.append(x.copy())

    return np.array(centroid_trace), np.array(path_snapshots), k_spring


def run_pimc_staging(beta=6.0, num_beads=32, num_steps=4000, stage_length=8, delta_global=1.0, seed=None):
    """Rebuild segments of (L-1) inner beads with an exact Brownian bridge.
    (num_beads // stage_length) staging moves are made per recorded step, so that
    each 'step' covers a number of beads comparable to a full sweep of the local
    sampler (a comparison at equivalent computational effort)."""
    x = np.zeros(num_beads)
    tau_bead = beta / num_beads
    potential_coef = tau_bead
    k_spring = num_beads / beta
    centroid_trace = []
    path_snapshots = []
    L = stage_length
    moves_per_step = max(1, num_beads // L)
    if seed is not None:
        np.random.seed(seed)   # CORREGIDO (v6): explicit seed

    for step in range(num_steps):
        for _move in range(moves_per_step):
            j0 = np.random.randint(0, num_beads)
            indices = [(j0 + k) % num_beads for k in range(L + 1)]
            x_old_segment = x[indices].copy()
            x0_fixed, xL_fixed = x_old_segment[0], x_old_segment[-1]

            x_new_segment = np.empty(L + 1)
            x_new_segment[0], x_new_segment[-1] = x0_fixed, xL_fixed
            x_prev = x0_fixed
            for k in range(1, L):
                mean_k = ((L - k) * x_prev + xL_fixed) / (L - k + 1)
                sigma_k2 = tau_bead * (L - k) / (L - k + 1)
                x_prev = mean_k + np.random.normal(0.0, np.sqrt(sigma_k2))
                x_new_segment[k] = x_prev

            v_old = np.sum(potential_energy(x_old_segment[1:L]))
            v_new = np.sum(potential_energy(x_new_segment[1:L]))
            if np.random.uniform(0, 1) < np.exp(-potential_coef * (v_new - v_old)):
                for k in range(1, L):
                    x[indices[k]] = x_new_segment[k]

        dx_global = np.random.uniform(-delta_global, delta_global)
        s_pot_old_sum = potential_coef * np.sum(potential_energy(x))
        s_pot_new_sum = potential_coef * np.sum(potential_energy(x + dx_global))
        if np.random.uniform(0, 1) < np.exp(-(s_pot_new_sum - s_pot_old_sum)):
            x = x + dx_global

        centroid_trace.append(np.mean(x))
        if step >= num_steps // 2:
            path_snapshots.append(x.copy())

    return np.array(centroid_trace), np.array(path_snapshots), k_spring


def main():
    np.random.seed(42)   # global seed of the run (the functions accept seed=)
    fig_dir = "../figuras"
    os.makedirs(fig_dir, exist_ok=True)

    beta, num_beads = 6.0, 32

    t0 = time.time()
    centroid_local, paths_local, k_spring = run_pimc_local(
        beta=beta, num_beads=num_beads, num_steps=4000)
    t_local = time.time() - t0

    t0 = time.time()
    centroid_stage, paths_stage, _ = run_pimc_staging(
        beta=beta, num_beads=num_beads, num_steps=4000, stage_length=8)
    t_stage = time.time() - t0

    tau_local = autocorrelation_time(centroid_local)
    tau_stage = autocorrelation_time(centroid_stage)

    e_local = thermodynamic_energy_estimator(paths_local, beta, num_beads)
    e_stage = thermodynamic_energy_estimator(paths_stage, beta, num_beads)
    e_cont = 0.5 / np.tanh(beta / 2.0)  # thermal energy of the 1D QHO in the continuum (M -> infinity)
    # CORREGIDO (v6): exact reference of the discretized model, block errors and virial estimator
    e_exact = exact_discrete_energy(beta, num_beads)
    e_th_stage = thermodynamic_energy_per_config(paths_stage, beta, num_beads)
    e_cv_stage = centroid_virial_energy_estimator(paths_stage, beta)
    err_th, err_cv = block_error(e_th_stage), block_error(e_cv_stage)

    print(f"tau_int (local)   = {tau_local:.1f}")
    print(f"tau_int (staging) = {tau_stage:.1f}")
    print(f"E (local, thermodynamic)   = {e_local:.4f}")
    print(f"E (staging, thermodynamic) = {e_stage:.4f} +/- {err_th:.4f}  (per-configuration std {e_th_stage.std():.3f})")
    print(f"E (staging, virial)        = {e_cv_stage.mean():.4f} +/- {err_cv:.4f}  (per-configuration std {e_cv_stage.std():.3f})")
    print(f"Exact E, ring of M = {num_beads} beads = {e_exact:.5f}; continuum = {e_cont:.5f}")

    assert tau_stage < tau_local, "staging should reduce the autocorrelation time of the centroid"
    assert abs(e_stage - e_exact) < 3.0 * err_th, "the thermodynamic energy (staging) should match the exact value"
    assert abs(e_cv_stage.mean() - e_exact) < 3.0 * err_cv, "the virial energy (staging) should match the exact value"

    # --- Figure ---
    fig, axes = plt.subplots(2, 2, figsize=(11, 9))

    ax = axes[0, 0]
    ax.plot(centroid_local[:800], color='tab:blue', lw=0.7, label=f'Local ' + r'($\tau_{int}$' + f'={tau_local:.0f})')
    ax.plot(centroid_stage[:800], color='tab:orange', lw=0.7, alpha=0.8,
            label=f'Staging ' + r'($\tau_{int}$' + f'={tau_stage:.0f})')
    ax.set_xlabel('Monte Carlo step')
    ax.set_ylabel('Centroid ' + r'$x_c$')
    ax.set_title('(a) Centroid trace: local vs. staging')
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    replica0_local = paths_local[:, 0]
    x_grid = np.linspace(-4, 4, 200)
    psi0_sq = np.exp(-x_grid**2) / np.sqrt(np.pi)
    ax.hist(replica0_local, bins=60, density=True, alpha=0.5, color='tab:blue',
            label='One replica (bead 0)')
    ax.hist(paths_local.mean(axis=1), bins=60, density=True, alpha=0.5, color='tab:green',
            label='Polymer centroid')
    ax.plot(x_grid, psi0_sq, 'k--', label=r'$|\psi_0(x)|^2$ (T=0; at beta=6 the replica samples the thermal density)')
    ax.set_xlabel('x')
    ax.set_ylabel('Density')
    ax.set_title('(b) Single replica vs. centroid (not the same quantity)')
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    for snap in paths_local[::200][:6]:
        theta = np.linspace(0, 2 * np.pi, num_beads, endpoint=False)
        ax.plot(np.append(theta, theta[0]) * 180 / np.pi, np.append(snap, snap[0]), '-o', ms=2, alpha=0.6)
    ax.set_xlabel(r'Replica index (mapped to $360^\circ$)')
    ax.set_ylabel('x')
    ax.set_title('(c) Ring-polymer configurations (local sampling)')

    ax = axes[1, 1]
    methods = ['Local', 'Staging']
    times = [t_local, t_stage]
    taus = [tau_local, tau_stage]
    efficiency = [1.0 / (t * tau) for t, tau in zip(times, taus)]
    efficiency = np.array(efficiency) / efficiency[0]
    ax.bar(methods, efficiency, color=['tab:blue', 'tab:orange'])
    ax.set_ylabel('Relative efficiency (normalized to the local method)')
    ax.set_title('(d) Statistical efficiency: staging vs. local')

    fig.suptitle('Figure 14.4 - PIMC of the harmonic oscillator: local vs. staging moves')
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig_14_4_pimc_staging.png"), dpi=150)
    plt.close(fig)
    print("Figure saved to", os.path.join(fig_dir, "fig_14_4_pimc_staging.png"))


if __name__ == "__main__":
    main()

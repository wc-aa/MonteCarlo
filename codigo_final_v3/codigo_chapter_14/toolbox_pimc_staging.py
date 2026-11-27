"""
Toolbox of Section 14.4.4: staging against local sampling of a ring polymer.

Harmonic oscillator at beta = 6 with P = 32 beads. Two chains of 20 000 sweeps each: bead-by-bead
Metropolis moves and staging moves, Equation (14.33), which rebuild segments of L = 8 beads exactly from
the free-particle Brownian bridge and accept with the potential part of the action only (about P beads
updated per sweep in both cases). The script compares the bead variance, with block errors, with the
exact value of the discretized ring, and measures the integrated autocorrelation time of the centroid.
Draws Figure 14.12 (figures/fig_14_pimc_staging). Usage: python toolbox_pimc_staging.py
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


def potential_energy(x):
    """1D harmonic potential."""
    return 0.5 * x**2


def autocorrelation_time(series, max_lag=None):
    """
    Integrated autocorrelation time tau_int = 1 + 2*sum_{t=1}^{T} C(t), truncating the sum when
    C(t) first drops below zero (simplified automatic window).
    """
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


def run_pimc_local(beta=6.0, num_beads=32, num_steps=20000, delta_local=0.5):
    """
    Local replica of the bead-by-bead Metropolis algorithm of s3_pimc_ring.py, used as the
    autocorrelation reference. Returns the centroid trace (one value per sweep) and the bead
    positions sampled in production.
    """
    x = np.zeros(num_beads)
    k_spring = num_beads / beta
    potential_coef = beta / num_beads

    centroid_trace = np.empty(num_steps)
    sampled_positions = []

    for step in range(num_steps):
        for j in range(num_beads):
            x_old = x[j]
            x_new = x_old + np.random.uniform(-delta_local, delta_local)
            j_prev = (j - 1) % num_beads
            j_next = (j + 1) % num_beads

            s_spring_old = 0.5 * k_spring * ((x_old - x[j_prev])**2 + (x[j_next] - x_old)**2)
            s_spring_new = 0.5 * k_spring * ((x_new - x[j_prev])**2 + (x[j_next] - x_new)**2)
            s_pot_old = potential_coef * potential_energy(x_old)
            s_pot_new = potential_coef * potential_energy(x_new)

            delta_s = (s_spring_new + s_pot_new) - (s_spring_old + s_pot_old)
            if np.random.uniform(0, 1) < np.exp(-delta_s):
                x[j] = x_new

        centroid_trace[step] = np.mean(x)
        if step >= num_steps // 2:
            sampled_positions.extend(x)

    return centroid_trace, np.array(sampled_positions)


def run_pimc_staging(beta=6.0, num_beads=32, num_steps=20000, stage_length=8):
    """
    Staging PIMC: rebuilds segments of (stage_length - 1) inner beads with the exact Brownian
    bridge and accepts or rejects on the external potential only. One step is a sweep of
    ceil(M / (L-1)) segments (CORREGIDO v6). Returns the centroid trace (one value per sweep) and
    the bead positions sampled in production.
    """
    x = np.zeros(num_beads)
    tau_bead = beta / num_beads
    potential_coef = tau_bead  # = beta/M, the same coefficient as in run_pimc_local

    centroid_trace = np.empty(num_steps)
    sampled_positions = []
    L = stage_length

    segments_per_sweep = int(np.ceil(num_beads / (L - 1)))   # CORREGIDO (v6): equal work per step
    for step in range(num_steps):
      for _segment in range(segments_per_sweep):
        # Random starting point of the segment to rebuild
        j0 = np.random.randint(0, num_beads)
        indices = [(j0 + k) % num_beads for k in range(L + 1)]

        x_old_segment = x[indices].copy()
        x0_fixed = x_old_segment[0]
        xL_fixed = x_old_segment[-1]

        # Exact Brownian bridge for the inner beads
        x_new_segment = np.empty(L + 1)
        x_new_segment[0] = x0_fixed
        x_new_segment[-1] = xL_fixed
        x_prev = x0_fixed
        for k in range(1, L):
            mean_k = ((L - k) * x_prev + xL_fixed) / (L - k + 1)
            sigma_k2 = tau_bead * (L - k) / (L - k + 1)
            x_prev = mean_k + np.random.normal(0.0, np.sqrt(sigma_k2))
            x_new_segment[k] = x_prev

        # Metropolis acceptance on the external potential only (the spring part is sampled
        # exactly by construction)
        v_old = np.sum(potential_energy(x_old_segment[1:L]))
        v_new = np.sum(potential_energy(x_new_segment[1:L]))
        delta_s_pot = potential_coef * (v_new - v_old)

        if np.random.uniform(0, 1) < np.exp(-delta_s_pot):
            for k in range(1, L):
                x[indices[k]] = x_new_segment[k]

      centroid_trace[step] = np.mean(x)
      if step >= num_steps // 2:
          sampled_positions.extend(x)

    return centroid_trace, np.array(sampled_positions)


def main():
    np.random.seed(42)
    beta, P, sweeps = 6.0, 32, 20000
    c_loc, x_loc = run_pimc_local(beta=beta, num_beads=P, num_steps=sweeps)
    c_stg, x_stg = run_pimc_staging(beta=beta, num_beads=P, num_steps=sweeps, stage_length=8)
    t_loc, t_stg = autocorrelation_time(c_loc), autocorrelation_time(c_stg)
    def block_err(pos, n=20):
        b = np.array([blk.mean() for blk in np.array_split(pos ** 2, n)])
        return b.std(ddof=1) / np.sqrt(n)
    lam = (P / beta) * 4.0 * np.sin(np.pi * np.arange(P) / P) ** 2 + beta / P
    v_ex = np.mean(1.0 / lam)
    print(f"Harmonic oscillator, beta = {beta}, P = {P} beads; {sweeps} sweeps per method")
    print("                      <x^2> per bead        tau_int of the centroid")
    print(f"  local moves        {np.var(x_loc):.5f} +/- {block_err(x_loc):.5f}     {t_loc:8.2f} sweeps")
    print(f"  staging, L = 8     {np.var(x_stg):.5f} +/- {block_err(x_stg):.5f}     {t_stg:8.2f} sweeps")
    print(f"Exact for the ring of P = {P}: {v_ex:.5f}; continuum (1/2) coth(beta/2): {0.5 / np.tanh(beta / 2):.5f}")
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    n = 2000
    a.plot(np.arange(n), c_loc[-n:], color=S.VERMILION, lw=0.9, label="local moves")
    a.plot(np.arange(n), c_stg[-n:], color=S.BLUE, lw=0.9, label="staging, $L = 8$")
    a.set_xlabel("sweep"); a.set_ylabel(r"centroid $x_c$"); a.set_title("(a) last 2000 sweeps")
    a.legend(loc="upper right", fontsize=10)
    def acf(s, m=400):
        s = np.asarray(s) - np.mean(s); v = np.var(s)
        return np.array([1.0] + [np.mean(s[:-k] * s[k:]) / v for k in range(1, m)])
    b.plot(acf(c_loc), color=S.VERMILION, lw=1.8, label=rf"local, $\tau_{{\mathrm{{int}}}} = {t_loc:.0f}$")
    b.plot(acf(c_stg), color=S.BLUE, lw=1.8, label=rf"staging, $\tau_{{\mathrm{{int}}}} = {t_stg:.0f}$")
    b.axhline(0, color=S.BLACK, lw=0.8)
    b.set_xlabel("lag (sweeps)"); b.set_ylabel("autocorrelation of $x_c$"); b.set_title("(b) centroid autocorrelation")
    b.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    S.save(fig, "fig_14_pimc_staging")


if __name__ == "__main__":
    main()

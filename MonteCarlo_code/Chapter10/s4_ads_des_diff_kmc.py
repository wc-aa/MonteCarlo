"""
Adsorption-Desorption-Diffusion KMC on a 2D lattice (single species, non-reactive)
This script implements, on a square lattice with one adsorbate species A, a dynamic
event catalog of adsorption, environment-dependent desorption, and diffusion, with
LOCAL updates of only the affected sites after each event (Sections 10.6.1 and 10.6.4). It compares
the cooperative case (E_nn > 0, lateral attraction between neighboring adsorbates)
against a reference case with no lateral interaction (E_nn = 0, Langmuir-like limit),
and shows that lateral cooperativity raises the steady-state coverage above the
non-interacting reference (Section 10.6 of the chapter).

CORREGIDO (v6): the diffusion rate ignored the lateral energy, so with E_nn != 0 the hops
broke detailed balance with respect to the same lattice Hamiltonian used for desorption.
Each hop i -> j now carries the Metropolis factor min(1, exp(-beta dH)), with
dH = -E_nn (n_j - n_i) (n_j counted without i), the target is drawn with these weights,
and the local refresh includes the second shell, because the hop rate of a neighbor now
depends on the occupation around its target.
"""

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def get_neighbors(site, L):
    """
    Returns the 4 nearest neighbors (up, down, left, right) of a site
    on an LxL square lattice with periodic boundary conditions.
    """
    row = site // L
    col = site % L
    up = ((row - 1) % L) * L + col
    down = ((row + 1) % L) * L + col
    left = row * L + ((col - 1) % L)
    right = row * L + ((col + 1) % L)
    return (up, down, left, right)


def run_ads_des_diff_kmc(L=16, mu_ads=-1.0, E_b=1.0, E_nn=0.25, nu0=1.0e2,
                          nu_diff=1.0e3, E_diff=0.3, beta=1.0, n_steps=60000, seed=0, sample_every=50):
    """
    Runs the adsorption/desorption/diffusion KMC on an LxL lattice with
    local catalog updates, and returns the final physical time, the final
    occupation array, and the sampled coverage-vs-time history.
    """
    rng = np.random.default_rng(seed)
    M = L * L
    occ = np.zeros(M, dtype=int)
    neighbors = [get_neighbors(i, L) for i in range(M)]
    k_ads = np.zeros(M); k_des = np.zeros(M); k_diff = np.zeros(M)
    hop_rates = [[0.0, 0.0, 0.0, 0.0] for _ in range(M)]  # CORREGIDO (v6)

    def n_occ_neighbors(i):
        return sum(occ[nb] for nb in neighbors[i])

    def refresh_site(i):
        if occ[i] == 0:
            k_ads[i] = nu0 * np.exp(beta * mu_ads)
            k_des[i] = 0.0
            k_diff[i] = 0.0
            hop_rates[i] = [0.0, 0.0, 0.0, 0.0]
        else:
            k_ads[i] = 0.0
            n_i = n_occ_neighbors(i)
            k_des[i] = nu0 * np.exp(-beta * (E_b + n_i * E_nn))
            # CORREGIDO (v6): per-direction hop rates with the Metropolis factor
            hop_rates[i] = [nu_diff * np.exp(-beta * E_diff)
                            * min(1.0, np.exp(beta * E_nn * (n_occ_neighbors(nb) - 1 - n_i)))
                            if occ[nb] == 0 else 0.0 for nb in neighbors[i]]
            k_diff[i] = sum(hop_rates[i])

    for i in range(M):
        refresh_site(i)

    t = 0.0
    coverage_history = []  # (t, coverage) pairs to plot the approach to steady state
    for step in range(n_steps):
        R_ads, R_des, R_dif = k_ads.sum(), k_des.sum(), k_diff.sum()
        R_tot = R_ads + R_des + R_dif
        if R_tot <= 0.0:
            break
        dt = -np.log(1.0 - rng.random()) / R_tot   # CORREGIDO: 1 - u lies in (0, 1]; log(0) was possible
        t += dt
        u = rng.random() * R_tot
        if u < R_ads:
            idx = int(np.searchsorted(np.cumsum(k_ads), u))
            occ[idx] = 1
            touched = [idx] + list(neighbors[idx])
        elif u < R_ads + R_des:
            idx = int(np.searchsorted(np.cumsum(k_des), u - R_ads))
            occ[idx] = 0
            touched = [idx] + list(neighbors[idx])
        else:
            idx = int(np.searchsorted(np.cumsum(k_diff), u - R_ads - R_des))
            # CORREGIDO (v6): target drawn with the per-direction rates
            w = np.array(hop_rates[idx])
            target = neighbors[idx][rng.choice(4, p=w / w.sum())]
            occ[idx], occ[target] = 0, 1
            touched = [idx, target] + list(neighbors[idx]) + list(neighbors[target])
        # CORREGIDO (v6): second shell, since a neighbor's hop rate depends on its target's environment
        shell2 = set(touched) | {nb for s in touched for nb in neighbors[s]}
        for s in shell2:
            refresh_site(s)  # LOCAL update: only the affected sites
        if step % sample_every == 0:  # periodic sampling for the coverage-vs-time plot (sample_every added for check_s4.py)
            coverage_history.append((t, occ.sum() / M))
    return t, occ, coverage_history


def main():
    print("=== Adsorption, desorption and diffusion KMC (dynamic catalog, local updates) ===")

    L = 28
    n_steps = 90000
    common = dict(L=L, mu_ads=-1.0, E_b=1.0, nu0=1.0e2, nu_diff=1.0e3,
                  E_diff=0.3, beta=1.0, n_steps=n_steps)

    print("Running the cooperative case (E_nn = 0.25)...")
    t_coop, occ_coop, hist_coop = run_ads_des_diff_kmc(E_nn=0.25, seed=1, **common)

    print("Running the reference case without lateral interaction (E_nn = 0.0, Langmuir-like)...")
    t_ref, occ_ref, hist_ref = run_ads_des_diff_kmc(E_nn=0.0, seed=2, **common)

    t_coop_arr, cov_coop_arr = np.array(hist_coop).T
    t_ref_arr, cov_ref_arr = np.array(hist_ref).T

    # Steady-state coverage: average over the last 20% of the sampled trajectory
    n_tail_coop = max(1, len(cov_coop_arr) // 5)
    n_tail_ref = max(1, len(cov_ref_arr) // 5)
    theta_ss_coop = cov_coop_arr[-n_tail_coop:].mean()
    theta_ss_ref = cov_ref_arr[-n_tail_ref:].mean()

    print(f"Steady-state coverage, cooperative (E_nn=0.25):      {theta_ss_coop:.4f}")
    print(f"Steady-state coverage, reference (E_nn=0, Langmuir): {theta_ss_ref:.4f}")

    # Two-panel figure
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))

    ax = axes[0]
    ax.plot(t_coop_arr, cov_coop_arr, '-', color='tab:red',
            label=r'Cooperative ($E_{nn}=0.25$)')
    ax.plot(t_ref_arr, cov_ref_arr, '-', color='tab:blue',
            label=r'Reference without lateral interaction ($E_{nn}=0$)')
    ax.set_xlabel('Kinetic time $t$')
    ax.set_ylabel(r'Surface coverage $\theta$')
    ax.set_title('Approach to the steady-state coverage')
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax2 = axes[1]
    lattice_coop = occ_coop.reshape(L, L)
    im = ax2.imshow(lattice_coop, cmap='Reds', vmin=0, vmax=1, origin='lower')
    ax2.set_xlabel('Column')
    ax2.set_ylabel('Row')
    ax2.set_title(r'Final configuration ($E_{nn}=0.25$)' + '\ncooperative domains')
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04, label='Occupation')

    fig.tight_layout()

    out_dir = Path("../figuras")
    out_dir.mkdir(exist_ok=True)
    fig_path = out_dir / "fig_10_4_ads_des_diff.png"
    fig.savefig(fig_path, dpi=300)
    print(f"Figure saved to: {fig_path}")

    assert theta_ss_coop > theta_ss_ref, (
        "The cooperative steady-state coverage should exceed the reference coverage "
        "without lateral interaction (cooperative stabilization by lateral bonds)."
    )
    print("Check passed.")


if __name__ == "__main__":
    main()

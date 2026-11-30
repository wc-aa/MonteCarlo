"""
Toolbox of Section 13.3.10: gradual insertion into a two-dimensional fluid.

Eight Lennard-Jones disks in a periodic 5 x 5 box (density 0.32, k_B T = 1.2), equilibrated with
Metropolis moves. A ninth particle is inserted at a uniform random position either instantaneously
(conventional GCMC) or gradually (GCNCMC): its coupling lambda grows from 0 to 1 in T steps with the
soft-core potential of Equation (13.19) (alpha = 0.5), and after each step one Metropolis sweep of
all the particles is performed at the new lambda. Both acceptances include the grand canonical
factor z V/(N + 1) of Equation (13.17) with a declared activity z = 1. For 150 attempts per protocol
the script reports the acceptance, the median work, the fraction of attempts with W > 10, and the number of pair-energy
evaluations per attempt, for T = 5, 15, and 30. It also checks that the soft-core potential is the
Lennard-Jones potential at lambda = 1 and finite at r = 0 for lambda < 1. Only insertions from one
fixed configuration are attempted: the script measures the proposal, it is not a complete GCNCMC
chain. Draws Figure 13.9 (figures/fig_13_gcncmc_insertion). Usage: python toolbox_gcncmc_insertion.py
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


def pbc_dist(dx, dy, L):
    """Applies 2D periodic boundary conditions."""
    dx = dx - L * np.round(dx / L)
    dy = dy - L * np.round(dy / L)
    return dx, dy


def soft_core_potential(r2, lam, sigma=1.0, epsilon=1.0, alpha=0.5):
    """
    Soft-core Lennard-Jones potential:
    V(r, lambda) = 4 * epsilon * lambda * [ (sigma^6 / (r^6 + alpha*(1-lambda)))^2 - (sigma^6 / (r^6 + alpha*(1-lambda))) ]
    """
    if lam == 0.0:
        return 0.0
    r6 = r2**3
    den = r6 + alpha * (1.0 - lam)
    term = (sigma**6) / den
    return 4.0 * epsilon * lam * (term**2 - term)


def compute_interaction_energy(pos_new, pos_others, lam, L, alpha=0.5):
    """Computes the interaction energy of the new particle with the others."""
    E = 0.0
    for pos in pos_others:
        dx, dy = pbc_dist(pos_new[0] - pos[0], pos_new[1] - pos[1], L)
        r2 = dx*dx + dy*dy
        E += soft_core_potential(r2, lam, alpha=alpha)
    return E


def particle_energy(pos, i, L, lam_new, alpha=0.5):
    """Energy of particle i with all the others; pairs that involve the last particle use lam_new."""
    N = len(pos)
    E = 0.0
    for j in range(N):
        if j == i:
            continue
        dx, dy = pbc_dist(pos[i, 0] - pos[j, 0], pos[i, 1] - pos[j, 1], L)
        lam_ij = lam_new if (i == N - 1 or j == N - 1) else 1.0
        E += soft_core_potential(dx*dx + dy*dy, lam_ij, alpha=alpha if lam_ij < 1.0 else 0.0)
    return E


def metropolis_propagation(pos, L, lam_new, T=1.2, step=0.15, n_prop=5, alpha=0.5, rng=np.random):
    """
    Propagation at fixed lambda with single-particle Metropolis moves (n_prop sweeps).
    Each move satisfies detailed balance with respect to the intermediate Hamiltonian, which
    is what makes the NCMC acceptance exact. (The inherited version used overdamped Langevin
    steps with a cap on the displacement, which does not preserve that distribution.)
    """
    N = len(pos)
    for _ in range(n_prop):
        for i in range(N):
            old = pos[i].copy()
            e_old = particle_energy(pos, i, L, lam_new, alpha)
            pos[i] = (old + rng.uniform(-step, step, 2)) % L
            e_new = particle_energy(pos, i, L, lam_new, alpha)
            d_e = e_new - e_old
            if d_e > 0.0 and rng.random() >= np.exp(-d_e / T):
                pos[i] = old
    return pos


def gc_factor(activity, L, n_old):
    """Ideal grand canonical factor of an insertion, z V / (N + 1) (Equation 13.17 of the chapter)."""
    return activity * L * L / (n_old + 1)


def run_gcmc_insertion(pos_others, L, T=1.2, activity=1.0):
    """Conventional abrupt GCMC insertion attempt."""
    pos_new = np.random.rand(2) * L
    dE = compute_interaction_energy(pos_new, pos_others, 1.0, L, alpha=0.0)
    acc = min(1.0, gc_factor(activity, L, len(pos_others)) * np.exp(-dE / T))
    return np.random.rand() < acc, dE


def run_gcncmc_insertion(pos_others, L, n_steps=30, T=1.2, step=0.15, n_prop=1, alpha=0.5, activity=1.0):
    """Progressive GCNCMC insertion attempt: lambda perturbations alternated with Metropolis propagation."""
    pos_new = np.random.rand(2) * L
    pos_all = np.vstack([pos_others, pos_new])

    W = 0.0
    lambda_grid = np.linspace(0.0, 1.0, n_steps + 1)

    for i in range(n_steps):
        lam_curr = lambda_grid[i]
        lam_next = lambda_grid[i+1]

        # Perturbation (the last value lambda = 1 is the plain LJ potential, alpha has no effect)
        E_curr = compute_interaction_energy(pos_all[-1], pos_all[:-1], lam_curr, L, alpha=alpha)
        E_next = compute_interaction_energy(pos_all[-1], pos_all[:-1], lam_next, L, alpha=alpha)
        W += E_next - E_curr

        # Propagation at the new lambda
        pos_all = metropolis_propagation(pos_all, L, lam_next, T=T, step=step, n_prop=n_prop, alpha=alpha)

    acc = min(1.0, gc_factor(activity, L, len(pos_others)) * np.exp(-W / T))
    accepted = np.random.rand() < acc
    return accepted, W


def main():
    N, L, T, n_attempts, activity = 8, 5.0, 1.2, 150, 1.0
    np.random.seed(42)
    pos_others = np.random.rand(N, 2) * L
    pos_others = metropolis_propagation(pos_others, L, 1.0, T=T, step=0.15, n_prop=400, alpha=0.0)
    print(f"2D Lennard-Jones fluid: N = {N}, L = {L}, density {N / (L * L):.3f}, k_BT = {T}")
    print(f"Activity z = {activity}; z V/(N + 1) = {gc_factor(activity, L, N):.3f}")
    print(f"Soft-core check: U(r = 1.1, lambda = 1) - U_LJ(1.1) = "
          f"{soft_core_potential(1.21, 1.0) - 4 * (1.1 ** -12 - 1.1 ** -6):.1e}")
    print(f"  U(r = 0, lambda = 0.5) = {soft_core_potential(0.0, 0.5):.3f} (finite)")
    np.random.seed(7)
    acc = []; dE = []
    for _ in range(n_attempts):
        a, e = run_gcmc_insertion(pos_others, L, T, activity); acc.append(a); dE.append(e)
    rows = [("instantaneous", 0, np.mean(acc), N, np.array(dE))]
    print("protocol          acceptance  median W  fraction W > 10  pair evaluations")
    print(f"instantaneous     {np.mean(acc):10.3f}  {np.median(dE):8.2f}  {np.mean(np.array(dE) > 10):15.3f}  {N:16d}")
    for n_steps in (5, 15, 30):
        np.random.seed(100 + n_steps)
        acc = []; W = []
        for _ in range(n_attempts):
            a, w = run_gcncmc_insertion(pos_others.copy(), L, n_steps=n_steps, T=T, step=0.15, n_prop=1, activity=activity)
            acc.append(a); W.append(w)
        cost = n_steps * (2 * N + (N + 1) * 2 * N)
        rows.append((f"GCNCMC {n_steps}", n_steps, np.mean(acc), cost, np.array(W)))
        print(f"GCNCMC, {n_steps:2d} steps  {np.mean(acc):10.3f}  {np.median(W):8.2f}  {np.mean(np.array(W) > 10):15.3f}  {cost:16d}")
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    bins = np.linspace(-6, 30, 50)
    a.hist(np.clip(rows[0][4], -6, 30), bins=bins, density=True, histtype="step", lw=1.8, color=S.VERMILION,
           label=r"instantaneous, $\Delta U$")
    for r, col in zip(rows[1:], (S.ORANGE, S.GREEN, S.BLUE)):
        a.hist(np.clip(r[4], -6, 30), bins=bins, density=True, histtype="step", lw=1.8, color=col,
               label=f"GCNCMC, {r[1]} steps, $W$")
    a.set_xlabel(r"$\Delta U$ or $W$ ($\epsilon$, clipped at 30)"); a.set_ylabel("density")
    a.set_title("(a) insertion work"); a.legend(loc="upper right", fontsize=9.5)
    ns = [r[1] for r in rows]; ac = [r[2] for r in rows]
    b.plot(ns, ac, "o-", color=S.BLUE, mec="black", mew=0.5, lw=1.8)
    b.set_xlabel("perturbation steps (0 = instantaneous)"); b.set_ylabel("insertion acceptance")
    b.set_title(f"(b) acceptance, {n_attempts} attempts per point")
    fig.tight_layout()
    S.save(fig, "fig_13_gcncmc_insertion")


if __name__ == "__main__":
    main()

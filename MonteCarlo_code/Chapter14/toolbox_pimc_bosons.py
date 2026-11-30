"""
Toolbox of Section 14.4.7: two bosons and a permutation move.

Two noninteracting bosons in a common harmonic trap at beta = 8 with P = 16 beads each. Bead moves
alternate with a reconnection move that cuts the closing bonds of two separate rings of P beads and joins
them crosswise into one cycle of 2P beads, or splits the cycle back into two rings. The fraction of sweeps
in the exchange sector and the total energy from the virial identity are compared with the exact values
of the same discretized model, obtained from Gaussian integrals over the normal modes of rings of P and
2P beads. Draws Figure 14.15 (figures/fig_14_pimc_bosons). Usage: python toolbox_pimc_bosons.py
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


def potential_energy(x):
    """1D harmonic potential."""
    return 0.5 * x**2


def run_pimc_bosons(beta=8.0, num_beads=16, num_steps=8000, delta_local=0.5,
                     perm_attempts_per_step=1):
    """
    PIMC of 2 non-interacting bosons in a common harmonic trap, with local Metropolis moves
    and ring-permutation moves.

    The configuration is the array x[0..2M-1]; the current topology (separate or permuted) is
    tracked by the boolean `connected`, which decides which beads are linked (0..M-1 for
    particle A, M..2M-1 for particle B).
    """
    M = num_beads
    x = np.zeros(2 * M)  # first M beads: particle A; next M: particle B
    k_spring = M / beta
    potential_coef = beta / M

    connected = False  # False: two separate rings; True: one connected ring of 2M beads
    exchange_history = []
    energy_history = []
    sampled_positions = []

    def neighbors(idx, connected):
        """Indices (prev, next) of the neighbors of bead idx in the current topology."""
        if not connected:
            # Separate rings: A = [0, M-1], B = [M, 2M-1], each closed on itself
            if idx < M:
                return (idx - 1) % M, (idx + 1) % M
            else:
                return M + (idx - M - 1) % M, M + (idx - M + 1) % M
        else:
            # Connected ring: 0,1,...,M-1,M,...,2M-1,0 (a single cycle of length 2M)
            return (idx - 1) % (2 * M), (idx + 1) % (2 * M)

    for step in range(num_steps):
        # 1. Local bead-by-bead Metropolis moves
        for j in range(2 * M):
            j_prev, j_next = neighbors(j, connected)
            x_old = x[j]
            x_new = x_old + np.random.uniform(-delta_local, delta_local)

            s_spring_old = 0.5 * k_spring * ((x_old - x[j_prev])**2 + (x[j_next] - x_old)**2)
            s_spring_new = 0.5 * k_spring * ((x_new - x[j_prev])**2 + (x[j_next] - x_new)**2)
            s_pot_old = potential_coef * potential_energy(x_old)
            s_pot_new = potential_coef * potential_energy(x_new)

            delta_s = (s_spring_new + s_pot_new) - (s_spring_old + s_pot_old)
            if np.random.uniform(0, 1) < np.exp(-delta_s):
                x[j] = x_new

        # 2. Ring permutation (bosonic exchange)
        for _ in range(perm_attempts_per_step):
            # Current closing links: A(M-1)-A(0) and B(M-1)-B(0) if separate;
            # (M-1)-M and (2M-1)-0 if connected.
            if not connected:
                old_link_sq = (x[M - 1] - x[0])**2 + (x[2 * M - 1] - x[M])**2
                new_link_sq = (x[M - 1] - x[M])**2 + (x[2 * M - 1] - x[0])**2
            else:
                old_link_sq = (x[M - 1] - x[M])**2 + (x[2 * M - 1] - x[0])**2
                new_link_sq = (x[M - 1] - x[0])**2 + (x[2 * M - 1] - x[M])**2

            delta_s_swap = 0.5 * k_spring * (new_link_sq - old_link_sq)
            if np.random.uniform(0, 1) < np.exp(-delta_s_swap):
                connected = not connected

        exchange_history.append(1 if connected else 0)

        if step >= num_steps // 2:
            sampled_positions.extend(x)

    return np.array(exchange_history), np.array(sampled_positions)


def exact_discrete(beta, M):
    """
    CORREGIDO (v6): exact exchange probability and E = 2<x^2> of the discretized model. The action
    of a ring of n beads is a quadratic form with eigenvalues lambda_k = (M/beta) 4 sin^2(pi k/n)
    + beta/M, so Z_ring(n) is proportional to prod_k lambda_k^(-1/2) and <x^2> = (1/n) sum 1/lambda_k.
    The bosonic partition function is (Z_ring(M)^2 + Z_ring(2M)) / 2.
    """
    def modes(n):
        k = np.arange(n)
        return (M / beta) * 4.0 * np.sin(np.pi * k / n)**2 + beta / M
    lam1, lam2 = modes(M), modes(2 * M)
    log_z_sep = -np.sum(np.log(lam1))          # two rings of M beads
    log_z_perm = -0.5 * np.sum(np.log(lam2))   # one ring of 2M beads
    p_perm = 1.0 / (1.0 + np.exp(log_z_sep - log_z_perm))
    x2 = (1 - p_perm) * np.mean(1.0 / lam1) + p_perm * np.mean(1.0 / lam2)
    return p_perm, 2.0 * x2


def block_error(series, n_blocks=20):
    """CORREGIDO (v6): standard error from block averages of a correlated series."""
    blocks = np.array([b.mean() for b in np.array_split(np.asarray(series), n_blocks)])
    return blocks.std(ddof=1) / np.sqrt(n_blocks)


def main():
    np.random.seed(42)
    beta, P, sweeps = 8.0, 16, 20000
    exch, pos = run_pimc_bosons(beta=beta, num_beads=P, num_steps=sweeps)
    prod = np.asarray(exch[sweeps // 2:])
    p_ex, e_ex = exact_discrete(beta, P)
    x2 = (np.array(pos) ** 2).reshape(-1, 2 * P).mean(axis=1)
    print(f"Two noninteracting bosons in V(x) = x^2/2, beta = {beta}, P = {P}; {sweeps} sweeps")
    print(f"Fraction of sweeps in the exchange cycle: {prod.mean():.4f} +/- {block_error(prod):.4f}")
    print(f"  exact for P = {P}: {p_ex:.4f}")
    print(f"<x^2> per bead: {x2.mean():.5f}")
    print(f"Total energy, virial identity: {2 * x2.mean():.4f} +/- {2 * block_error(x2):.4f}")
    print(f"  exact for P = {P}: {e_ex:.5f}; continuum: 1.00034; ground state: 1")
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    run = np.cumsum(np.asarray(exch, float)) / np.arange(1, len(exch) + 1)
    a.plot(np.arange(len(exch)), run, color=S.BLUE, lw=1.4, label="running mean")
    a.axhline(p_ex, color=S.BLACK, ls="--", lw=1.4, label=f"exact, $P = {P}$")
    a.set_ylim(0.3, 0.7); a.set_xlabel("sweep"); a.set_ylabel("fraction in the exchange cycle")
    a.set_title("(a) permutation sector"); a.legend(loc="upper right", fontsize=10)
    edges = np.linspace(-3.5, 3.5, 57)
    h, _ = np.histogram(pos, bins=edges, density=True)
    c = 0.5 * (edges[1:] + edges[:-1]); xx = np.linspace(-3.5, 3.5, 300)
    b.plot(c, h, "o", color=S.BLUE, ms=4, mec="black", mew=0.4, label="beads of both bosons")
    b.plot(xx, np.exp(-xx ** 2) / np.sqrt(np.pi), color=S.BLACK, lw=1.6, label=r"$|\phi_0(x)|^2$")
    b.set_xlabel("$x$"); b.set_ylabel("probability density"); b.set_title("(b) one-body density")
    b.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    S.save(fig, "fig_14_pimc_bosons")


if __name__ == "__main__":
    main()

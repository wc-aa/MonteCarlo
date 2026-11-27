"""
Toolbox of Section 14.1.6: classical thermal contraction against quantum zero-point delocalization.

A particle in V(x) = x^2/2 (hbar = m = omega = 1). Classically, <x^2> = 1/beta and vanishes as the
temperature goes to zero; quantum mechanically, <x^2> = (1/2) coth(beta/2), which tends to the
zero-point value 1/2 of |phi_0(x)|^2 = pi^{-1/2} e^{-x^2}. The script samples the ring polymer of
P = 32 beads at beta = 6 with bead-by-bead Metropolis moves and a rigid shift of the whole ring
(100 000 sweeps, second half kept) and compares the bead variance, with a block error, with the
classical value, the exact value of the discretized ring, (1/P) sum_k 1/lambda_k, and the
continuum. Draws Figure 14.2 (figures/fig_14_zero_point). Usage: python toolbox_zero_point.py
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


def potential_energy(x):
    """1D harmonic potential."""
    return 0.5 * x**2


def run_pimc_simulation(beta=5.0, num_beads=32, num_steps=100000, delta_local=0.5, delta_global=1.0):
    r"""
    Runs the PIMC simulation of the ring polymer.
    Returns the sampled bead positions, some configurations, and the acceptance rates.
    """
    # Ring polymer initialized at the origin
    x = np.zeros(num_beads)
    
    # Spring parameters
    # K_spring = M / beta
    k_spring = num_beads / beta
    potential_coef = beta / num_beads
    
    sampled_positions = []
    trajectories = []
    
    accepted_local = 0
    accepted_global = 0
    
    for step in range(num_steps):
        # 1. Local moves (bead-by-bead Metropolis)
        for j in range(num_beads):
            # Propose a change of bead j
            x_old = x[j]
            x_new = x_old + np.random.uniform(-delta_local, delta_local)
            
            # Neighboring beads with periodic boundary conditions
            j_prev = (j - 1) % num_beads
            j_next = (j + 1) % num_beads
            
            # Change of the action S
            # S = \sum [ (M/(2*beta)) * (x_{j+1} - x_j)^2 + (beta/(2*M)) * x_j^2 ]
            # For bead j, the terms that change are:
            # S_spring = (M/(2*beta)) * [ (x_j - x_prev)^2 + (x_next - x_j)^2 ]
            # S_pot = (beta/(2*M)) * x_j^2
            
            s_spring_old = 0.5 * k_spring * ((x_old - x[j_prev])**2 + (x[j_next] - x_old)**2)
            s_spring_new = 0.5 * k_spring * ((x_new - x[j_prev])**2 + (x[j_next] - x_new)**2)
            
            s_pot_old = potential_coef * potential_energy(x_old)
            s_pot_new = potential_coef * potential_energy(x_new)
            
            delta_s = (s_spring_new + s_pot_new) - (s_spring_old + s_pot_old)
            
            if np.random.uniform(0, 1) < np.exp(-delta_s):
                x[j] = x_new
                accepted_local += 1
                
        # 2. Global move (rigid translation of the whole ring polymer)
        dx_global = np.random.uniform(-delta_global, delta_global)
        # The springs do not change in a rigid translation; only the external potential does
        s_pot_old_sum = potential_coef * np.sum(potential_energy(x))
        s_pot_new_sum = potential_coef * np.sum(potential_energy(x + dx_global))
        
        delta_s_global = s_pot_new_sum - s_pot_old_sum
        if np.random.uniform(0, 1) < np.exp(-delta_s_global):
            x = x + dx_global
            accepted_global += 1
            
        # Data stored in the production phase (second half of the run)
        if step >= num_steps // 2:
            sampled_positions.extend(x)
            # Keep a few representative ring configurations for the plot
            if step % (num_steps // 10) == 0:
                trajectories.append(x.copy())
                
    local_acc_rate = accepted_local / (num_steps * num_beads)
    global_acc_rate = accepted_global / num_steps
    
    return np.array(sampled_positions), trajectories, local_acc_rate, global_acc_rate


def main():
    np.random.seed(42)
    beta, num_beads, num_steps = 6.0, 32, 100000
    pos, rings, local_acc, global_acc = run_pimc_simulation(beta=beta, num_beads=num_beads, num_steps=num_steps)
    var = np.var(pos)
    blocks = np.array([b.mean() for b in np.array_split(np.asarray(pos) ** 2, 20)])
    err = blocks.std(ddof=1) / np.sqrt(len(blocks))
    lam = (num_beads / beta) * 4.0 * np.sin(np.pi * np.arange(num_beads) / num_beads) ** 2 + beta / num_beads
    var_ring = np.mean(1.0 / lam)
    print(f"Harmonic oscillator (hbar = m = omega = 1) at beta = {beta}; ring of P = {num_beads} beads")
    print(f"{num_steps} sweeps of bead moves plus a rigid shift; second half kept")
    print("Variance of x")
    print(f"  classical Boltzmann, 1/beta          {1 / beta:.6f}")
    print(f"  PIMC beads                           {var:.6f} +/- {err:.6f}")
    print(f"  exact for the ring of P = {num_beads}         {var_ring:.6f}")
    print(f"  continuum, (1/2) coth(beta/2)        {0.5 / np.tanh(beta / 2):.6f}")
    print(f"  ground state (T = 0)                 0.500000")
    print(f"Acceptance: bead moves {100 * local_acc:.2f}%, rigid shift {100 * global_acc:.2f}%")
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    bb = np.linspace(0.3, 12.0, 300)
    a.plot(bb, 1.0 / bb, color=S.VERMILION, lw=1.8, label=r"classical, $1/\beta$")
    a.plot(bb, 0.5 / np.tanh(bb / 2), color=S.BLUE, lw=1.8, label=r"quantum, $\frac{1}{2}\coth(\beta/2)$")
    a.axhline(0.5, color=S.GREY, ls=":", lw=1.4, label="zero-point value 1/2")
    a.errorbar([beta], [var], yerr=[err], fmt="o", color=S.BLACK, ms=6, capsize=3, label=f"PIMC, $P = {num_beads}$")
    a.set_ylim(0, 2.0); a.set_xlabel(r"inverse temperature $\beta$"); a.set_ylabel(r"$\langle x^2 \rangle$")
    a.set_title("(a) thermal contraction and zero-point plateau"); a.legend(loc="upper right", fontsize=10)
    edges = np.linspace(-3.0, 3.0, 61)
    h, _ = np.histogram(pos, bins=edges, density=True)
    c = 0.5 * (edges[1:] + edges[:-1])
    xx = np.linspace(-3.0, 3.0, 300)
    b.plot(c, h, "o", color=S.BLUE, ms=4, mec="black", mew=0.4, label="PIMC beads")
    b.plot(xx, np.exp(-xx ** 2) / np.sqrt(np.pi), color=S.BLACK, lw=1.8, label=r"$|\phi_0(x)|^2$")
    b.plot(xx, np.sqrt(beta / (2 * np.pi)) * np.exp(-beta * xx ** 2 / 2), color=S.VERMILION, lw=1.6, ls="--",
           label=r"classical, $\beta = 6$")
    b.set_xlabel("$x$"); b.set_ylabel("probability density"); b.set_title(r"(b) densities at $\beta = 6$")
    b.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    S.save(fig, "fig_14_zero_point")


if __name__ == "__main__":
    main()

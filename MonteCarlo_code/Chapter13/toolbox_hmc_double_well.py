"""
Toolbox of Section 13.4.8: Hybrid Monte Carlo in a double well.

A particle in V(x) = 0.25 (x^2 - 4)^2 at k_B T = 1 (unit mass). Each HMC proposal draws a Gaussian
momentum, integrates L velocity-Verlet steps of size dt, reverses the final momentum, and is
accepted with min(1, e^{-beta Delta H}), Equation (13.23). The main run (6000 proposals, L = 25,
dt = 0.06) records Delta H for every proposal, checks <e^{-beta Delta H}> = 1, counts basin changes,
and compares the histogram with quadrature. A scan over dt = 0.02-0.2 and L = 5, 25, 100 reports the
acceptance and the basin changes per 1000 force evaluations, the measure of efficiency that the
acceptance alone does not give. Draws Figure 13.11 (figures/fig_13_hmc_double_well).
Usage: python toolbox_hmc_double_well.py
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


def V(x):
    """Double-well potential with minima at x = -2 and x = 2."""
    return 0.25 * (x**2 - 4.0)**2


def F(x):
    """Conservative force: F(x) = -dV/dx = -x * (x^2 - 4)"""
    return -x * (x**2 - 4.0)


def velocity_verlet_step(x, p, dt, m=1.0):
    """Performs one symplectic velocity Verlet integration step."""
    # 1. Update p by half a step
    p_half = p + 0.5 * F(x) * dt
    # 2. Update x by a full step
    x_new = x + (p_half / m) * dt
    # 3. Update p by a full step with the new force
    p_new = p_half + 0.5 * F(x_new) * dt
    return x_new, p_new


def run_md_trajectory(x_start, p_start, dt, n_steps, m=1.0):
    """
    Integrates a molecular dynamics trajectory of n_steps.
    """
    x, p = x_start, p_start
    for _ in range(n_steps):
        x, p = velocity_verlet_step(x, p, dt, m)
    return x, p


def run_hmc(x_init, n_sweeps=5000, n_md_steps=20, dt_md=0.08, T=1.0, m=1.0):
    """
    Simulates the system with the Hybrid Monte Carlo (HMC) method.
    Returns the trajectory of positions, the energy change of every proposal, and the acceptance rate.
    """
    beta = 1.0 / T
    x_history = []
    dH_history = []
    accepted_count = 0
    
    x = x_init
    for sweep in range(n_sweeps):
        # 1. Sample the momentum from the Maxwell-Boltzmann distribution
        # p ~ N(0, m * k_B * T)
        p = np.random.normal(0.0, np.sqrt(m * T))
        
        # Initial total energy (Hamiltonian H_init)
        H_init = 0.5 * (p**2) / m + V(x)
        
        # 2. Proposal: integrate an MD (conservative) trajectory
        # HMC requires the integrator to be reversible and to preserve phase-space volume
        x_prop, p_prop = run_md_trajectory(x, p, dt_md, n_md_steps, m)
        
        # Reverse the final momentum (optional in practice, required in theory for reversibility)
        p_prop = -p_prop
        
        # Final total energy (Hamiltonian H_final)
        H_prop = 0.5 * (p_prop**2) / m + V(x_prop)
        
        # 3. Metropolis-Hastings acceptance criterion: acc = min(1, exp(-beta * dH))
        dH = H_prop - H_init
        # a diverged trajectory gives dH = nan, and min(1.0, nan) returns 1.0: reject it explicitly
        acc = min(1.0, np.exp(-beta * dH)) if np.isfinite(dH) else 0.0
        
        dH_history.append(dH)          # recorded for every proposal, accepted or not
        if np.random.rand() < acc:
            x = x_prop
            accepted_count += 1
            
        x_history.append(x)
        
    acc_rate = accepted_count / n_sweeps
    return np.array(x_history), np.array(dH_history), acc_rate


def main(seed=2026):
    np.random.seed(seed)
    T, n_sweeps, L, dt = 1.0, 6000, 25, 0.06
    x, dH, acc = run_hmc(-2.0, n_sweeps, L, dt, T)
    edges = np.linspace(-3.5, 3.5, 36)
    c = 0.5 * (edges[1:] + edges[:-1])
    h, _ = np.histogram(x, bins=edges, density=True)
    ref = np.exp(-V(c) / T); ref /= ref.sum() * (edges[1] - edges[0])
    print(f"Double well V(x) = 0.25 (x^2 - 4)^2, k_BT = 1")
    print(f"{n_sweeps} HMC proposals of L = {L} velocity-Verlet steps, dt = {dt}")
    print(f"Acceptance {acc:.3f}; <|dH|> = {np.mean(np.abs(dH)):.4f}; <exp(-beta dH)> = {np.mean(np.exp(-dH / T)):.4f} (exact 1)")
    print(f"Basin changes: {int(np.count_nonzero(np.diff(np.sign(x))))}; largest histogram error: "
          f"{np.max(np.abs(h - ref)):.4f}")
    print("Scan, 20 000 proposals each: acceptance, basin changes per 1000 force evals")
    print("    dt      L=5             L=25            L=100")
    grid = {}
    for d in (0.02, 0.06, 0.12, 0.2):
        line = f"   {d:.2f}"
        for l in (5, 25, 100):
            np.random.seed(int(1000 * d) + l)
            xs, _, a = run_hmc(-2.0, 20000, l, d, T)
            ch = np.count_nonzero(np.diff(np.sign(xs))) / (20000 * l) * 1000
            grid[(d, l)] = (a, ch)
            line += f"   {a:.3f}, {ch:6.2f} "
        print(line)
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    xx = np.linspace(-3.5, 3.5, 400)
    pr = np.exp(-V(xx) / T); pr /= np.trapezoid(pr, xx)
    a.plot(xx, pr, color=S.BLACK, lw=1.8, label="quadrature")
    a.plot(c, h, "o", color=S.BLUE, mec="black", mew=0.5, label="HMC")
    a.set_xlabel("$x$"); a.set_ylabel(r"$\pi(x)$"); a.set_title(r"(a) $L = 25$, $\Delta t = 0.06$")
    a.legend(loc="upper center", fontsize=10)
    for l, col, mk in ((5, S.VERMILION, "s"), (25, S.BLUE, "o"), (100, S.GREEN, "D")):
        ds = (0.02, 0.06, 0.12, 0.2)
        b.plot(ds, [grid[(d, l)][1] for d in ds], mk + "-", color=col, mec="black", mew=0.5, lw=1.8, label=f"$L = {l}$")
    b.set_xlabel(r"integration step $\Delta t$"); b.set_ylabel("basin changes per 1000 force evaluations")
    b.set_title("(b) mixing per unit cost"); b.legend(loc="upper left", fontsize=10)
    fig.tight_layout()
    S.save(fig, "fig_13_hmc_double_well")


if __name__ == "__main__":
    main()

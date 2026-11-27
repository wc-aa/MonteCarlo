"""
Toolbox of Section 13.2.7: the Jarzynski equality in a displaced harmonic trap.

Overdamped Langevin particle in the trap V(x, t) = 0.5 k [x - lambda(t)]^2, k = 1.5, k_B T = 1,
gamma = 1. The center is dragged from 0 to d = 3 at constant speed during tau = 1, 5, and 15; each of
the 1500 trajectories per tau starts from the equilibrium of the initial trap, propagates with the
exact Ornstein-Uhlenbeck update (time step 0.01), and accumulates the protocol work of
Equation (13.6). Because the trap is only translated, Delta F = 0. The script reports <W>, the
Jarzynski estimate (13.9) with a block error, and, for tau = 1, the mean and spread of the estimate
computed from small subsets of N trajectories. Draws Figure 13.4 (figures/fig_13_jarzynski_trap).
Usage: python toolbox_jarzynski_trap.py
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


def run_langevin_path(tau, d=3.0, k=1.0, T=1.0, gamma=1.0, dt=0.01):
    """
    Simulates a single overdamped Langevin trajectory.
    Returns the total work done on the particle.
    """
    n_steps = int(tau / dt)
    
    # Initialization in thermal equilibrium at lambda = 0
    # The Boltzmann distribution is p(x) ~ exp(-0.5 * k * x^2 / T)
    x = np.random.normal(0.0, np.sqrt(T / k))
    
    W = 0.0
    lam = 0.0
    d_lam = d / n_steps  # Increment of lambda per step
    
    for step in range(n_steps):
        # 1-2. Propagation step: exact Ornstein-Uhlenbeck update of overdamped Langevin
        #      dynamics in the harmonic trap centered at lam (exact for any dt, so it
        #      preserves the Boltzmann distribution of the trap; the inherited
        #      Euler-Maruyama step does so only up to O(dt))
        decay = np.exp(-k * dt / gamma)
        x = lam + (x - lam) * decay + np.random.normal(0.0, np.sqrt(T / k * (1.0 - decay**2)))
        
        # 3. Perturbation step (increase lambda and compute dW)
        lam_next = lam + d_lam
        # dW = V(x, lam_next) - V(x, lam) = 0.5 * k * [(x - lam_next)^2 - (x - lam)^2]
        # dW ≈ -k * (x - lam) * d_lam
        dW = 0.5 * k * ((x - lam_next)**2 - (x - lam)**2)
        W += dW
        lam = lam_next
        
    return W


def simulate_ensemble(tau, n_paths=2000, d=3.0, k=1.0, T=1.0, gamma=1.0, dt=0.01):
    """
    Simulates an ensemble of irreversible trajectories for a dragging time tau.
    """
    work_array = np.zeros(n_paths)
    for i in range(n_paths):
        work_array[i] = run_langevin_path(tau, d, k, T, gamma, dt)
    return work_array


def main(seed=2026):
    np.random.seed(seed)
    d, k, T, gamma, dt, n_paths = 3.0, 1.5, 1.0, 1.0, 0.01, 1500
    print("Trap k = 1.5 dragged by d = 3 at constant speed; Delta F = 0 exactly")
    print(f"{'tau':>6} | {'<W>':>8} | {'std(W)':>7} | {'-ln<exp(-W)>':>13} | block error")
    works = {}
    for tau in (1.0, 5.0, 15.0):
        W = simulate_ensemble(tau, n_paths, d, k, T, gamma, dt)
        works[tau] = W
        dfj = -np.log(np.mean(np.exp(-W / T)))
        blocks = [-np.log(np.mean(np.exp(-b / T))) for b in np.array_split(W, 10)]
        print(f"{tau:6.1f} | {W.mean():8.4f} | {W.std():7.4f} | {dfj:13.4f} | {np.std(blocks, ddof=1) / np.sqrt(10):.4f}")
    print("Estimator from small samples at tau = 1 (subsets of the 1500 works):")
    print("    N     mean of Delta F_J   std across subsets   subsets")
    W = works[1.0]
    rows = []
    for n in (5, 10, 30, 100, 300):
        est = np.array([-np.log(np.mean(np.exp(-s))) for s in W[: (len(W) // n) * n].reshape(-1, n)])
        rows.append((n, est.mean(), est.std(ddof=1)))
        print(f"{n:5d}     {est.mean():+.4f}            {est.std(ddof=1):.4f}           {len(est)}")
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    for tau, col in zip((1.0, 5.0, 15.0), (S.VERMILION, S.ORANGE, S.BLUE)):
        a.hist(works[tau], bins=40, density=True, histtype="stepfilled", alpha=0.35, color=col)
        a.hist(works[tau], bins=40, density=True, histtype="step", lw=1.8, color=col, label=fr"$\tau = {tau:.0f}$")
    a.axvline(0.0, color=S.BLACK, ls="--", lw=1.6, label=r"$\Delta F = 0$")
    a.set_xlabel("work $W/k_BT$"); a.set_ylabel("$P_F(W)$"); a.set_title("(a) work distributions")
    a.legend(loc="upper right", fontsize=10)
    r = np.array(rows)
    b.errorbar(r[:, 0], r[:, 1], yerr=r[:, 2], fmt="o-", color=S.VERMILION, mec="black", mew=0.5, capsize=0, lw=1.8,
               label=r"$\Delta F_J$, $\tau = 1$")
    b.axhline(0.0, color=S.BLACK, ls="--", lw=1.6)
    b.set_xscale("log"); b.set_xlabel("trajectories per estimate $N$"); b.set_ylabel(r"$\Delta F_J/k_BT$")
    b.set_title("(b) bias and spread for small $N$"); b.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    S.save(fig, "fig_13_jarzynski_trap")


if __name__ == "__main__":
    main()

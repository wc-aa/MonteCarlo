"""
Toolbox of Section 13.3.9: an instantaneous proposal versus an NCMC protocol.

A particle in the trap V0(x) = 0.5 k x^2 (k = 1, k_B T = 1) is proposed to switch to the displaced
trap V1(x) = 0.5 k (x - d)^2, d = 4, so that Delta F = 0. The instantaneous proposal is accepted with
min(1, e^{-beta Delta U}); the NCMC proposal changes lambda in T equal steps along
V(x, lambda) = (1 - lambda) V0 + lambda V1, each followed by four Metropolis moves at the new lambda
(which preserve the instantaneous distribution), and is accepted with min(1, e^{-beta W}),
Equation (13.15). For 3000 attempts started from equilibrium in V0 the script reports the acceptance,
the mean work, <e^{-beta W}> (which must be 1), the number of energy evaluations per attempt, and
the accepted proposals per 1000 evaluations, for T = 5, 10, 25, and 50. A control checks that one
perturbation step without propagation reproduces the instantaneous energy change. Draws
Figure 13.8 (figures/fig_13_ncmc_trap). Usage: python toolbox_ncmc_trap.py
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


def V(x, lam, k=1.0, d=4.0):
    """Linearly coupled potential: V(x, lambda) = (1-lambda)*V_0(x) + lambda*V_1(x)"""
    return 0.5 * k * ((1.0 - lam) * x**2 + lam * (x - d)**2)


def run_propagation(x, lam, k=1.0, d=4.0, T=1.0, step=0.8, n_prop=5, rng=np.random):
    """
    Propagates the particle at a fixed value of lambda with Metropolis moves.
    Each move satisfies detailed balance with respect to exp[-V(x, lambda)/T], which is
    the condition under which the NCMC acceptance min(1, exp(-W/T)) is exact.
    (The inherited version used unadjusted overdamped Langevin steps, Euler-Maruyama,
    which do not preserve that distribution exactly.)
    """
    for _ in range(n_prop):
        xt = x + rng.uniform(-step, step)
        if rng.random() < np.exp(-(V(xt, lam, k, d) - V(x, lam, k, d)) / T):
            x = xt
    return x


def standard_mc_move(x_init, k=1.0, d=4.0, T=1.0):
    """
    Simulates a standard (abrupt) MC attempt to change V_0 into V_1.
    Returns True if accepted, False otherwise, and the work/dE.
    """
    V_init = 0.5 * k * x_init**2
    V_final = 0.5 * k * (x_init - d)**2
    dE = V_final - V_init
    
    # Metropolis acceptance
    acc = min(1.0, np.exp(-dE / T))
    accepted = np.random.rand() < acc
    return accepted, dE


def ncmc_move(x_init, n_steps=20, k=1.0, d=4.0, T=1.0, step=0.8, n_prop=5):
    """
    Simulates an NCMC step alternating lambda perturbations and Metropolis propagation.
    Returns True if accepted, False otherwise, and the net work W.
    """
    x = x_init
    W = 0.0
    lambda_grid = np.linspace(0.0, 1.0, n_steps + 1)
    
    for i in range(n_steps):
        lam_curr = lambda_grid[i]
        lam_next = lambda_grid[i+1]
        
        # 1. Perturbation: dW = V(x, lambda_next) - V(x, lambda_curr)
        dW = V(x, lam_next, k, d) - V(x, lam_curr, k, d)
        W += dW
        
        # 2. Propagation: relax x at the new lambda
        x = run_propagation(x, lam_next, k, d, T, step, n_prop)
        
    # NCMC acceptance: min(1, exp(-beta * W))
    acc = min(1.0, np.exp(-W / T))
    accepted = np.random.rand() < acc
    return accepted, W


def main(seed=2026):
    np.random.seed(seed)
    k, d, T, n_attempts, n_prop, step = 1.0, 4.0, 1.0, 3000, 4, 0.8
    x0 = np.random.normal(0.0, np.sqrt(T / k), n_attempts)
    assert np.isclose(ncmc_move(0.7, 1, k, d, T, n_prop=0)[1], standard_mc_move(0.7, k, d, T)[1])
    print("Trap center moved 0 -> 4 (k = 1, k_BT = 1): Delta F = 0; 3000 attempts")
    print("Control: one step without propagation = instantaneous energy change")
    print("protocol          acceptance  <W>, <dE>  <exp(-W)>  evaluations  accepted/1000")
    res = []
    acc, de = zip(*[standard_mc_move(x, k, d, T) for x in x0])
    de = np.array(de)
    print(f"instantaneous     {np.mean(acc):10.4f}  {de.mean():9.3f}  {np.mean(np.exp(-de / T)):9.3f}  {1:11d}"
          f"  {1000 * np.mean(acc):13.1f}")
    res.append((0, np.mean(acc), 1, de))
    for n_steps in (5, 10, 25, 50):
        out = [ncmc_move(x, n_steps, k, d, T, step=step, n_prop=n_prop) for x in x0]
        a = np.mean([o[0] for o in out]); w = np.array([o[1] for o in out])
        cost = n_steps * (2 + 2 * n_prop)
        res.append((n_steps, a, cost, w))
        print(f"NCMC, {n_steps:2d} x {n_prop}      {a:10.4f}  {w.mean():9.3f}  {np.mean(np.exp(-w / T)):9.3f}  {cost:11d}"
              f"  {1000 * a / cost:13.1f}")
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    bins = np.linspace(-6, 16, 60)
    a.hist(res[0][3], bins=bins, density=True, histtype="step", lw=1.8, color=S.VERMILION, label=r"instantaneous, $\Delta U$")
    for (n, _, _, w), col in zip(res[2::2], (S.ORANGE, S.BLUE)):
        a.hist(w, bins=bins, density=True, histtype="step", lw=1.8, color=col, label=f"NCMC, {n} steps, $W$")
    a.axvline(0.0, color=S.BLACK, ls="--", lw=1.4)
    a.set_xlabel("energy change or work ($k_BT$)"); a.set_ylabel("density"); a.set_title("(a) what the acceptance sees")
    a.legend(loc="upper right", fontsize=10)
    ns = np.array([r[0] for r in res]); acc = np.array([r[1] for r in res]); cost = np.array([r[2] for r in res])
    b.plot(ns, acc, "o-", color=S.BLUE, mec="black", mew=0.5, lw=1.8, label="acceptance")
    b.set_xlabel("perturbation steps $T$ (0 = instantaneous)"); b.set_ylabel("acceptance", color=S.BLUE)
    b2 = b.twinx(); b2.plot(ns, 1000 * acc / cost, "s--", color=S.VERMILION, mec="black", mew=0.5, lw=1.6)
    b2.set_ylabel("accepted per 1000 evaluations", color=S.VERMILION); b2.grid(False)
    b2.spines["right"].set_visible(True)
    b.set_title("(b) acceptance and cost")
    fig.tight_layout()
    S.save(fig, "fig_13_ncmc_trap")


if __name__ == "__main__":
    main()

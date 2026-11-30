"""
Toolbox of Section 14.5.5: guided fixed-node DMC for two fermions.

Two noninteracting spinless fermions in a common harmonic trap; the exact ground state
Phi_0 ~ (x2 - x1) e^{-(x1^2 + x2^2)/2} has energy E_0 = 2 and node x1 = x2. The guided algorithm uses
Psi_T = (x2 - x1) e^{-alpha (x1^2 + x2^2)/2}, whose quantum drift diverges repulsively at the node, the
Metropolis-Hastings acceptance (14.24), and the rejection of any move that crosses the node. The script
checks the exact guide (alpha = 1), runs alpha = 0.85 at four time steps over tau = 40, and compares with
bare diffusion in which walkers that cross the node are removed, at three time steps over tau = 25.
Draws Figure 14.18 (figures/fig_14_fixed_node). Usage: python toolbox_fixed_node.py
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


EPS = 1e-12


def log_psi_trial(x1: np.ndarray, x2: np.ndarray, alpha: float) -> np.ndarray:
    """ln|Psi_T(x1, x2)| = ln|x2 - x1| - 0.5 * alpha * (x1^2 + x2^2)."""
    dx = np.maximum(np.abs(x2 - x1), EPS)
    return np.log(dx) - 0.5 * alpha * (x1**2 + x2**2)


def drift_two_fermions(x1: np.ndarray, x2: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    """
    Quantum drift velocity v_D = grad ln|Psi_T|:
      v1 = -alpha * x1 - 1 / (x2 - x1)
      v2 = -alpha * x2 + 1 / (x2 - x1)
    It diverges repulsively as x2 - x1 -> 0+, pushing the walkers away from the node.
    """
    dx = np.where(np.abs(x2 - x1) < EPS, EPS, x2 - x1)
    v1 = -alpha * x1 - 1.0 / dx
    v2 = -alpha * x2 + 1.0 / dx
    return v1, v2


def local_energy_two_fermions(x1: np.ndarray, x2: np.ndarray, alpha: float) -> np.ndarray:
    """
    Local energy E_L(x1, x2; alpha) = Psi_T^{-1} H Psi_T for
    Psi_T = (x2 - x1) exp(-alpha (x1^2 + x2^2) / 2) with H = -0.5(d1^2 + d2^2) + 0.5(x1^2 + x2^2).
    Exact analytic result:
      d1^2 Psi_T / Psi_T = alpha^2 x1^2 - alpha + 2 alpha x1 / (x2 - x1)
      d2^2 Psi_T / Psi_T = alpha^2 x2^2 - alpha - 2 alpha x2 / (x2 - x1)
      Sum = alpha^2 (x1^2 + x2^2) - 2 alpha - 2 alpha = alpha^2 (x1^2 + x2^2) - 4 alpha
      E_L = 2 alpha + 0.5 * (1 - alpha^2) * (x1^2 + x2^2).
    For alpha = 1.0 (exact eigenstate), E_L = 2.0 identically in the whole nodal pocket.
    """
    return 2.0 * alpha + 0.5 * (1.0 - alpha**2) * (x1**2 + x2**2)


def run_guided_fn_dmc(
    target_walkers: int = 800,
    num_steps: int = 1200,
    dtau: float = 0.02,
    feedback: float = 0.2,
    alpha: float = 1.0,
    seed: int = 2026,
) -> dict[str, float | int | np.ndarray]:
    """
    Importance-sampled fixed-node DMC with Metropolis-Hastings acceptance, confined to the
    nodal pocket x2 > x1.
    """
    rng = np.random.default_rng(seed)

    # Start in the nodal pocket x2 > x1
    x1 = rng.uniform(-1.5, -0.2, size=target_walkers)
    x2 = rng.uniform(0.2, 1.5, size=target_walkers)

    e_old = local_energy_two_fermions(x1, x2, alpha)
    e_ref = float(np.mean(e_old))
    sigma = np.sqrt(dtau)

    e_mix_history = np.empty(num_steps)
    e_ref_history = np.empty(num_steps)
    pop_history = np.empty(num_steps, dtype=int)
    acc_history = np.empty(num_steps)
    node_cross_attempts = 0

    for step in range(num_steps):
        n_cur = len(x1)
        e_old = local_energy_two_fermions(x1, x2, alpha)
        v1_old, v2_old = drift_two_fermions(x1, x2, alpha)

        x1_prop = x1 + v1_old * dtau + rng.normal(0.0, sigma, size=n_cur)
        x2_prop = x2 + v2_old * dtau + rng.normal(0.0, sigma, size=n_cur)

        # Fixed-node constraint: reject every proposal that crosses x2 <= x1
        same_pocket = (x2_prop - x1_prop) > 0.0
        node_cross_attempts += int(np.sum(~same_pocket))

        v1_prop, v2_prop = drift_two_fermions(
            np.where(same_pocket, x1_prop, x1),
            np.where(same_pocket, x2_prop, x2),
            alpha,
        )

        log_g_fwd = -((x1_prop - x1 - v1_old * dtau) ** 2 + (x2_prop - x2 - v2_old * dtau) ** 2) / (2.0 * dtau)
        log_g_rev = -((x1 - x1_prop - v1_prop * dtau) ** 2 + (x2 - x2_prop - v2_prop * dtau) ** 2) / (2.0 * dtau)
        log_psi2_ratio = 2.0 * (
            log_psi_trial(np.where(same_pocket, x1_prop, x1), np.where(same_pocket, x2_prop, x2), alpha)
            - log_psi_trial(x1, x2, alpha)
        )
        log_acc = log_psi2_ratio + (log_g_rev - log_g_fwd)
        p_acc = np.where(same_pocket, np.minimum(1.0, np.exp(np.clip(log_acc, -80.0, 80.0))), 0.0)
        accepted = rng.uniform(size=n_cur) < p_acc

        x1_new = np.where(accepted, x1_prop, x1)
        x2_new = np.where(accepted, x2_prop, x2)
        e_new = local_energy_two_fermions(x1_new, x2_new, alpha)

        acc_step = float(np.mean(accepted))
        acc_history[step] = acc_step
        dtau_eff = acc_step * dtau

        weights = np.exp(np.clip(-dtau_eff * (0.5 * (e_old + e_new) - e_ref), -20.0, 20.0))
        copies = np.floor(weights + rng.uniform(size=n_cur)).astype(int)
        if np.sum(copies) == 0:
            copies[rng.integers(0, n_cur)] = 1

        x1 = np.repeat(x1_new, np.maximum(copies, 0))
        x2 = np.repeat(x2_new, np.maximum(copies, 0))

        e_curr = local_energy_two_fermions(x1, x2, alpha)
        e_mix = float(np.mean(e_curr))
        n_next = len(x1)
        e_ref = e_mix - feedback * np.log(n_next / target_walkers) / max(dtau_eff, EPS)

        e_mix_history[step] = e_mix
        e_ref_history[step] = e_ref
        pop_history[step] = n_next

    prod = slice(num_steps // 4, num_steps)   # CORREGIDO (v6): first quarter discarded
    node_violations = int(np.sum((x2 - x1) <= 0.0))
    return {
        "e_mix_mean": float(np.mean(e_mix_history[prod])),
        "e_mix_se": block_error(e_mix_history[prod]),   # CORREGIDO (v6): block error
        "e_ref_mean": float(np.mean(e_ref_history[prod])),
        "pop_var": float(np.var(pop_history[prod])),
        "acc_mean": float(np.mean(acc_history[prod])),
        "node_violations": node_violations,
        "node_cross_attempts_per_step": float(node_cross_attempts / num_steps),
    }


def block_error(series, n_blocks: int = 20) -> float:
    """CORREGIDO (v6): standard error from block averages of a correlated series."""
    blocks = np.array([b.mean() for b in np.array_split(np.asarray(series), n_blocks)])
    return float(blocks.std(ddof=1) / np.sqrt(n_blocks))


def potential_energy(x1, x2):
    """External harmonic potential of the two (noninteracting) particles."""
    return 0.5 * (x1**2 + x2**2)


def run_fixed_node_dmc(target_walkers=1000, num_steps=2000, dtau=0.01, feedback=0.5):
    """
    Runs bare fixed-node DMC for two 1D fermions in a harmonic trap. Returns the history of
    the reference energy, the history of the population, the final positions (x1, x2), the
    number of nodal violations in the final population (must be 0), and the walkers killed
    at the node per step.
    """
    # Initialization: all walkers in the nodal pocket x2 > x1
    x1 = np.full(target_walkers, -0.5)
    x2 = np.full(target_walkers, 0.5)

    e_ref = np.mean(potential_energy(x1, x2))
    sigma = np.sqrt(dtau)

    e_ref_history = []
    pop_history = []
    killed_by_node_history = []

    for step in range(num_steps):
        sign_before = np.sign(x2 - x1)

        x1_new = x1 + np.random.normal(0.0, sigma, size=len(x1))
        x2_new = x2 + np.random.normal(0.0, sigma, size=len(x2))

        sign_after = np.sign(x2_new - x1_new)

        # Fixed-node constraint: kill the walkers that crossed the node x1 = x2
        node_crossed = sign_after != sign_before
        killed_by_node_history.append(int(np.sum(node_crossed)))

        survive_mask = ~node_crossed
        x1_s = x1_new[survive_mask]
        x2_s = x2_new[survive_mask]

        # Standard branching on the external potential
        v = potential_energy(x1_s, x2_s)
        weight = np.exp(-(v - e_ref) * dtau)
        copies = (weight + np.random.uniform(0.0, 1.0, size=len(weight))).astype(int)

        x1_new_pop = np.repeat(x1_s, np.maximum(copies, 0))
        x2_new_pop = np.repeat(x2_s, np.maximum(copies, 0))

        if len(x1_new_pop) == 0:
            print(f"Warning: population extinct at step {step}. Restarting...")
            x1_new_pop = np.full(target_walkers, -0.5)
            x2_new_pop = np.full(target_walkers, 0.5)

        x1, x2 = x1_new_pop, x2_new_pop

        current_pop = len(x1)
        avg_v = np.mean(potential_energy(x1, x2))
        e_ref = avg_v - feedback * np.log(current_pop / target_walkers) / dtau

        e_ref_history.append(e_ref)
        pop_history.append(current_pop)

    # Nodal violations in the final population (must be 0)
    final_sign = np.sign(x2 - x1)
    node_violations = int(np.sum(final_sign != 1.0))

    return (np.array(e_ref_history), np.array(pop_history), x1, x2,
            node_violations, np.array(killed_by_node_history))


def main():
    print("Two spinless fermions in V = (x1^2 + x2^2)/2; exact E_0 = 2, node x1 = x2")
    res = run_guided_fn_dmc(alpha=1.0, dtau=0.02, target_walkers=800, num_steps=1000)
    print(f"Guided, exact guide (alpha = 1): <E_L> = {res['e_mix_mean']:.6f}")
    print(f"  node violations {res['node_violations']}, acceptance {res['acc_mean']:.4f}")
    print("Guided, alpha = 0.85, 2000 walkers, tau = 40:")
    gd, ge, gs = [], [], []
    for idx, dt in enumerate((0.04, 0.02, 0.01, 0.005)):
        r = run_guided_fn_dmc(alpha=0.85, dtau=dt, target_walkers=2000, num_steps=int(round(40.0 / dt)), seed=2026 + idx)
        gd.append(dt); ge.append(r['e_mix_mean']); gs.append(r['e_mix_se'])
        print(f"  dtau = {dt:.3f}: E = {r['e_mix_mean']:.5f} +/- {r['e_mix_se']:.5f}, violations {r['node_violations']}")
    print("Bare diffusion with an absorbing node, no guide (1500 walkers, tau = 25):")
    np.random.seed(42)
    bd, be, bs, pos = [], [], [], None
    for dt in (0.01, 0.04, 0.0025):
        n = int(round(25.0 / dt))
        e_ref, pop, x1, x2, viol, killed = run_fixed_node_dmc(target_walkers=1500, num_steps=n, dtau=dt, feedback=0.2)
        prod = e_ref[n // 2:]
        blocks = np.array([b.mean() for b in np.array_split(prod, 20)])
        bd.append(dt); be.append(prod.mean()); bs.append(blocks.std(ddof=1) / np.sqrt(20))
        if pos is None:
            pos = (x2 - x1) / np.sqrt(2.0)
        print(f"  dtau = {dt:.4f}: E_T = {prod.mean():.4f} +/- {bs[-1]:.4f}; "
              f"walkers removed per step {np.mean(killed):.2f}")
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    a.errorbar(np.sqrt(gd), ge, yerr=gs, fmt="o", color=S.BLUE, mec="black", mew=0.5, capsize=3,
               label=r"guided, $\alpha = 0.85$")
    a.errorbar(np.sqrt(bd), be, yerr=bs, fmt="s", color=S.VERMILION, mec="black", mew=0.5, capsize=3,
               label="bare, absorbing node")
    a.axhline(2.0, color=S.BLACK, ls="--", lw=1.4, label="exact $E_0^F = 2$")
    a.set_xlabel(r"$\sqrt{\Delta\tau}$"); a.set_ylabel("fixed-node energy")
    a.set_title("(a) time-step bias"); a.legend(loc="lower left", fontsize=10)
    edges = np.linspace(0.0, 4.0, 21)
    h, _ = np.histogram(pos, bins=edges, density=True)
    c = 0.5 * (edges[1:] + edges[:-1]); uu = np.linspace(0, 4, 300)
    b.plot(c, h, "o", color=S.VERMILION, ms=4, mec="black", mew=0.4, label=r"bare walkers, $\Delta\tau = 0.01$")
    b.plot(uu, uu * np.exp(-uu ** 2 / 2), color=S.BLACK, lw=1.8, label=r"amplitude $\Phi_0$: $u\,e^{-u^2/2}$")
    b.set_xlabel(r"distance to the node, $u = (x_2 - x_1)/\sqrt{2}$"); b.set_ylabel("probability density")
    b.set_title("(b) population of the nodal pocket"); b.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    S.save(fig, "fig_14_fixed_node")


if __name__ == "__main__":
    main()

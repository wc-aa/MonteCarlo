"""
Toolbox of Section 14.3.6: bare DMC in a harmonic trap.

Diffusion Monte Carlo without a guiding function for V(x) = x^2/2 (E_0 = 1/2): each walker diffuses
freely with variance dtau, is replicated or removed with the weight e^{-dtau (V - E_ref)}, and E_ref is
adjusted by population control. With 2000 target walkers, dtau = 0.01, and 3000 steps (the second half
kept), the script reports the projected energy and the mixed estimator <V> with block errors, and checks
what the population samples: with a constant guide it is the amplitude phi_0(x) (variance 1), not the
quantum density |phi_0(x)|^2 (variance 1/2). Draws Figure 14.9 (figures/fig_14_dmc_bare).
Usage: python toolbox_dmc_bare.py
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


def potential_energy(x):
    """Potential of the 1D harmonic oscillator."""
    return 0.5 * x**2


def run_dmc_simulation(target_walkers=1000, num_steps=2000, dtau=0.01, feedback=0.5):
    """
    Runs the DMC simulation.
    Returns the history of the reference energy, the history of the population size,
    the positions accumulated in production, and the history of the mean potential energy.
    """
    # Walkers initialized at the origin
    walkers = np.zeros(target_walkers)
    e_ref = np.mean(potential_energy(walkers))

    e_ref_history = []
    pop_history = []
    accumulated_positions = []
    v_history = []

    # Diffusion width \sigma = \sqrt{\Delta \tau}
    sigma = np.sqrt(dtau)

    for step in range(num_steps):
        # 1. Diffusion (random displacement)
        walkers += np.random.normal(0, sigma, size=len(walkers))

        # 2. Branching (birth and death)
        new_walkers = []
        for w in walkers:
            v = potential_energy(w)
            # Branching weight
            weight = np.exp(-(v - e_ref) * dtau)
            # Number of copies (stochastic integer)
            copies = int(weight + np.random.uniform(0, 1))
            for _ in range(copies):
                new_walkers.append(w)

        # If the population becomes extinct (extreme case), restart
        if len(new_walkers) == 0:
            print(f"Warning: population extinct at step {step}. Restarting...")
            walkers = np.zeros(target_walkers)
            new_walkers = list(walkers)

        walkers = np.array(new_walkers)

        # 3. Population control and update of E_ref
        # E_ref = <V> - feedback * ln(N / N_target) / \Delta \tau
        current_pop = len(walkers)
        avg_v = np.mean(potential_energy(walkers))
        e_ref = avg_v - feedback * np.log(current_pop / target_walkers) / dtau

        e_ref_history.append(e_ref)
        pop_history.append(current_pop)
        v_history.append(avg_v)

        # Positions stored in the production phase (second half of the steps)
        if step >= num_steps // 2:
            accumulated_positions.extend(walkers)

    return np.array(e_ref_history), np.array(pop_history), np.array(accumulated_positions), np.array(v_history)


def block_error(series, n_blocks=20):
    """CORREGIDO (v6): standard error from block averages of a correlated series."""
    blocks = np.array([b.mean() for b in np.array_split(np.asarray(series), n_blocks)])
    return blocks.std(ddof=1) / np.sqrt(n_blocks)


def main():
    np.random.seed(42)
    target, n_steps, dtau, feedback = 2000, 3000, 0.01, 0.2
    e_ref, pop, x_final, v_hist = run_dmc_simulation(target_walkers=target, num_steps=n_steps, dtau=dtau,
                                                     feedback=feedback)
    prod = slice(n_steps // 2, None)
    print("Bare DMC, V(x) = x^2/2 (E_0 = 1/2); branching weight e^{-dtau (V - E_ref)}")
    print(f"{target} target walkers, dtau = {dtau}, {n_steps} steps, feedback {feedback}; second half kept")
    print(f"Projected energy E_T:  {np.mean(e_ref[prod]):.6f} +/- {block_error(e_ref[prod]):.6f}")
    print(f"Mixed estimator <V>:   {np.mean(v_hist[prod]):.6f} +/- {block_error(v_hist[prod]):.6f}")
    print(f"Variance of the walker positions: {np.var(x_final):.4f}")
    print("  (phi_0, the amplitude: 1.0000; |phi_0|^2, the quantum density: 0.5000)")
    print(f"Final population: {pop[-1]} (target {target})")
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    t = np.arange(n_steps) * dtau
    a.plot(t, e_ref, color=S.BLUE, lw=0.8, label=r"$E_{\mathrm{ref}}(\tau)$")
    a.axhline(0.5, color=S.BLACK, ls="--", lw=1.4, label=r"$E_0 = 1/2$")
    a.axvspan(t[n_steps // 2], t[-1], color=S.GREY, alpha=0.12)
    a.set_ylim(0.2, 0.8); a.set_xlabel(r"imaginary time $\tau$"); a.set_ylabel(r"$E_{\mathrm{ref}}$")
    a.set_title("(a) reference energy (production shaded)"); a.legend(loc="upper right", fontsize=10)
    edges = np.linspace(-4.0, 4.0, 61)
    h, _ = np.histogram(x_final, bins=edges, density=True)
    c = 0.5 * (edges[1:] + edges[:-1]); xx = np.linspace(-4, 4, 300)
    b.plot(c, h, "o", color=S.BLUE, ms=4, mec="black", mew=0.4, label="walkers")
    b.plot(xx, np.exp(-xx ** 2 / 2) / np.sqrt(2 * np.pi), color=S.BLACK, lw=1.8, label=r"$\phi_0(x)$, normalized")
    b.plot(xx, np.exp(-xx ** 2) / np.sqrt(np.pi), color=S.VERMILION, lw=1.6, ls="--", label=r"$|\phi_0(x)|^2$")
    b.set_xlabel("$x$"); b.set_ylabel("probability density"); b.set_title("(b) what the population samples")
    b.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    S.save(fig, "fig_14_dmc_bare")


if __name__ == "__main__":
    main()

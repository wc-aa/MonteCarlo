"""
Toolbox of Section 14.2.6: the harmonic oscillator as an exact test of VMC.

For H = -(1/2) d^2/dx^2 + x^2/2 and the Gaussian family Psi_T = e^{-alpha x^2}, Equation (14.9) gives
E_L(x) = alpha + (1/2 - 2 alpha^2) x^2, so that E_VMC(alpha) = alpha/2 + 1/(8 alpha) and
Var(E_L) = (1 - 4 alpha^2)^2/(32 alpha^2) are known exactly. The script (i) scans alpha from 0.1 to 1 with
Metropolis chains on |Psi_T|^2 and compares energy and variance with the exact moments, including the
zero-variance point alpha = 1/2, and (ii) optimizes alpha from 0.15 with the gradient estimator (14.15),
built from the logarithmic derivative O_alpha = -x^2. Draws Figure 14.5 (figures/fig_14_vmc_harmonic).
Usage: python toolbox_vmc_harmonic.py
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


def trial_wavefunction(x, alpha):
    """Evaluates the Gaussian trial wavefunction."""
    return np.exp(-alpha * x**2)


def local_energy(x, alpha):
    r"""
    Computes the local energy E_L(x) = (H \Psi) / \Psi.
    H = -0.5 * d^2/dx^2 + 0.5 * x^2
    d^2\Psi/dx^2 = (4 * alpha^2 * x^2 - 2 * alpha) * \Psi
    E_L(x) = alpha + (0.5 - 2 * alpha^2) * x^2
    """
    return alpha + (0.5 - 2.0 * alpha**2) * x**2


def run_vmc_simulation(alpha, num_steps=50000, delta=1.0, burn_in=5000):
    """
    Runs a VMC simulation for a given value of alpha.
    Returns the mean of the local energy, its variance, and the acceptance rate.
    """
    x = 0.0
    accepted = 0
    energies = []
    
    # Burn-in phase
    for _ in range(burn_in):
        x_new = x + np.random.uniform(-delta, delta)
        p_acc = np.exp(-2.0 * alpha * (x_new**2 - x**2))
        if np.random.random() < p_acc:
            x = x_new
            
    # Production phase
    for _ in range(num_steps):
        x_new = x + np.random.uniform(-delta, delta)
        p_acc = np.exp(-2.0 * alpha * (x_new**2 - x**2))
        if np.random.random() < p_acc:
            x = x_new
            accepted += 1
        energies.append(local_energy(x, alpha))
        
    energies = np.array(energies)
    mean_energy = np.mean(energies)
    var_energy = np.var(energies)
    acceptance_rate = accepted / num_steps
    
    return mean_energy, var_energy, acceptance_rate


def optimize_alpha(alphas, num_steps=20000):
    """Scans a range of alphas and computes the energy and the variance for each one."""
    results = []
    for alpha in alphas:
        mean_e, var_e, acc = run_vmc_simulation(alpha, num_steps=num_steps)
        results.append((mean_e, var_e, acc))
    return np.array(results)


def log_derivative(x, alpha):
    """O_alpha(x) = d(ln Psi)/dalpha = -x^2 for Psi = e^{-alpha x^2}."""
    return -x**2


def sample_and_estimate_gradient(alpha, num_steps=4000, delta=1.0, burn_in=1000):
    """
    Samples |Psi(x; alpha)|^2 with Metropolis and estimates the mean local energy and the
    gradient of the energy with respect to alpha through the logarithmic-derivative identity.
    """
    x = 0.0
    for _ in range(burn_in):
        x_new = x + np.random.uniform(-delta, delta)
        p_acc = np.exp(-2.0 * alpha * (x_new**2 - x**2))
        if np.random.random() < p_acc:
            x = x_new

    energies = np.empty(num_steps)
    scores = np.empty(num_steps)
    accepted = 0
    for i in range(num_steps):
        x_new = x + np.random.uniform(-delta, delta)
        p_acc = np.exp(-2.0 * alpha * (x_new**2 - x**2))
        if np.random.random() < p_acc:
            x = x_new
            accepted += 1
        energies[i] = local_energy(x, alpha)
        scores[i] = log_derivative(x, alpha)

    mean_e = np.mean(energies)
    mean_score = np.mean(scores)
    gradient = 2.0 * (np.mean(energies * scores) - mean_e * mean_score)
    acc_rate = accepted / num_steps
    return mean_e, gradient, acc_rate


def optimize_alpha_gradient_descent(alpha_init=0.15, lr=0.05, num_iterations=60,
                                     num_steps_per_iter=4000):
    """Runs gradient descent on alpha and returns the full history."""
    alpha = alpha_init
    alpha_history = [alpha]
    energy_history = []
    gradient_history = []

    for it in range(num_iterations):
        mean_e, gradient, acc_rate = sample_and_estimate_gradient(alpha, num_steps=num_steps_per_iter)
        energy_history.append(mean_e)
        gradient_history.append(gradient)

        alpha = alpha - lr * gradient
        alpha = np.clip(alpha, 0.01, 3.0)  # keep alpha physically reasonable
        alpha_history.append(alpha)

    return np.array(alpha_history), np.array(energy_history), np.array(gradient_history)


def main():
    np.random.seed(42)
    alphas = np.linspace(0.1, 1.0, 19)
    res = optimize_alpha(alphas, num_steps=40000)
    e_scan, v_scan = res[:, 0], res[:, 1]
    e05, v05, _ = run_vmc_simulation(0.5, num_steps=50000)
    print("Trial function exp(-alpha x^2) for H = -(1/2) d2/dx2 + x^2/2 (E_0 = 1/2)")
    print("Scan of alpha, 40 000 Metropolis steps per value:")
    print("  alpha    <E_L>     exact     Var(E_L)    exact")
    for i in (0, 3, 6, 8, 12, 18):
        al = alphas[i]
        print(f"  {al:.2f}  {e_scan[i]:8.5f}  {al / 2 + 1 / (8 * al):8.5f}  {v_scan[i]:9.5f}  "
              f"{(0.5 - 2 * al ** 2) ** 2 / (8 * al ** 2):9.5f}")
    print(f"Lowest energy of the scan at alpha = {alphas[np.argmin(e_scan)]:.3f}: {e_scan.min():.6f}")
    print(f"alpha = 0.5, 50 000 steps: <E_L> = {e05:.6f}, Var(E_L) = {v05:.3e}")
    np.random.seed(42)
    a_hist, e_hist, g_hist = optimize_alpha_gradient_descent(alpha_init=0.15, lr=0.04, num_iterations=60,
                                                             num_steps_per_iter=4000)
    print("Gradient descent with (14.15) from alpha = 0.15 (60 iterations, 4000 steps):")
    print(f"  final alpha {a_hist[-1]:.4f}; mean of the last 10: {np.mean(a_hist[-10:]):.4f}")
    print(f"  mean |gradient| of the last 10: {np.mean(np.abs(g_hist[-10:])):.4f}; final energy {e_hist[-1]:.4f}")
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    aa = np.linspace(0.1, 1.0, 200)
    a.plot(aa, aa / 2 + 1 / (8 * aa), color=S.BLUE, lw=1.6)
    a.plot(alphas, e_scan, "o", color=S.BLUE, mec="black", mew=0.5, label=r"$\langle E_L \rangle$")
    a.plot(aa, (0.5 - 2 * aa ** 2) ** 2 / (8 * aa ** 2), color=S.VERMILION, lw=1.6)
    a.plot(alphas, v_scan, "s", color=S.VERMILION, mec="black", mew=0.5, label=r"Var$(E_L)$")
    a.axvline(0.5, color=S.GREY, ls=":", lw=1.2)
    a.set_ylim(0, 1.6); a.set_xlabel(r"variational parameter $\alpha$"); a.set_ylabel("energy, variance")
    a.set_title("(a) scan; lines: exact moments"); a.legend(loc="upper right", fontsize=10)
    it = np.arange(len(a_hist))
    b.plot(it, a_hist, "o-", color=S.BLUE, ms=3, lw=1.4, label=r"$\alpha_k$")
    b.plot(np.arange(len(g_hist)), g_hist, "s-", color=S.VERMILION, ms=3, lw=1.2, label=r"$g_\alpha = dE/d\alpha$")
    b.axhline(0.5, color=S.GREY, ls=":", lw=1.2); b.axhline(0.0, color=S.BLACK, lw=0.8); b.set_ylim(-1.0, 0.7)
    b.set_xlabel("iteration"); b.set_ylabel(r"$\alpha_k$, $g_\alpha$"); b.set_title(r"(b) gradient descent ($g_\alpha = -5.9$ at $k = 0$)")
    b.legend(loc="center right", fontsize=10)
    fig.tight_layout()
    S.save(fig, "fig_14_vmc_harmonic")


if __name__ == "__main__":
    main()

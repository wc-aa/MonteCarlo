"""
Toolbox of Section 13.1.5: same equilibrium, different mixing.

Two Metropolis chains of 400 000 steps sample the Boltzmann density of the double well
V(x) = 0.25 (x^2 - 4)^2 at k_B T = 1. The first uses only local displacements (uniform, half-width
0.5); the second also proposes, with probability 0.05, the reversible collective move x' = -x + g,
g Gaussian with standard deviation 0.3, which is symmetric. Both histograms are compared with the
density obtained by quadrature, and the mixing is measured by the number of basin changes and by
the integrated autocorrelation time of sign(x), tau_int = 1 + 2 sum rho(t). Draws Figure 13.2
(figures/fig_13_double_well_mixing). Usage: python toolbox_double_well_mixing.py
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


def potential(x):
    return 0.25 * (x**2 - 4.0)**2


def normalized_boltzmann_grid(potential, beta, grid):
    """Reference density on a grid by quadrature (trapezoidal rule)."""
    w = np.exp(-beta * (potential(grid) - potential(grid).min()))
    return w / np.trapezoid(w, grid)


def local_kernel(x, rng, step=0.5):
    return x + rng.uniform(-step, step)


def mixed_kernel(x, rng, step=0.5, p_flip=0.05, sigma_flip=0.3):
    if rng.random() < p_flip:
        return -x + rng.normal(0.0, sigma_flip)      # symmetric collective proposal
    return x + rng.uniform(-step, step)


def run_chain(kernel, n_steps, seed=2026, beta=1.0, x0=-2.0):
    """Metropolis chain with a symmetric proposal kernel. Returns samples and acceptances."""
    rng = np.random.default_rng(seed)
    x, u = x0, potential(x0)
    samples = np.empty(n_steps); accepted = np.zeros(n_steps, dtype=bool)
    for i in range(n_steps):
        xt = kernel(x, rng); ut = potential(xt)
        if rng.random() < np.exp(-beta * (ut - u)):
            x, u = xt, ut; accepted[i] = True
        samples[i] = x
    return samples, accepted


def histogram_error(samples, reference, grid):
    """Largest absolute difference between the sampled density and the reference on the grid bins."""
    edges = np.concatenate(([grid[0] - 0.5 * (grid[1] - grid[0])], 0.5 * (grid[1:] + grid[:-1]),
                            [grid[-1] + 0.5 * (grid[1] - grid[0])]))
    hist, _ = np.histogram(samples, bins=edges, density=True)
    return float(np.max(np.abs(hist - reference)))


def integrated_autocorrelation(series, max_lag=20000):
    """tau_int = 1 + 2 sum_t rho(t), summed up to the first nonpositive rho (FFT estimate)."""
    s = np.asarray(series, dtype=float) - np.mean(series)
    n = s.size
    nfft = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(s, n=nfft)
    acf = np.fft.irfft(f * np.conj(f), n=nfft)[:n] / np.arange(n, 0, -1)
    rho = acf / acf[0]
    rho = rho[1:min(max_lag, n // 10)]
    stop = np.flatnonzero(rho <= 0.0)
    if stop.size:
        rho = rho[:stop[0]]
    return 1.0 + 2.0 * float(rho.sum())


def main():
    beta, n_steps = 1.0, 400_000
    grid = np.linspace(-3.6, 3.6, 73)
    reference = normalized_boltzmann_grid(potential, beta, grid)
    print("kernel  acceptance  hist. error  basin changes  tau_int(sign x)  N/tau_int")
    res = {}
    for name, kernel, seed in (("local", local_kernel, 2026), ("mixed", mixed_kernel, 2027)):
        samples, accepted = run_chain(kernel, n_steps, seed=seed, beta=beta)
        sign = np.sign(samples)
        changes = int(np.count_nonzero(np.diff(sign)))
        err = histogram_error(samples, reference, grid)
        tau = integrated_autocorrelation(sign)
        res[name] = samples
        print(f"{name:6s}  {accepted.mean():10.4f}  {err:11.4f}  {changes:13d}  {tau:15.1f}  {n_steps / tau:9.0f}")
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    xx = np.linspace(-3.6, 3.6, 400)
    a.plot(xx, normalized_boltzmann_grid(potential, beta, xx), color=S.BLACK, lw=1.8, label="quadrature")
    edges = np.linspace(-3.6, 3.6, 49)
    c = 0.5 * (edges[1:] + edges[:-1])
    for name, col, mk in (("local", S.VERMILION, "s"), ("mixed", S.BLUE, "o")):
        h, _ = np.histogram(res[name], bins=edges, density=True)
        a.plot(c, h, mk, color=col, mec="black", mew=0.5, ms=6, label=f"{name} kernel")
    a.set_xlabel("$x$"); a.set_ylabel(r"$\pi(x)$"); a.set_title("(a) sampled density")
    a.legend(loc="upper center", fontsize=10)
    t = np.arange(40000)
    b.plot(t, res["local"][:40000], color=S.VERMILION, lw=0.8, label="local displacements")
    b.plot(t, res["mixed"][:40000] + 0.0, color=S.BLUE, lw=0.6, alpha=0.7, label="local + collective moves")
    b.set_xlabel("step"); b.set_ylabel("$x$"); b.set_title("(b) first 40 000 steps")
    b.legend(loc="lower right", fontsize=10)
    fig.tight_layout()
    S.save(fig, "fig_13_double_well_mixing")


if __name__ == "__main__":
    main()

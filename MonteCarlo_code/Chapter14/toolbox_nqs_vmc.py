"""
Toolbox of Section 14.6.5: VMC training of a neural ansatz in pure NumPy.

The ansatz ln Psi(x) = -beta x^2 + sum_j v_j tanh(w_j x + b_j) + d, with four hidden units, for the 1D
harmonic oscillator. The function forward computes ln Psi and its first and second derivatives
analytically, so that the local energy (14.49) is exact; Metropolis samples |Psi|^2, and all parameters are
updated with the covariance estimator of the logarithmic derivatives, the same identity as (14.15).
Starting from an envelope that is too wide (beta = 0.15) and random hidden weights, the script reports the
envelope, the energy, and the size of the hidden component after 80 iterations.
Draws Figure 14.21 (figures/fig_14_nqs_vmc). Usage: python toolbox_nqs_vmc.py
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


def init_params(n_hidden=4, seed=0):
    """Initial network parameters: quadratic envelope + tanh hidden layer."""
    rng = np.random.default_rng(seed)
    params = {
        "beta": 0.15,                                   # initial quadratic envelope
        "v": rng.normal(0, 0.1, size=n_hidden),          # output weights
        "w": rng.normal(0, 0.5, size=n_hidden),          # input weights
        "b": rng.normal(0, 0.1, size=n_hidden),          # hidden biases
        "d": 0.0,                                        # output bias (global constant)
    }
    return params


def forward(x, params):
    """
    Evaluates ln Psi(x) = N(x) and the derivatives needed for the local energy,
    dN/dx and d2N/dx2, together with the hidden-layer values.
    """
    z = params["w"] * x + params["b"]           # (n_hidden,)
    t = np.tanh(z)
    sech2 = 1.0 - t**2

    N = -params["beta"] * x**2 + np.sum(params["v"] * t) + params["d"]
    dNdx = -2.0 * params["beta"] * x + np.sum(params["v"] * params["w"] * sech2)
    d2Ndx2 = -2.0 * params["beta"] + np.sum(-2.0 * params["v"] * params["w"]**2 * t * sech2)

    return N, dNdx, d2Ndx2, t, sech2


def local_energy(x, params):
    """E_L(x) = -0.5[(dN/dx)^2 + d2N/dx2] + 0.5 x^2 (1D harmonic oscillator)."""
    _, dNdx, d2Ndx2, _, _ = forward(x, params)
    return -0.5 * (dNdx**2 + d2Ndx2) + 0.5 * x**2


def param_score(x, params, t, sech2):
    """
    Logarithmic derivatives dN/dtheta of every parameter (score function), used in the
    logarithmic-derivative gradient estimator.
    """
    scores = {
        "beta": -x**2,
        "v": t.copy(),
        "w": params["v"] * sech2 * x,
        "b": params["v"] * sech2,
        "d": 1.0,
    }
    return scores


def sample_and_estimate_gradient(params, num_steps=3000, delta=1.0, burn_in=800):
    """Metropolis on |Psi_NN(x)|^2 and gradient of the energy with respect to theta."""
    x = 0.0
    N_old, _, _, _, _ = forward(x, params)

    for _ in range(burn_in):
        x_new = x + np.random.uniform(-delta, delta)
        N_new, _, _, _, _ = forward(x_new, params)
        if np.random.random() < np.exp(2.0 * (N_new - N_old)):
            x, N_old = x_new, N_new

    energies = np.empty(num_steps)
    score_accum = {k: [] for k in ("beta", "v", "w", "b", "d")}
    accepted = 0

    for i in range(num_steps):
        x_new = x + np.random.uniform(-delta, delta)
        N_new, _, _, _, _ = forward(x_new, params)
        if np.random.random() < np.exp(2.0 * (N_new - N_old)):
            x, N_old = x_new, N_new
            accepted += 1

        _, dNdx, d2Ndx2, t, sech2 = forward(x, params)
        e_local = -0.5 * (dNdx**2 + d2Ndx2) + 0.5 * x**2
        energies[i] = e_local

        scores = param_score(x, params, t, sech2)
        for k in score_accum:
            score_accum[k].append(scores[k])

    mean_e = np.mean(energies)
    gradients = {}
    for k in score_accum:
        s_arr = np.array(score_accum[k])
        mean_s = np.mean(s_arr, axis=0)
        mean_es = np.mean(energies[:, None] * s_arr, axis=0) if s_arr.ndim > 1 else np.mean(energies * s_arr)
        gradients[k] = 2.0 * (mean_es - mean_e * mean_s)

    acc_rate = accepted / num_steps
    return mean_e, gradients, acc_rate


def train(num_iterations=80, lr=0.02, n_hidden=4, seed=0):
    """Trains the network by gradient descent and returns the full history."""
    params = init_params(n_hidden=n_hidden, seed=seed)
    beta_history = [params["beta"]]
    energy_history = []
    hidden_norm_history = [np.sum(np.abs(params["v"]))]

    for it in range(num_iterations):
        mean_e, gradients, acc_rate = sample_and_estimate_gradient(params, num_steps=3000)
        energy_history.append(mean_e)

        params["beta"] = np.clip(params["beta"] - lr * gradients["beta"], 0.01, 3.0)
        params["v"] = params["v"] - lr * gradients["v"]
        params["w"] = params["w"] - lr * gradients["w"]
        params["b"] = params["b"] - lr * gradients["b"]
        params["d"] = params["d"] - lr * gradients["d"]

        beta_history.append(params["beta"])
        hidden_norm_history.append(np.sum(np.abs(params["v"])))

    return (np.array(beta_history), np.array(energy_history),
            np.array(hidden_norm_history), params)


def main():
    np.random.seed(42)
    b_hist, e_hist, v_hist, params = train(num_iterations=80, lr=0.02, n_hidden=4, seed=1)
    print("Neural ansatz ln Psi = -beta x^2 + sum_j v_j tanh(w_j x + b_j) + d, 4 hidden;")
    print("1D harmonic oscillator; 80 iterations of 3000 Metropolis steps; all parameters")
    print(f"Envelope beta: start 0.15, final {b_hist[-1]:.4f}, last 10 {np.mean(b_hist[-10:]):.4f} (exact 0.5)")
    print(f"Energy, mean of the last 10 iterations: {np.mean(e_hist[-10:]):.4f} (exact 0.5)")
    print(f"Norm of the hidden output weights sum|v_j|: initial {v_hist[0]:.4f}, last 10 {np.mean(v_hist[-10:]):.4f}")
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    it = np.arange(len(e_hist))
    a.plot(it, e_hist, color=S.BLUE, lw=1.4, label=r"$\langle E_L \rangle$")
    a.axhline(0.5, color=S.BLACK, ls="--", lw=1.2)
    a.set_xlabel("iteration"); a.set_ylabel(r"$\langle E_L \rangle$"); a.set_ylim(0.45, 1.0)
    a2 = a.twinx(); a2.grid(False)
    a2.plot(np.arange(len(b_hist)), b_hist, color=S.VERMILION, lw=1.4)
    a2.set_ylabel(r"envelope $\beta$", color=S.VERMILION); a2.set_ylim(0, 0.6)
    a.set_title(r"(a) energy (left) and envelope $\beta$ (right)")
    xx = np.linspace(-3, 3, 400)
    lp = np.array([forward(np.array([x]), params)[0] for x in xx]).ravel()
    p = np.exp(2 * (lp - lp.max())); p /= np.trapezoid(p, xx)
    b.plot(xx, p, color=S.BLUE, lw=2.2, label=r"$|\Psi_{\theta}(x)|^2$, trained")
    b.plot(xx, np.exp(-xx ** 2) / np.sqrt(np.pi), color=S.BLACK, lw=1.2, ls="--", label=r"$|\phi_0(x)|^2$")
    b.set_xlabel("$x$"); b.set_ylabel("probability density"); b.set_title("(b) trained density")
    b.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    S.save(fig, "fig_14_nqs_vmc")


if __name__ == "__main__":
    main()

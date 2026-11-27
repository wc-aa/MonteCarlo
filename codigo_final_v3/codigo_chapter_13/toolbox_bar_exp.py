"""
Toolbox of Section 13.5.9: Bennett acceptance ratio against the exponential average.

Two oscillators 0.5 k x^2 with k_A = 1 and k_B = 5 at k_B T = 1; the exact free-energy difference is
(1/2) ln 5 = 0.8047. Configurations of each state come from Metropolis chains, and the instantaneous
works W_F = U_B - U_A (from A) and W_R = U_A - U_B (from B) are evaluated. For each sample size the
experiment is repeated 24 times and the script reports the mean and the spread of three estimators:
the exponential average from A (Equation (13.9)), the exponential average from B, and BAR,
Equation (13.27), solved by bisection. Draws Figure 13.14 (figures/fig_13_bar_exp).
Usage: python toolbox_bar_exp.py
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


def metropolis_chain(k, n, T=1.0, step=1.5, n_burn=500, rng=None):
    """Metropolis chain in the potential 0.5 k x^2; returns n samples."""
    rng = rng or np.random.default_rng()
    beta = 1.0 / T
    x = 0.0
    for _ in range(n_burn):
        xt = x + rng.uniform(-step, step)
        if rng.random() < np.exp(-beta * 0.5 * k * (xt * xt - x * x)):
            x = xt
    out = np.empty(n)
    for i in range(n):
        xt = x + rng.uniform(-step, step)
        if rng.random() < np.exp(-beta * 0.5 * k * (xt * xt - x * x)):
            x = xt
        out[i] = x
    return out


def sample_works(k0, k1, n, T=1.0, rng=None):
    """Instantaneous switching works from Metropolis samples."""
    rng = rng or np.random.default_rng()
    xA = metropolis_chain(k0, n, T=T, rng=rng)
    xB = metropolis_chain(k1, n, T=T, rng=rng)
    Wf = 0.5 * (k1 - k0) * xA**2
    Wr = 0.5 * (k0 - k1) * xB**2
    return Wf, Wr


def exp_average(Wf, T=1.0):
    return -T * np.log(np.mean(np.exp(-Wf / T)))


def exp_average_reverse(Wr, T=1.0):
    """EXP in the reverse direction: <exp(-W_R/T)>_B = exp(+Delta F/T)."""
    return T * np.log(np.mean(np.exp(-Wr / T)))


def bar_free_energy(Wf, Wr, T=1.0):
    beta = 1.0 / T

    def g(dF):
        a = np.sum(1.0 / (1.0 + np.exp(beta * (Wf - dF))))
        b = np.sum(1.0 / (1.0 + np.exp(beta * (Wr + dF))))
        return a - b

    lo, hi = -50.0, 50.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        hi, lo = (mid, lo) if g(lo) * g(mid) <= 0.0 else (hi, mid)
    return 0.5 * (lo + hi)


def main():
    T, k0, k1 = 1.0, 1.0, 5.0
    exact = 0.5 * T * np.log(k1 / k0)
    print(f"Oscillators 0.5 k x^2, k_A = 1 -> k_B = 5, k_BT = 1; exact Delta F = {exact:.4f}")
    print("Metropolis samples; 24 replicas per size (mean +/- standard deviation)")
    sizes, n_rep = [50, 100, 300, 1000, 3000, 10000], 24
    rng = np.random.default_rng(1)
    res = {k: ([], []) for k in ("bar", "fwd", "rev")}
    print(f"{'N':>6}  {'BAR':>17}  {'EXP forward (A)':>17}  {'EXP reverse (B)':>17}")
    for n in sizes:
        b, f, r = [], [], []
        for _ in range(n_rep):
            wf, wr = sample_works(k0, k1, n, T, rng)
            b.append(bar_free_energy(wf, wr, T)); f.append(exp_average(wf, T)); r.append(exp_average_reverse(wr, T))
        for key, v in (("bar", b), ("fwd", f), ("rev", r)):
            res[key][0].append(np.mean(v)); res[key][1].append(np.std(v))
        print(f"{n:6d}  {np.mean(b):7.4f} +/- {np.std(b):6.4f}  {np.mean(f):7.4f} +/- {np.std(f):6.4f}  "
              f"{np.mean(r):7.4f} +/- {np.std(r):6.4f}")
    S.apply()
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.axhline(exact, color=S.BLACK, ls="--", lw=1.6, label=r"exact $\Delta F$")
    for key, lab, col, mk, sh in (("bar", "BAR", S.GREEN, "o", 1.0), ("fwd", "EXP forward (from the broad state)", S.BLUE, "s", 1.08),
                                  ("rev", "EXP reverse (from the narrow state)", S.VERMILION, "^", 1.16)):
        ax.errorbar(np.array(sizes) * sh, res[key][0], yerr=res[key][1], fmt=mk + "-", color=col, mec="black", mew=0.5,
                    lw=1.6, capsize=3, label=lab)
    ax.set_xscale("log"); ax.set_xlabel("samples per state $N$"); ax.set_ylabel(r"estimated $\Delta F$")
    ax.legend(loc="lower right", fontsize=10)
    fig.tight_layout()
    S.save(fig, "fig_13_bar_exp")


if __name__ == "__main__":
    main()

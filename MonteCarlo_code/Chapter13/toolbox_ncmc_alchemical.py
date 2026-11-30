"""
Toolbox of Section 13.5.10: an alchemical exchange with a known answer.

The potential of one particle changes from V_A(x) = (x+1)^4 - 2(x+1)^2 (minima at x = -2 and 0) to
its mirror image V_B(x) = (x-1)^4 - 2(x-1)^2 (minima at 0 and 2) through (1 - lambda) V_A + lambda V_B.
By symmetry Delta F = 0. Each NCMC path starts from an exact sample of state A, alternates work
increments with Metropolis moves at the current lambda, and accumulates W. Three protocols (5 x 1,
50 x 2 and 200 x 5 stages x moves) give <W>, the mean NCMC acceptance <min(1, e^{-W})>, and the
Jarzynski estimate with a ten-block error. A fourth line reproduces the error of an earlier version
of the script, in which the loop index overwrote the move width (log of Chapter 13, CORREGIDO).
Draws Figure 13.15 (figures/fig_13_alchemical). Usage: python toolbox_ncmc_alchemical.py
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


def V_ext(x, lam):
    """Mixed potential: (1 - lambda) V_A + lambda V_B, with V_A and V_B mirror images."""
    va = (x + 1.0) ** 4 - 2.0 * (x + 1.0) ** 2
    vb = (x - 1.0) ** 4 - 2.0 * (x - 1.0) ** 2
    return (1.0 - lam) * va + lam * vb


def sample_state_a(T=1.0):
    """Exact sample of exp(-V_A/T) by rejection on [-3.6, 1.6] (weight shifted by min V_A = -1)."""
    while True:
        x = np.random.uniform(-3.6, 1.6)
        if np.random.random() < np.exp(-(V_ext(x, 0.0) + 1.0) / T):
            return x


def run_ncmc_alchemical(n_steps=20, T=1.0, move=0.4, n_prop=2, shadowed=False):
    """One NCMC path from lambda = 0 to 1; returns the work W.

    Each of the n_steps stages raises lambda by 1/n_steps (work increment) and then applies n_prop
    Metropolis moves of width `move` at the new lambda. With shadowed=True the error of an earlier
    version is reproduced: the loop index overwrote the move width, so the width became 0, 1, 2, ...
    """
    beta = 1.0 / T
    x = sample_state_a(T)
    w, lam, d_lam = 0.0, 0.0, 1.0 / n_steps
    for k in range(n_steps):
        width = float(k) if shadowed else move
        w += V_ext(x, lam + d_lam) - V_ext(x, lam)
        lam += d_lam
        for _ in range(n_prop):
            xt = x + np.random.uniform(-width, width)
            if np.random.random() < np.exp(-beta * (V_ext(xt, lam) - V_ext(x, lam))):
                x = xt
    return w


def summarize(w, T=1.0):
    df = -T * np.log(np.mean(np.exp(-w / T)))
    blocks = [-T * np.log(np.mean(np.exp(-b / T))) for b in np.array_split(w, 10)]
    return df, np.std(blocks, ddof=1) / np.sqrt(10), float(np.mean(np.minimum(1.0, np.exp(-w / T))))


def main(seed=2026):
    np.random.seed(seed)
    T, n_paths = 1.0, 2000
    print("V_A(x) = (x+1)^4 - 2(x+1)^2 -> V_B(x) = (x-1)^4 - 2(x-1)^2, k_BT = 1")
    print("Delta F = 0 by symmetry")
    print(f"{n_paths} paths per protocol; Metropolis propagation of width 0.4 at each lambda")
    print("stages x moves                 <W>  acceptance  -ln<exp(-W)> +/- block error")
    works = {}
    for n_steps, n_prop, shadow in ((5, 1, False), (50, 2, False), (200, 5, False), (50, 2, True)):
        w = np.array([run_ncmc_alchemical(n_steps, T, 0.4, n_prop, shadow) for _ in range(n_paths)])
        works[(n_steps, n_prop, shadow)] = w
        df, err, acc = summarize(w, T)
        lab = f"{n_steps:3d} x {n_prop}" + (", loop index as width" if shadow else "")
        print(f"{lab:27s} {w.mean():7.4f}  {acc:10.4f}  {df:+12.4f} +/- {err:.4f}")
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    xx = np.linspace(-3.0, 3.0, 400)
    for lam, col in ((0.0, S.BLUE), (0.5, S.GREY), (1.0, S.VERMILION)):
        a.plot(xx, V_ext(xx, lam), color=col, lw=1.8, label=fr"$\lambda = {lam:.1f}$")
    a.set_ylim(-1.5, 4.0); a.set_xlabel("$x$"); a.set_ylabel(r"$V(x;\lambda)$")
    a.set_title("(a) mixed potential"); a.legend(loc="upper center", fontsize=10)
    edges = np.linspace(-2.0, 6.0, 41)
    for key, col, lab in (((5, 1, False), S.VERMILION, "5 x 1"), ((50, 2, False), S.ORANGE, "50 x 2"),
                          ((200, 5, False), S.BLUE, "200 x 5")):
        b.hist(works[key], bins=edges, weights=np.full(len(works[key]), 1.0 / (len(works[key]) * (edges[1] - edges[0]))),
               histtype="step", lw=1.8, color=col, label=lab)
    b.axvline(0.0, color=S.BLACK, ls="--", lw=1.2)
    b.set_xlabel("work $W$"); b.set_ylabel("probability density"); b.set_title(r"(b) work distributions ($W \leq 6$ shown)")
    b.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    S.save(fig, "fig_13_alchemical")


if __name__ == "__main__":
    main()

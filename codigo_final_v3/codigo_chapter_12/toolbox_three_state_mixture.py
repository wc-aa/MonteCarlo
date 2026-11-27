"""
Toolbox of Section 12.5.5: a mixture that can be enumerated.

M = 60 independent sites, each empty, occupied by A, or occupied by B, with weights 1, w_A, w_B,
Equation (12.70), and eta_A = beta(mu_A + eps_A) = 0.8, eta_B = -0.15. Two chains of 12 000 sweeps
(the first 2000 discarded) are compared with the exact probabilities (12.72):
  symmetric chain: the new state of the chosen site is drawn uniformly among {0, A, B}, including
    the current one, so q(i->j) = q(j->i) and the acceptance contains only the weight ratio;
  inherited chain: an empty site proposes A or B with probability 1/2, an occupied site proposes
    to empty with probability 1, and the acceptance omits the Hastings factor (12.74).
A third chain keeps the inherited proposal and includes the factor, so that the correction is
shown to work. Occupations are accumulated over all sites at the end of each sweep. Draws
Figure 12.10 (figures/fig_12_three_state). Usage: python toolbox_three_state_mixture.py
"""
from math import exp

import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


def exact_probabilities(eta_a, eta_b):
    w = np.array([1.0, exp(eta_a), exp(eta_b)])
    return w / w.sum()


def simulate(eta_a, eta_b, mode, n_sites=60, sweeps=12000, burn=2000, seed=125):
    rng = np.random.default_rng(seed)
    state = np.zeros(n_sites, np.int8)
    w = np.array([1.0, exp(eta_a), exp(eta_b)])
    counts = np.zeros(3)
    samples = 0
    for sweep in range(sweeps):
        for _ in range(n_sites):
            i = rng.integers(n_sites)
            old = int(state[i])
            if mode == "symmetric":
                new = int(rng.integers(3))
                ratio = w[new] / w[old]
            else:
                new = (1 if rng.random() < 0.5 else 2) if old == 0 else 0
                ratio = w[new] / w[old]
                if mode == "hastings":                # q(new->old)/q(old->new): 2 for 0->A,B; 1/2 for A,B->0
                    ratio *= 2.0 if old == 0 else 0.5
            if rng.random() < min(1.0, ratio):
                state[i] = new
        if sweep >= burn:
            counts += np.bincount(state, minlength=3)
            samples += n_sites
    return counts / samples


def main():
    eta_a, eta_b = 0.8, -0.15
    exact = exact_probabilities(eta_a, eta_b)
    res = {m: simulate(eta_a, eta_b, m) for m in ("symmetric", "inherited", "hastings")}
    print("                        empty     A        B      largest error")
    print(f"exact, Eq. (12.72)    {exact[0]:.4f}   {exact[1]:.4f}   {exact[2]:.4f}")
    for m, lab in (("symmetric", "symmetric proposal"), ("inherited", "inherited, no factor"),
                   ("hastings", "inherited + factor")):
        p = res[m]
        print(f"{lab:21s} {p[0]:.4f}   {p[1]:.4f}   {p[2]:.4f}    {np.max(np.abs(p - exact)):.4f}")
    w = np.array([1.0, exp(eta_a), exp(eta_b)])
    shifted = np.array([1.0, w[1] / 2, w[2] / 2]); shifted /= shifted.sum()
    print(f"Distribution with both activities divided by 2 (mu shifted by -k_BT ln 2): "
          f"{shifted[0]:.4f}   {shifted[1]:.4f}   {shifted[2]:.4f}")
    sel = lambda p: p[1] / p[2]
    print(f"Selectivity x_A/x_B: exact {sel(exact):.3f}; symmetric {sel(res['symmetric']):.3f}; inherited "
          f"{sel(res['inherited']):.3f}")

    S.apply()
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    x = np.arange(3)
    wdt = 0.2
    ax.bar(x - 1.5 * wdt, exact, wdt, color="white", edgecolor=S.BLACK, lw=1.4, label="exact")
    ax.bar(x - 0.5 * wdt, res["symmetric"], wdt, color=S.BLUE, label="symmetric proposal")
    ax.bar(x + 0.5 * wdt, res["hastings"], wdt, color=S.GREEN, label="inherited proposal + Hastings factor")
    ax.bar(x + 1.5 * wdt, res["inherited"], wdt, color=S.VERMILION, label="inherited proposal, no factor")
    ax.set_xticks(x, ["empty", "A", "B"])
    ax.set_ylabel("site probability")
    ax.set_ylim(0, 0.62)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left", fontsize=10)
    fig.tight_layout()
    S.save(fig, "fig_12_three_state")


if __name__ == "__main__":
    main()

"""Toolbox of Section 10.3.6: sensitivity of Arrhenius rates, detailed balance, and steady currents.

Three diagnostics of a rate catalog: (1) how much a barrier error changes a rate, (2) the
forward/reverse ratio fixed by detailed balance, and (3) a driven three-state cycle whose
stationary state carries a probability current, i.e. is stationary without being an
equilibrium state. Draws Figure 10.4.
"""
from math import exp
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Circle
import mcbook_style as S

KB_EV = 8.617333262e-5


def arrhenius(prefactor, barrier_ev, temperature):
    return prefactor * exp(-barrier_ev / (KB_EV * temperature))


def stationary_distribution(generator):
    """Returns pi such that pi Q = 0 and sum(pi) = 1."""
    a = generator.T.copy()
    a[-1, :] = 1.0
    b = np.zeros(len(generator))
    b[-1] = 1.0
    return np.linalg.solve(a, b)


def cycle_generator(clockwise, counter):
    return np.array([[-(clockwise + counter), clockwise, counter],
                     [counter, -(clockwise + counter), clockwise],
                     [clockwise, counter, -(clockwise + counter)]])


def cycle_current(clockwise, counter):
    q = cycle_generator(clockwise, counter)
    pi = stationary_distribution(q)
    return pi, pi[0] * q[0, 1] - pi[1] * q[1, 0]


def self_test():
    # equal rates: uniform distribution and zero current; reversing the bias reverses the current
    pi, j = cycle_current(1.0, 1.0)
    assert np.allclose(pi, 1 / 3) and abs(j) < 1e-12
    assert abs(cycle_current(4.0, 1.0)[1] + cycle_current(1.0, 4.0)[1]) < 1e-12


def plot(temperature=500.0):
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    x = np.linspace(0, 1, 400)
    EA, EB, ES = 0.0, 0.10, 0.80
    prof = np.where(x < 0.5, EA + (ES - EA) * np.sin(np.pi * x) ** 2, EB + (ES - EB) * np.sin(np.pi * x) ** 2)
    a.plot(x, prof, color=S.BLACK)
    a.annotate("", xy=(0.25, ES), xytext=(0.25, EA), arrowprops=dict(arrowstyle="<->", color=S.BLUE, lw=1.8))
    a.text(0.27, 0.38, r"$E_a^{A\to B}$", color=S.BLUE, fontsize=14)
    a.annotate("", xy=(0.75, ES), xytext=(0.75, EB), arrowprops=dict(arrowstyle="<->", color=S.VERMILION, lw=1.8))
    a.text(0.77, 0.45, r"$E_a^{B\to A}$", color=S.VERMILION, fontsize=14)
    a.text(0.02, -0.09, "A", fontsize=14)
    a.text(0.95, 0.02, "B", fontsize=14)
    ratio = arrhenius(1e13, ES - EA, temperature) / arrhenius(1e13, ES - EB, temperature)
    a.text(0.5, 0.92, r"$k_{AB}/k_{BA} = e^{-\beta(E_B - E_A)} = %.4f$" % ratio, ha="center", fontsize=12)
    a.set_xticks([])
    a.set_xlabel("reaction coordinate")
    a.set_ylabel("energy (eV)")
    a.set_ylim(-0.15, 1.02)
    a.set_title("(a)")
    b.set_xlim(-0.2, 2.4)
    b.set_ylim(-0.4, 1.0)
    b.set_aspect("equal")
    b.axis("off")
    b.set_title("(b)")

    def tri(ox, cw, ccw, label):
        pts = np.array([[0, 0], [0.9, 0], [0.45, 0.78]]) + [ox, 0]
        for p, lab in zip(pts, "123"):
            b.add_patch(Circle(p, 0.09, fc="white", ec=S.BLACK, lw=1.4))
            b.text(*p, lab, ha="center", va="center", fontsize=12)
        for i in range(3):
            p, q = pts[i], pts[(i + 1) % 3]
            d = (q - p) / np.linalg.norm(q - p)
            n = np.array([-d[1], d[0]])
            b.add_patch(FancyArrowPatch(p + 0.12 * d + 0.045 * n, q - 0.12 * d + 0.045 * n, arrowstyle="-|>",
                                        mutation_scale=12, color=S.VERMILION, lw=0.8 + 0.7 * cw))
            b.add_patch(FancyArrowPatch(q - 0.12 * d - 0.045 * n, p + 0.12 * d - 0.045 * n, arrowstyle="-|>",
                                        mutation_scale=12, color=S.BLUE, lw=0.8 + 0.7 * ccw))
        b.text(ox + 0.45, -0.25, label, ha="center", fontsize=12)
    tri(0.0, 1, 1, r"$k_+ = k_- = 1$:  $J = %.0f$" % abs(cycle_current(1.0, 1.0)[1]))
    tri(1.3, 4, 1, r"$k_+ = 4,\ k_- = 1$:  $J = %.0f$" % cycle_current(4.0, 1.0)[1])
    b.text(1.1, 0.95, r"vermilion: $1\to2\to3\to1$ ($k_+$);  blue: reverse ($k_-$)", ha="center", fontsize=11)
    fig.tight_layout()
    S.save(fig, "fig_10_rates_balance")


def main():
    self_test()
    temperature, prefactor, barrier = 500.0, 1.0e13, 0.80
    reference = arrhenius(prefactor, barrier, temperature)
    print("Sensitivity of an Arrhenius rate at 500 K (prefactor 1e13 s^-1, barrier 0.80 eV)")
    for delta in (-0.10, -0.05, 0.0, 0.05, 0.10):
        rate = arrhenius(prefactor, barrier + delta, temperature)
        print(f"deltaE = {delta:+.2f} eV   k/k_ref = {rate / reference:9.4g}")
    beta = 1.0 / (KB_EV * temperature)
    print(f"\nDetailed-balance ratio k_AB/k_BA for E_B - E_A = 0.10 eV: {exp(-beta * 0.10):.6f}")
    for cw, ccw in ((1.0, 1.0), (4.0, 1.0)):
        pi, j = cycle_current(cw, ccw)
        print(f"Cycle k+ = {cw:.0f}, k- = {ccw:.0f}: stationary distribution {np.round(pi, 6)}, current J = {j:.6f}")
    plot(temperature)


if __name__ == "__main__":
    main()

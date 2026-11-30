#!/usr/bin/env python3
"""
Toolbox (Section 4.2.7): 12-6 Lennard-Jones potential with a spherical cutoff and tail corrections.
Computes the potential energy of a set of particles within a cutoff radius r_c (r_c <= L/2,
minimum image) in two conventions that must not be mixed:
  - truncated potential u(r) for r < r_c; the analytical tail correction
    U_tail = (8/3) pi N rho epsilon sigma^3 [(1/3)(sigma/r_c)^9 - (sigma/r_c)^3]
    estimates the omitted r > r_c part, so U_truncated + U_tail approximates the full potential;
  - truncated and shifted potential u(r) - u(r_c), which defines a different model and is
    reported without tail correction.
(The original script added U_tail to the shifted energy, mixing the two conventions, and its
example placed particles at random with overlaps.)
"""

import math
import random


def lj_pair(r, epsilon=1.0, sigma=1.0):
    if r <= 0.0:
        return float('inf')
    sr6 = (sigma / r)**6
    sr12 = sr6 * sr6
    return 4.0 * epsilon * (sr12 - sr6)


def lj_tail_correction(N, V, r_c, epsilon=1.0, sigma=1.0):
    rho = N / V
    sr3 = (sigma / r_c)**3
    sr9 = sr3 * sr3 * sr3
    return (8.0 / 3.0) * math.pi * N * rho * epsilon * (sigma**3) * ((1.0 / 3.0) * sr9 - sr3)


def total_lj_energy(positions, L, r_c, epsilon=1.0, sigma=1.0):
    N = len(positions)
    if r_c > 0.5 * L:
        raise ValueError("The cutoff must not exceed L/2 (minimum-image convention)")
    r_c_sq = r_c * r_c
    u_rc = lj_pair(r_c, epsilon, sigma)

    energy_truncated = 0.0
    n_pairs = 0

    for i in range(N):
        p_i = positions[i]
        for j in range(i + 1, N):
            p_j = positions[j]
            dx = p_i[0] - p_j[0]
            dy = p_i[1] - p_j[1]
            dz = p_i[2] - p_j[2]

            dx -= L * round(dx / L)
            dy -= L * round(dy / L)
            dz -= L * round(dz / L)

            r_sq = dx*dx + dy*dy + dz*dz
            if r_sq < r_c_sq:
                energy_truncated += lj_pair(math.sqrt(r_sq), epsilon, sigma)
                n_pairs += 1

    V = L**3
    u_tail = lj_tail_correction(N, V, r_c, epsilon, sigma)
    return {
        "energy_truncated": energy_truncated,
        "energy_shifted": energy_truncated - n_pairs * u_rc,
        "u_tail": u_tail,
        "energy_full_estimate": energy_truncated + u_tail,
        "pairs_within_cutoff": n_pairs,
    }


def cubic_lattice(n, L):
    a = L / n
    return [[i * a, j * a, k * a] for i in range(n) for j in range(n) for k in range(n)]


def main():
    # 125 particles on a simple cubic lattice (spacing 1.1 sigma, no overlaps), L = 5.5 sigma, r_c = 2.5 sigma
    L, r_c = 5.5, 2.5
    pos = cubic_lattice(5, L)
    res = total_lj_energy(pos, L=L, r_c=r_c)
    print("Lennard-Jones energy with cutoff and tail correction:")
    print(f"  Truncated energy (r < r_c = {r_c:.2f} sigma) : {res['energy_truncated']:.4f} epsilon")
    print(f"  Analytical tail correction U_tail         : {res['u_tail']:.4f} epsilon")
    print(f"  Truncated + tail (full-potential estimate): {res['energy_full_estimate']:.4f} epsilon")
    print(f"  Truncated and shifted model (no tail)     : {res['energy_shifted']:.4f} epsilon")
    assert res["u_tail"] < 0.0, "The LJ tail correction must be attractive (negative)"
    # Check of the tail correction: enlarge the cutoff on a bigger replica of the same lattice;
    # truncated + tail must change much less than the truncated energy alone.
    big = total_lj_energy(cubic_lattice(10, 2 * L), L=2 * L, r_c=5.0)
    per = lambda r, n: r / n
    print(f"  Per particle, r_c = 2.5 / 5.0: truncated {per(res['energy_truncated'], 125):.4f} / {per(big['energy_truncated'], 1000):.4f}, "
          f"truncated + tail {per(res['energy_full_estimate'], 125):.4f} / {per(big['energy_full_estimate'], 1000):.4f}")
    print("LJ energy check completed.")
    plot_cutoff()


def plot_cutoff(n=10, a=1.1):
    """(a) Full, truncated, and truncated-and-shifted pair potentials for r_c = 2.5 sigma;
    (b) energy per particle of the lattice against r_c with the three conventions."""
    import matplotlib.pyplot as plt
    import mcbook_style as st
    L = n * a
    pos = cubic_lattice(n, L)
    rcs = [1.5 + 0.25 * k for k in range(15)]
    rows = [total_lj_energy(pos, L=L, r_c=rc) for rc in rcs]
    N = len(pos)
    tr = [r["energy_truncated"] / N for r in rows]
    tt = [r["energy_full_estimate"] / N for r in rows]
    sh = [r["energy_shifted"] / N for r in rows]
    print(f"  Lattice of {N} particles, r_c = 1.5-5.0: truncated {tr[0]:.3f} to {tr[-1]:.3f}, truncated + tail "
          f"{tt[0]:.3f} to {tt[-1]:.3f}, shifted {sh[0]:.3f} to {sh[-1]:.3f} (per particle)")
    st.apply()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.9))
    rc = 2.5
    rr = [0.95 + 0.005 * k for k in range(511)]
    ax1.plot(rr, [lj_pair(r) for r in rr], color=st.BLACK, lw=1.5, label="full potential")
    ax1.plot(rr, [lj_pair(r) if r < rc else 0.0 for r in rr], color=st.BLUE, ls="--", label="truncated")
    ax1.plot(rr, [lj_pair(r) - lj_pair(rc) if r < rc else 0.0 for r in rr], color=st.VERMILION, label="truncated and shifted")
    ax1.axvline(rc, color=st.GREY, ls=":", lw=1.2)
    ax1.set_ylim(-1.1, 0.4)
    ax1.set_xlabel(r"$r/\sigma$"); ax1.set_ylabel(r"$u(r)/\epsilon$")
    ax1.set_title(r"(a) pair potential, $r_c = 2.5\sigma$"); ax1.legend(loc="lower right", fontsize=10)
    ax2.plot(rcs, tr, "o-", color=st.BLUE, ms=5, label="truncated")
    ax2.plot(rcs, tt, "s-", color=st.GREEN, ms=5, label="truncated + tail")
    ax2.plot(rcs, sh, "^-", color=st.VERMILION, ms=5, label="truncated and shifted")
    ax2.set_xlabel(r"cutoff radius $r_c/\sigma$"); ax2.set_ylabel(r"$U/N\epsilon$")
    ax2.set_title("(b) energy per particle"); ax2.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    st.save(fig, "toolbox_lennard_jones_cutoff")


if __name__ == "__main__":
    main()

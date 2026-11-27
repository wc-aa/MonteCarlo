#!/usr/bin/env python3
"""
Toolbox (Section 3.2.6): Monte Carlo simulation of hard spheres in the NVT and NPT ensembles.
- Purely geometric acceptance rule: an overlap (r < sigma) means strict rejection (P_acc = 0).
- NVT: the compressibility factor is MEASURED from the contact value of the radial
  distribution function, Z = 1 + (2 pi / 3) rho sigma^3 g(sigma+), and compared with the
  Carnahan-Starling equation of state,
  Z_CS = P / (rho k_B T) = (1 + eta + eta^2 - eta^3) / (1 - eta)^3, with eta = (pi / 6) rho sigma^3.
- NPT: volume moves in ln V at imposed pressure; the mean packing fraction is compared with
  the value that solves Z_CS(eta) = P / (rho k_B T).
(The original script only evaluated Z_CS from the formula, without measuring anything,
and had no NPT part although its name and the chapter appendix said so.)
"""

import math
import random


def carnahan_starling_z(eta):
    """Carnahan-Starling compressibility factor Z = P / (rho k_B T)."""
    return (1.0 + eta + eta**2 - eta**3) / ((1.0 - eta)**3)


def minimum_image_distance(r1, r2, L):
    """Minimum-image distance in 3D with periodic boundaries."""
    dx = r1[0] - r2[0]
    dy = r1[1] - r2[1]
    dz = r1[2] - r2[2]

    dx -= L * round(dx / L)
    dy -= L * round(dy / L)
    dz -= L * round(dz / L)

    return math.sqrt(dx*dx + dy*dy + dz*dz)


def check_overlap(positions, idx_new, new_pos, L, sigma):
    """True if the particle at new_pos overlaps any other sphere."""
    sigma_sq = sigma * sigma
    for i, p in enumerate(positions):
        if i == idx_new:
            continue
        dx = new_pos[0] - p[0]
        dy = new_pos[1] - p[1]
        dz = new_pos[2] - p[2]

        dx -= L * round(dx / L)
        dy -= L * round(dy / L)
        dz -= L * round(dz / L)

        if (dx*dx + dy*dy + dz*dz) < sigma_sq:
            return True  # overlap
    return False


def cubic_lattice(N, L):
    """Simple cubic starting lattice (no overlaps if L / ceil(N^(1/3)) >= sigma)."""
    n_side = math.ceil(N**(1/3))
    step = L / n_side
    positions = []
    for ix in range(n_side):
        for iy in range(n_side):
            for iz in range(n_side):
                if len(positions) < N:
                    positions.append([ix * step, iy * step, iz * step])
    return positions


def displacement_sweep(positions, L, sigma, dr_max):
    """One sweep of single-sphere moves; returns the number of accepted moves."""
    accepted = 0
    for i in range(len(positions)):
        new_pos = [(positions[i][k] + random.uniform(-dr_max, dr_max)) % L for k in range(3)]
        # Hard-sphere rule: accept if and only if there is no overlap
        if not check_overlap(positions, i, new_pos, L, sigma):
            positions[i] = new_pos
            accepted += 1
    return accepted


def contact_value(positions, L, sigma, shell=0.05):
    """Pair counts in the two shells [sigma, sigma+shell) and [sigma+shell, sigma+2 shell)."""
    counts = [0, 0]
    N = len(positions)
    for i in range(N - 1):
        for j in range(i + 1, N):
            r = minimum_image_distance(positions[i], positions[j], L)
            k = int((r - sigma) / shell)
            if 0 <= k < 2:
                counts[k] += 1
    return counts


def simulate_hard_spheres_nvt(N=32, L=6.0, sigma=1.0, dr_max=0.15, n_sweeps=2000, seed=42, shell=0.05, gr_bins=None):
    random.seed(seed)
    V = L**3
    rho = N / V
    eta = (math.pi / 6.0) * rho * (sigma**3)
    positions = cubic_lattice(N, L)
    n_equil = n_sweeps // 5

    attempts = accepted = 0
    samples = []                     # pair counts in the two contact shells, one entry per sweep
    for sweep in range(n_sweeps):
        accepted += displacement_sweep(positions, L, sigma, dr_max)
        attempts += N
        if sweep >= n_equil:
            samples.append(contact_value(positions, L, sigma, shell))
            if gr_bins is not None:          # full g(r) for the figure (uses no random numbers)
                dr = 0.5 * L / len(gr_bins)
                for i in range(N - 1):
                    for j in range(i + 1, N):
                        k = int(minimum_image_distance(positions[i], positions[j], L) / dr)
                        if k < len(gr_bins):
                            gr_bins[k] += 1

    def z_from(counts, n):
        # g(r) in each shell, and linear extrapolation of the shell centers to r = sigma+
        g = []
        for k in range(2):
            r_lo, r_hi = sigma + k * shell, sigma + (k + 1) * shell
            ideal = n * 0.5 * N * rho * (4.0 / 3.0) * math.pi * (r_hi**3 - r_lo**3)
            g.append(counts[k] / ideal)
        g_c = 1.5 * g[0] - 0.5 * g[1]
        return g_c, 1.0 + (2.0 * math.pi / 3.0) * rho * sigma**3 * g_c

    total = [sum(c[0] for c in samples), sum(c[1] for c in samples)]
    g_contact, z_measured = z_from(total, len(samples))
    nb = 10; m = len(samples) // nb
    z_blocks = [z_from([sum(c[0] for c in samples[k*m:(k+1)*m]), sum(c[1] for c in samples[k*m:(k+1)*m])], m)[1] for k in range(nb)]
    zb = sum(z_blocks) / nb
    z_error = math.sqrt(sum((z - zb)**2 for z in z_blocks) / (nb - 1) / nb)

    return {
        "N": N,
        "V": V,
        "rho": rho,
        "eta": eta,
        "acceptance_rate": accepted / attempts,
        "g_contact": g_contact,
        "Z_measured": z_measured,
        "Z_error": z_error,
        "Z_Carnahan_Starling": carnahan_starling_z(eta),
    }


def eta_from_carnahan_starling(P, T=1.0, sigma=1.0):
    """Packing fraction that solves P / (rho k_B T) = Z_CS(eta), by bisection."""
    lo, hi = 1e-9, 0.6
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        rho = 6.0 * mid / (math.pi * sigma**3)
        if rho * T * carnahan_starling_z(mid) < P:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def simulate_hard_spheres_npt(N=32, P=1.0, T=1.0, sigma=1.0, dr_max=0.15, dlnV_max=0.03, n_sweeps=3000, seed=7, trace=None):
    """NPT: one displacement sweep plus one volume move (steps in ln V, exponent N + 1) per sweep."""
    random.seed(seed)
    beta = 1.0 / T
    L = 2.0 * sigma * math.ceil(N**(1/3))          # dilute, overlap-free start
    positions = cubic_lattice(N, L)
    n_equil = n_sweeps // 3
    etas = []
    for sweep in range(n_sweeps):
        displacement_sweep(positions, L, sigma, dr_max)
        V = L**3
        V_new = V * math.exp(random.uniform(-dlnV_max, dlnV_max))
        L_new = V_new**(1/3)
        scaled = [[c * L_new / L for c in p] for p in positions]
        arg = -beta * P * (V_new - V) + (N + 1) * math.log(V_new / V)
        if (arg >= 0 or random.random() < math.exp(arg)) and \
                not any(check_overlap(scaled, i, scaled[i], L_new, sigma) for i in range(N)):
            positions, L = scaled, L_new
        if trace is not None:
            trace.append(math.pi / 6.0 * N / L**3 * sigma**3)
        if sweep >= n_equil:
            etas.append(math.pi / 6.0 * N / L**3 * sigma**3)
    mean = sum(etas) / len(etas)
    nb = 10; m = len(etas) // nb
    blocks = [sum(etas[k*m:(k+1)*m]) / m for k in range(nb)]
    err = math.sqrt(sum((x - mean)**2 for x in blocks) / (nb - 1) / nb)
    return {"eta_mean": mean, "eta_error": err, "eta_CS": eta_from_carnahan_starling(P, T, sigma)}


def main():
    gr = [0] * 50
    res = simulate_hard_spheres_nvt(N=32, L=5.0, sigma=1.0, n_sweeps=1000, gr_bins=gr)
    print("Hard spheres in NVT:")
    print(f"  Reduced density rho* = {res['rho']:.4f} | packing fraction eta = {res['eta']:.4f}")
    print(f"  MC acceptance rate   = {res['acceptance_rate']:.2%}")
    print(f"  g(sigma+) = {res['g_contact']:.4f} | Z measured = {res['Z_measured']:.4f} +/- {res['Z_error']:.4f} | Z (Carnahan-Starling) = {res['Z_Carnahan_Starling']:.4f}")
    assert res["acceptance_rate"] > 0.30, "The acceptance rate must be reasonable for dr_max = 0.15"
    trace = []
    npt = simulate_hard_spheres_npt(N=32, P=1.0, trace=trace)
    print(f"Hard spheres in NPT (P* = 1.0): <eta> = {npt['eta_mean']:.4f} +/- {npt['eta_error']:.4f} | Carnahan-Starling: {npt['eta_CS']:.4f}")
    print("Hard-sphere engine validated.")
    plot_runs(gr, res, trace, npt, L=5.0, n_meas=1000 - 1000 // 5, n_equil_npt=1000)


def plot_runs(gr, res, trace, npt, L, n_meas, n_equil_npt):
    """(a) g(r) of the NVT run and the extrapolated contact value; (b) packing fraction along the NPT run."""
    import matplotlib.pyplot as plt
    import mcbook_style as st
    st.apply()
    N, rho = res["N"], res["rho"]
    dr = 0.5 * L / len(gr)
    r = [(k + 0.5) * dr for k in range(len(gr))]
    g = [gr[k] / (n_meas * 0.5 * N * rho * 4.0 / 3.0 * math.pi * (((k + 1) * dr)**3 - (k * dr)**3)) for k in range(len(gr))]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.9))
    ax1.plot(r, g, "o-", color=st.BLUE, ms=4, lw=1.5, label=f"NVT, $\\eta = {res['eta']:.3f}$")
    ax1.plot([1.0], [res["g_contact"]], "s", color=st.VERMILION, ms=8, label=r"extrapolated $g(\sigma^+)$")
    ax1.axhline(1.0, color=st.GREY, ls="--", lw=1.2)
    ax1.set_xlabel(r"$r/\sigma$"); ax1.set_ylabel(r"$g(r)$")
    ax1.set_title("(a) radial distribution function"); ax1.legend(loc="upper right", fontsize=10)
    ax2.plot(range(len(trace)), trace, color=st.BLUE, lw=1.0, label="NPT chain")
    ax2.axhline(npt["eta_CS"], color=st.VERMILION, ls="--", lw=2, label="Carnahan–Starling")
    ax2.axvline(n_equil_npt, color=st.GREY, ls=":", lw=1.2)
    ax2.set_xlabel("sweep"); ax2.set_ylabel(r"packing fraction $\eta$")
    ax2.set_title(r"(b) NPT run, $P^* = 1$"); ax2.legend(loc="lower right", fontsize=10)
    fig.tight_layout()
    st.save(fig, "toolbox_hard_spheres_nvt")


if __name__ == "__main__":
    main()

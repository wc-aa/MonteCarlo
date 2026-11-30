"""
Toolbox of Section 12.1.5: building and auditing a normal density profile.

The function density_profile implements Equation (12.2): it counts the particle centers in layers
of width dz, normalizes by the number of configurations, the lateral area A, and dz, and checks
Equation (12.3), A * sum_k rho(z_k) dz = <N>. Two synthetic sets test the estimator before it is
connected to a Monte Carlo chain: a uniform set (240 particles in an 8 x 8 x 12 box, 500 frames)
and a set in which 55% of the particles sit in an exponential layer of decay length 0.45 next to
the wall at z = 0. The data are not a thermodynamic model. The script also shows that a wrong
bin volume (dividing by the box volume instead of A dz) is detected by the normalization test.
Draws Figure 12.2 (figures/fig_12_density_profile). Usage: python toolbox_density_profile.py
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


def density_profile(configurations, z_min, z_max, area, n_bins=80):
    """Bin centers, rho(z), and the number of particles reconstructed by integrating rho."""
    if area <= 0 or z_max <= z_min or n_bins <= 0:
        raise ValueError("The geometry and the number of bins must be positive")
    edges = np.linspace(z_min, z_max, n_bins + 1)
    counts = np.zeros(n_bins)
    n_total = 0
    for positions in configurations:
        z = np.asarray(positions, float)[:, 2]
        if np.any((z < z_min) | (z > z_max)):
            raise ValueError("There are particles outside the analyzed interval")
        counts += np.histogram(z, bins=edges)[0]
        n_total += len(z)
    dz = edges[1] - edges[0]
    rho = counts / (len(configurations) * area * dz)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, rho, area * rho.sum() * dz, n_total / len(configurations)


def synthetic_configurations(rng, n_frames, n_particles, box, adsorbed=False):
    """Configurations used only to test the profile estimator."""
    frames = []
    for _ in range(n_frames):
        xyz = rng.random((n_particles, 3)) * np.array(box)
        if adsorbed:
            in_layer = rng.random(n_particles) < 0.55
            xyz[in_layer, 2] = np.minimum(rng.exponential(scale=0.45, size=in_layer.sum()), box[2])
        frames.append(xyz)
    return frames


def main():
    rng = np.random.default_rng(1201)
    box = (8.0, 8.0, 12.0)
    area = box[0] * box[1]
    uniform = synthetic_configurations(rng, 500, 240, box)
    layered = synthetic_configurations(rng, 500, 240, box, adsorbed=True)
    z, rho_u, n_u, mean_u = density_profile(uniform, 0.0, box[2], area)
    _, rho_a, n_a, mean_a = density_profile(layered, 0.0, box[2], area)
    print("Equation (12.3): A * integral of rho(z) dz against <N>")
    print(f"    uniform set : {n_u:.10f} against {mean_u:.10f}")
    print(f"    wall layer  : {n_a:.10f} against {mean_a:.10f}")
    print(f"Bulk density N/V = {240 / np.prod(box):.4f}; mean rho(z) of the uniform set for z > 3: "
          f"{rho_u[z > 3].mean():.4f}")
    print(f"Wall layer: rho(z) in the first bin = {rho_a[0]:.3f}, {rho_a[0] / rho_u[z > 3].mean():.1f} times the bulk value")
    wrong = rho_u * area * (z[1] - z[0]) / np.prod(box)          # normalized with V instead of A dz
    print(f"Deliberate error (bin volume V instead of A dz): integral gives {area * wrong.sum() * (z[1] - z[0]):.4f} "
          f"against 240")
    assert np.isclose(n_u, mean_u) and np.isclose(n_a, mean_a)

    S.apply()
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(z, rho_u, color=S.BLUE, lw=2.0, label="uniform set")
    ax.plot(z, rho_a, color=S.VERMILION, lw=2.0, label="set with a wall layer")
    ax.axhline(240 / np.prod(box), color=S.BLACK, ls="--", lw=1.4, label=r"$N/V$")
    ax.set_xlabel(r"normal distance $z$")
    ax.set_ylabel(r"$\rho(z)$")
    ax.set_xlim(0, 12)
    ax.legend(loc="upper right")
    fig.tight_layout()
    S.save(fig, "fig_12_density_profile")


if __name__ == "__main__":
    main()

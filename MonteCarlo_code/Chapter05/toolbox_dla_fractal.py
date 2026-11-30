#!/usr/bin/env python3
"""
Toolbox (Section 5.5.6): Diffusion-limited aggregation (DLA) in 2D WITHOUT periodic boundaries
(open boundaries): a system in which PBC would destroy the fractal structure being
measured, because the branches of the aggregate would collide with their own images.
"""
import numpy as np


def generate_dla_cluster(n_particles, step_size=1.0):
    """
    Grows a 2D DLA fractal aggregate with open boundaries (no PBC).

    n_particles : total number of particles to aggregate
    step_size   : step length of the random walker
    Returns coords (array (N, 2)) and rg_history (radius of gyration versus N).
    """
    coords = [np.array([0.0, 0.0])]  # seed at the origin
    max_radius = 0.0

    particle_radius = 0.5 * step_size
    collision_dist_sq = (2 * particle_radius) ** 2

    rg_history = []

    for i in range(1, n_particles):
        # 1. Launch a walker on a circle
        launch_radius = max_radius + 10.0 * step_size
        kill_radius = launch_radius * 2.0  # restart if it wanders too far

        theta = np.random.uniform(0, 2 * np.pi)
        walker = np.array([launch_radius * np.cos(theta),
                           launch_radius * np.sin(theta)])

        while True:
            # 2. Off-lattice, isotropic Brownian random walk
            angle = np.random.uniform(0, 2 * np.pi)
            step = np.array([np.cos(angle), np.sin(angle)]) * step_size
            walker = walker + step

            dist_from_origin = np.linalg.norm(walker)

            # Restart condition (walker too far away)
            if dist_from_origin > kill_radius:
                theta = np.random.uniform(0, 2 * np.pi)
                walker = np.array([launch_radius * np.cos(theta),
                                   launch_radius * np.sin(theta)])
                continue

            # 3. Collision detection (only near the cluster)
            if dist_from_origin < max_radius + 2.0 * step_size:
                # Brute force for clarity: O(N) per step
                dist_sq = np.sum((np.array(coords) - walker) ** 2, axis=1)
                if np.any(dist_sq < collision_dist_sq):
                    coords.append(walker.copy())
                    if dist_from_origin > max_radius:
                        max_radius = dist_from_origin
                    break

        # Running radius of gyration: Rg^2 = (1/N) sum (r_i - r_cm)^2
        arr_coords = np.array(coords)
        com = np.mean(arr_coords, axis=0)
        sq_dists = np.sum((arr_coords - com) ** 2, axis=1)
        rg = np.sqrt(np.mean(sq_dists))
        rg_history.append(rg)

    return np.array(coords), rg_history


def main():
    np.random.seed(0)
    N_part = 200

    cluster, rg_data = generate_dla_cluster(N_part)

    # Fractal dimension: N ~ Rg^D_f  =>  log N ~ D_f log Rg
    N_values = np.arange(2, N_part + 1)   # rg_data[k] is the radius of gyration of the first k + 2 particles
                                          # (the original arange(1, N_part) was shifted by one particle)
    log_N = np.log(N_values)
    log_Rg = np.log(np.array(rg_data))

    # Linear fit over the last 50% of the data (asymptotic regime)
    cut = N_part // 2
    slope, intercept = np.polyfit(log_Rg[cut:], log_N[cut:], 1)

    print(f"Particles: {len(cluster)}")
    print(f"Estimated fractal dimension D_f: {slope:.4f}")
    print("Note: 2D DLA has D_f ~ 1.71")
    plot_cluster(cluster, N_values, np.array(rg_data), slope, intercept, cut)


def plot_cluster(cluster, N_values, rg, slope, intercept, cut):
    """(a) The aggregate, colored by arrival order; (b) ln N against ln R_g with the fit of the second half."""
    import matplotlib.pyplot as plt
    import mcbook_style as st
    st.apply()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.4))
    sc = ax1.scatter(cluster[:, 0], cluster[:, 1], c=np.arange(len(cluster)), cmap="viridis", s=34, edgecolors="none")
    ax1.plot([0], [0], "s", color=st.VERMILION, ms=7, label="seed")
    ax1.set_aspect("equal"); ax1.grid(False)
    ax1.set_xlabel("$x$"); ax1.set_ylabel("$y$"); ax1.set_title(f"(a) DLA aggregate, $N = {len(cluster)}$")
    ax1.legend(loc="upper right", fontsize=10)
    cb = fig.colorbar(sc, ax=ax1, fraction=0.046, pad=0.04); cb.set_label("arrival order")
    ax2.loglog(rg, N_values, "o", color=st.SKY, ms=4, label="growing aggregate")
    xs = np.linspace(np.log(rg[cut]), np.log(rg[-1]), 50)
    ax2.loglog(np.exp(xs), np.exp(slope * xs + intercept), color=st.VERMILION, lw=2.5,
               label=f"fit, $D_f = {slope:.2f}$")
    from matplotlib.ticker import NullFormatter
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.set_xticks([0.5, 1, 2, 4, 8]); ax2.set_xticklabels(["0.5", "1", "2", "4", "8"])
    ax2.set_xlabel("radius of gyration $R_g$"); ax2.set_ylabel("number of particles $N$")
    ax2.set_title("(b) mass–radius relation"); ax2.legend(loc="upper left", fontsize=10)
    fig.tight_layout()
    st.save(fig, "toolbox_dla_fractal")


if __name__ == "__main__":
    main()

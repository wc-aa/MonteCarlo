#!/usr/bin/env python3
"""
Toolbox (Section 5.5.2): Radius of gyration (Rg) of a polymer chain under PBC, showing why
coordinates must be unwrapped before computing structural properties of an
extended object that crosses the edge of the periodic box.
"""
import numpy as np


def calculate_gyration_radius(positions, box_L, pbc_corrected=True):
    """
    Radius of gyration of a polymer or aggregate under PBC.

    positions     : array (N, 3) monomer coordinates
    box_L         : side of the cubic box
    pbc_corrected : if False, Rg is computed naively;
                    if True, the molecule is reconstructed first.
    """
    N = len(positions)
    coords = positions.copy()

    if pbc_corrected:
        # Unwrapping (reconstruction of connectivity);
        # assumes that the particles are ordered along the chain.
        for i in range(1, N):
            # Vector from the previous atom to the current one
            dr = coords[i] - coords[i - 1]

            # Minimum image applied to the bond: a bond longer than L/2
            # crossed the box and must be corrected.
            shift = -box_L * np.rint(dr / box_L)

            # Accumulate the shift to keep the chain continuous
            coords[i] += shift
            # Coordinates may leave [0, L]; this is correct for internal structural properties.

    # Center of mass
    com = np.mean(coords, axis=0)

    # Scalar radius of gyration
    sq_dists = np.sum((coords - com)**2, axis=1)
    rg_sq = np.mean(sq_dists)

    return np.sqrt(rg_sq), coords


def main():
    np.random.seed(42)
    N_monomers = 20
    L = 10.0
    bond_length = 1.0

    # Ideal chain (random walk)
    chain = np.zeros((N_monomers, 3))
    for i in range(1, N_monomers):
        step = np.random.randn(3)
        step = step / np.linalg.norm(step) * bond_length
        chain[i] = chain[i - 1] + step

    # Center the chain at the origin (the "true" reference)
    chain -= np.mean(chain, axis=0)

    # Shift the chain so that it crosses the box edge (e.g., at X = L),
    # as happens during an MC/MD simulation
    chain_wrapped = chain + np.array([L - 1.0, 0, 0])
    chain_wrapped = np.mod(chain_wrapped, L)  # strict PBC (folding)

    rg_naive, _ = calculate_gyration_radius(chain_wrapped, L, pbc_corrected=False)
    rg_correct, chain_unwrapped = calculate_gyration_radius(chain_wrapped, L, pbc_corrected=True)

    rg_reference = np.sqrt(np.mean(np.sum((chain - np.mean(chain, axis=0))**2, axis=1)))
    print(f"True radius of gyration (reference): {rg_reference:.4f}")
    print(f"Naive Rg (chain broken by PBC):      {rg_naive:.4f}")
    print(f"Corrected Rg (unwrapped):            {rg_correct:.4f}")

    assert rg_naive > rg_correct, "The naive Rg must overestimate the true Rg"
    print("OK: the naive Rg grossly overestimates the size of the chain.")
    plot_chain(chain_wrapped, chain_unwrapped, L, rg_naive, rg_correct)


def plot_chain(wrapped, unwrapped, L, rg_naive, rg_correct):
    """x-y projection of the chain: (a) wrapped coordinates in the primary cell; (b) unwrapped coordinates."""
    import matplotlib.pyplot as plt
    import mcbook_style as st
    st.apply()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, xy, title in [(ax1, wrapped, f"(a) wrapped, naive $R_g = {rg_naive:.2f}$"),
                          (ax2, unwrapped, f"(b) unwrapped, $R_g = {rg_correct:.2f}$")]:
        ax.add_patch(plt.Rectangle((0, 0), L, L, fill=False, ec=st.GREY, lw=1.5, ls="--"))
        ax.plot(xy[:, 0], xy[:, 1], "-", color=st.BLUE, lw=1.5, zorder=1)
        ax.scatter(xy[:, 0], xy[:, 1], s=28, color=st.BLUE, zorder=2)
        com = xy.mean(axis=0)
        ax.plot([com[0]], [com[1]], "X", color=st.VERMILION, ms=11, zorder=3, label="center of mass")
        ax.set_aspect("equal"); ax.set_xlim(-2.5, 13.5); ax.set_ylim(-3.0, 10.5)
        ax.set_xlabel("$x/b$"); ax.set_ylabel("$y/b$"); ax.set_title(title); ax.legend(loc="lower left", fontsize=10)
    fig.tight_layout()
    st.save(fig, "toolbox_unwrapping_rg")


if __name__ == "__main__":
    main()

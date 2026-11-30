"""
Toolbox — Rotational isomeric state (RIS) chain and the characteristic ratio
=============================================================================
Chapter 7, Monte Carlo Simulations Applied to the Study of Polymers.

Chains with fixed bond length b = 1, fixed tetrahedral bond angle (109.5 deg), and
independent dihedral angles phi drawn from p(phi) ~ exp[-U(phi)/kT], with the
three-term torsional potential (phi = 0 is trans)
    U(phi) = V1/2 (1 - cos phi) + V2/2 (1 - cos 2phi) + V3/2 (1 - cos 3phi).
Checks:
  * C_N = <R^2>/(n b^2) for n bonds against the exact finite-n value obtained from the
    averaged frame-rotation matrix <M> (same construction as the generator),
  * the limit n -> infinity against Flory's relation
        C_inf = (1 + cos theta)/(1 - cos theta) * (1 + <cos phi>)/(1 - <cos phi>),
    theta = angle between consecutive bond vectors (180 - 109.5 deg),
  * the all-trans chain (planar zigzag), whose size is known geometrically.
Usage:  python toolbox_ris_chain.py
"""
import numpy as np
from common_plot import plt, save, log_ticks

THETA = np.radians(180.0 - 109.5)        # angle between consecutive bond vectors
V1, V2, V3 = 0.0, 2.0, 0.5               # torsional coefficients in units of kT


def U_torsion(phi):
    return V1 / 2 * (1 - np.cos(phi)) + V2 / 2 * (1 - np.cos(2 * phi)) + V3 / 2 * (1 - np.cos(3 * phi))


_GRID = np.linspace(0, 2 * np.pi, 20001)[:-1]
_W = np.exp(-U_torsion(_GRID)); _W /= _W.sum()
_CDF = np.cumsum(_W)


def sample_phi(rng, size):
    """Inverse-CDF sampling of phi from exp(-U/kT) on a fine grid."""
    return _GRID[np.searchsorted(_CDF, rng.random(size))]


def step(t, n, phi):
    """Next bond vector and frame from the current tangent t and normal n (rows = chains).
    phi = 0 places the new bond in the plane of the last two bonds, opposite to the
    previous one (trans)."""
    bperp = np.cross(t, n)
    b_loc = np.stack([np.full_like(phi, np.cos(THETA)), np.sin(THETA) * np.cos(phi),
                      np.sin(THETA) * np.sin(phi)], axis=-1)
    t_new = b_loc[..., :1] * t + b_loc[..., 1:2] * bperp + b_loc[..., 2:] * n
    t_new /= np.linalg.norm(t_new, axis=-1, keepdims=True)
    n_new = np.cross(t, t_new); n_new /= np.linalg.norm(n_new, axis=-1, keepdims=True)
    return t_new, n_new


def ris_chains(n_chains, n_bonds, rng, phi_fixed=None):
    t = np.tile([1.0, 0.0, 0.0], (n_chains, 1)); n = np.tile([0.0, 0.0, 1.0], (n_chains, 1))
    pos = np.zeros((n_chains, n_bonds + 1, 3)); pos[:, 1] = t
    for i in range(1, n_bonds):
        phi = np.full(n_chains, phi_fixed) if phi_fixed is not None else sample_phi(rng, n_chains)
        t, n = step(t, n, phi)
        pos[:, i + 1] = pos[:, i] + t
    return pos


def exact_CN(n_bonds_list):
    """Exact C_n from the Boltzmann-averaged rotation between successive local frames."""
    M = np.zeros((3, 3))
    for phi, w in zip(_GRID[::20], _W.reshape(-1, 20).sum(axis=1)):
        t0, n0 = np.array([[1.0, 0, 0]]), np.array([[0, 0, 1.0]])
        t1, n1 = step(t0, n0, np.array([phi]))
        frame0 = np.stack([t0[0], np.cross(t0, n0)[0], n0[0]])      # rows: old axes
        frame1 = np.stack([t1[0], np.cross(t1, n1)[0], n1[0]])      # rows: new axes
        M += w * frame0 @ frame1.T                                  # components of new axes in old
    out = []
    for nb in n_bonds_list:
        corr, P = [], np.eye(3)
        for _ in range(1, nb):
            P = P @ M; corr.append(P[0, 0])
        k = np.arange(1, nb)
        out.append((nb + 2 * np.sum((nb - k) * np.array(corr))) / nb)
    return np.array(out)


def main(seed=2026, n_chains=4000):
    rng = np.random.default_rng(seed)
    cphi = float(np.sum(_W * np.cos(_GRID)))
    Cinf = (1 + np.cos(THETA)) / (1 - np.cos(THETA)) * (1 + cphi) / (1 - cphi)
    print(f"<cos phi> = {cphi:.4f}   Flory C_inf = {Cinf:.3f}")
    nbs = [5, 10, 20, 50, 100, 200, 400]
    ex = exact_CN(nbs)
    sim, err = [], []
    print(f"\n{'n bonds':>8} {'C_n simulated':>18} {'C_n exact':>10}")
    for nb, e in zip(nbs, ex):
        pos = ris_chains(n_chains, nb, rng)
        R2 = np.sum((pos[:, -1] - pos[:, 0]) ** 2, axis=1) / nb
        sim.append(R2.mean()); err.append(R2.std(ddof=1) / np.sqrt(n_chains))
        print(f"{nb:>8} {sim[-1]:>10.3f} +- {err[-1]:<5.3f} {e:>10.3f}")
    # all-trans check: planar zigzag of n bonds, end-to-end along the chain axis
    nb = 20
    zz = ris_chains(1, nb, rng, phi_fixed=0.0)[0]
    Lzz = np.linalg.norm(zz[-1] - zz[0])
    print(f"\nAll-trans chain, {nb} bonds: R = {Lzz:.4f}, expected n cos(theta/2) = {nb*np.cos(THETA/2):.4f}")

    fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.3))
    ax[0].errorbar(nbs, sim, err, fmt="o", ms=4, capsize=2, label="RIS chains (simulation)")
    nn = np.unique(np.round(np.logspace(np.log10(3), np.log10(400), 60)).astype(int))
    ax[0].plot(nn, exact_CN(nn), "k-", lw=1, label="exact $C_n$")
    ax[0].axhline(Cinf, color="C3", ls="--", lw=1, label=r"Flory $C_\infty$")
    ax[0].set_xscale("log"); log_ticks(ax[0], [5, 10, 20, 50, 100, 200, 400]); ax[0].set_xlabel("number of bonds $n$"); ax[0].set_ylabel(r"$C_n=\langle R^2\rangle/nb^2$")
    ax[0].legend(frameon=False); ax[0].set_title("(a) characteristic ratio", loc="left")
    phis = sample_phi(rng, 200000)
    ax[1].hist(np.degrees(phis), bins=120, density=True, alpha=0.6, label="sampled")
    ax[1].plot(np.degrees(_GRID), _W / (_GRID[1] - _GRID[0]) * np.pi / 180, "k-", lw=1, label=r"$e^{-U/k_BT}$ (normalized)")
    ax[1].set_xlabel(r"dihedral angle $\phi$ (deg); 0 = trans"); ax[1].set_ylabel("probability density")
    ax[1].legend(frameon=False); ax[1].set_title("(b) torsional distribution", loc="left")
    fig.tight_layout(); save(fig, "toolbox_ris_chain")


if __name__ == "__main__":
    main()

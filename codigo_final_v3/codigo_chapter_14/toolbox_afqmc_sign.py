"""
Toolbox of Section 14.5.6: Green's-function estimators and the sign ratio in AFQMC.

Hubbard dimer (two sites, t = 1, U = 4, one electron of each spin), sampled with discrete
Hubbard-Stratonovich fields over 40 slices of dtau = 0.05 (beta = 2). The kinetic and interaction energies
are evaluated from the one-body Green's function, Equation (14.45), for a symmetric and an asymmetric
trial orbital, and the energy is the sign-reweighted ratio (14.38) with a jackknife error. The reference
is the mixed energy of the Trotterized propagator, computed exactly in the four-state space. A synthetic
experiment with prescribed average sign then compares the ratio with the undivided average and shows how
its error grows as the sign decreases. Draws Figure 14.19 (figures/fig_14_afqmc_sign).
Usage: python toolbox_afqmc_sign.py
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S
from scipy.linalg import expm


def build_hopping_matrix(n_sites: int, t: float, pbc: bool = True) -> np.ndarray:
    """Hopping matrix K of a ring or chain of n_sites sites."""
    K = np.zeros((n_sites, n_sites), dtype=float)
    bonds = set()
    limit = n_sites if pbc else n_sites - 1
    for i in range(limit):
        j = (i + 1) % n_sites
        if i != j:
            bonds.add((min(i, j), max(i, j)))
    for i, j in bonds:
        K[i, j] = -t
        K[j, i] = -t
    return K


def propagate_orbitals(
    spins: np.ndarray,
    exp_k_half: np.ndarray,
    gamma: float,
    u: float,
    dtau: float,
    phi0_up: np.ndarray,
    phi0_down: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Propagates the trial orbitals through the Hirsch auxiliary field."""
    phi_up = phi0_up.copy()
    phi_down = phi0_down.copy()
    exp_factor = np.exp(-0.5 * dtau * u)

    for s_slice in spins:
        v_up = np.exp(gamma * s_slice) * exp_factor
        v_down = np.exp(-gamma * s_slice) * exp_factor
        phi_up = exp_k_half @ (v_up[:, None] * (exp_k_half @ phi_up))
        phi_down = exp_k_half @ (v_down[:, None] * (exp_k_half @ phi_down))

    ol_up = float(np.linalg.det(phi0_up.T @ phi_up))
    ol_down = float(np.linalg.det(phi0_down.T @ phi_down))
    return ol_up * ol_down, phi_up, phi_down


def local_observables_from_green(
    K: np.ndarray,
    u: float,
    phi_up: np.ndarray,
    phi_down: np.ndarray,
    phi0_up: np.ndarray,
    phi0_down: np.ndarray,
) -> tuple[float, float, float]:
    """E_K, E_V and E_L = E_K + E_V from the one-body Green's matrix G_sigma."""
    g_up = phi_up @ np.linalg.inv(phi0_up.T @ phi_up) @ phi0_up.T
    g_down = phi_down @ np.linalg.inv(phi0_down.T @ phi_down) @ phi0_down.T

    e_kin = float(np.sum(K * g_up.T) + np.sum(K * g_down.T))
    n_up = np.diag(g_up)
    n_down = np.diag(g_down)
    e_pot = float(u * np.sum(n_up * n_down))
    return e_kin, e_pot, e_kin + e_pot


def run_afqmc_quotient(
    n_sites: int = 2,
    n_up: int = 1,
    n_down: int = 1,
    t: float = 1.0,
    u: float = 4.0,
    dtau: float = 0.05,
    num_slices: int = 40,
    num_sweeps: int = 600,
    burn_in: int = 150,
    asymmetric_trial: bool = False,
    seed: int = 2026,
) -> dict[str, float]:
    """
    Samples auxiliary-field configurations with weight |W(s)| and computes both the correct ratio
    estimator <E_L * sign> / <sign> and the naive estimator without the division by <sign>.
    """
    rng = np.random.default_rng(seed)
    K = build_hopping_matrix(n_sites, t, pbc=True)
    exp_k_half = expm(-0.5 * dtau * K)
    gamma = float(np.arccosh(np.exp(0.5 * dtau * u)))

    eigvals, eigvecs = np.linalg.eigh(K)
    if asymmetric_trial and n_sites == 2 and n_up == 1 and n_down == 1:
        vec = np.array([[1.0], [0.6]], dtype=float)
        vec /= np.linalg.norm(vec)
        phi0_up = vec.copy()
        phi0_down = vec.copy()
    else:
        phi0_up = eigvecs[:, :n_up].copy()
        # Lift the exact degeneracy of an open shell to avoid a zero determinant
        if n_sites >= 4:
            K_pert = K.copy()
            K_pert[0, 0] -= 1e-3
            K_pert[1, 1] += 1e-3
            _, vecs_p = np.linalg.eigh(K_pert)
            phi0_up = vecs_p[:, :n_up].copy()
            phi0_down = vecs_p[:, :n_down].copy()
        else:
            phi0_down = eigvecs[:, :n_down].copy()

    spins = rng.choice([-1.0, 1.0], size=(num_slices, n_sites))
    weight, phi_up, phi_down = propagate_orbitals(spins, exp_k_half, gamma, u, dtau, phi0_up, phi0_down)

    e_locs = []
    e_kins = []
    signs = []
    accepted = 0
    total = 0

    for sweep in range(num_sweeps):
        for l in range(num_slices):
            for i in range(n_sites):
                spins[l, i] *= -1.0
                new_w, new_up, new_down = propagate_orbitals(
                    spins, exp_k_half, gamma, u, dtau, phi0_up, phi0_down
                )
                total += 1
                p_acc = min(1.0, abs(new_w) / max(abs(weight), 1e-300))
                if rng.uniform() < p_acc:
                    weight, phi_up, phi_down = new_w, new_up, new_down
                    accepted += 1
                else:
                    spins[l, i] *= -1.0

        if sweep >= burn_in:
            sgn = 1.0 if weight >= 0.0 else -1.0
            ek, ev, eloc = local_observables_from_green(K, u, phi_up, phi_down, phi0_up, phi0_down)
            signs.append(sgn)
            e_kins.append(ek)
            e_locs.append(eloc)

    e_locs_arr = np.asarray(e_locs)
    e_kins_arr = np.asarray(e_kins)
    signs_arr = np.asarray(signs)

    avg_sign = float(np.mean(signs_arr))
    num_mean = float(np.mean(e_locs_arr * signs_arr))
    quotient_energy = num_mean / avg_sign if abs(avg_sign) > 1e-12 else float("nan")

    # CORREGIDO (v6): jackknife error of the ratio over blocks of sweeps
    n_blocks = 10
    num_blocks = np.array([b.sum() for b in np.array_split(e_locs_arr * signs_arr, n_blocks)])
    den_blocks = np.array([b.sum() for b in np.array_split(signs_arr, n_blocks)])
    jack = (num_blocks.sum() - num_blocks) / (den_blocks.sum() - den_blocks)
    var_quotient = (n_blocks - 1) / n_blocks * np.sum((jack - jack.mean())**2)

    return {
        "energy_quotient": float(quotient_energy),
        "energy_naive_unnormalized": num_mean,
        "energy_se": float(np.sqrt(max(var_quotient, 0.0))),
        "avg_sign": avg_sign,
        "sign_var": float(np.var(signs_arr)),
        "kin_var": float(np.var(e_kins_arr)),
        "acc_rate": float(accepted / max(total, 1)),
    }


def synthetic_sign_amplification_demo(
    true_energy: float = -1.25,
    noise_sigma: float = 0.4,
    sign_levels: tuple[float, ...] = (1.0, 0.5, 0.2, 0.08),
    n_samples: int = 4000,
    n_trials: int = 80,
    seed: int = 2026,
) -> list[dict[str, float]]:
    """
    Controlled demonstration of the ratio estimator (14.36): the physical mean <O> = true_energy
    stays fixed while the average sign <s> = p_+ - p_- decreases. The estimator without the
    division by <s> is biased as true_energy * <s>, and the standard error of the ratio scales as
    1 / |<s>|.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for s_target in sign_levels:
        p_plus = 0.5 * (1.0 + s_target)
        q_estimates = []
        naive_estimates = []
        for _ in range(n_trials):
            s = np.where(rng.uniform(size=n_samples) < p_plus, 1.0, -1.0)
            o_val = true_energy + rng.normal(0.0, noise_sigma, size=n_samples)
            num = float(np.mean(o_val * s))
            den = float(np.mean(s))
            q_estimates.append(num / den)
            naive_estimates.append(num)
        rows.append({
            "s_target": s_target,
            "quotient_mean": float(np.mean(q_estimates)),
            "quotient_std": float(np.std(q_estimates)),
            "naive_mean": float(np.mean(naive_estimates)),
        })
    return rows


def trotter_mixed_energy_dimer(t: float = 1.0, u: float = 4.0, dtau: float = 0.05, num_slices: int = 40,
                               orbital=(1.0, 1.0)) -> float:
    """
    CORREGIDO (v6): exact value of what the sampler estimates, for the dimer with one electron of
    each spin. In the four-state space the Trotter propagator B = e^{-dtau K/2} e^{-dtau U n_up n_dn}
    e^{-dtau K/2} is a 4x4 matrix (the discrete Hirsch transformation is exact for the middle
    factor), so the mixed energy <phi0|H B^L|phi0> / <phi0|B^L|phi0> follows directly.
    """
    k1 = np.array([[0.0, -t], [-t, 0.0]])
    eye = np.eye(2)
    k_full = np.kron(k1, eye) + np.kron(eye, k1)
    v_full = u * np.diag([1.0, 0.0, 0.0, 1.0])      # double occupancy of site 1 or site 2
    a = np.asarray(orbital, dtype=float) / np.linalg.norm(orbital)
    phi0 = np.kron(a, a)
    b = expm(-0.5 * dtau * k_full) @ expm(-dtau * v_full) @ expm(-0.5 * dtau * k_full)
    proj = np.linalg.matrix_power(b, num_slices) @ phi0
    return float(phi0 @ (k_full + v_full) @ proj / (phi0 @ proj))


def main():
    exact = 0.5 * (4.0 - np.sqrt(16.0 + 16.0))
    ref_sym = trotter_mixed_energy_dimer(orbital=(1.0, 1.0))
    ref_asym = trotter_mixed_energy_dimer(orbital=(1.0, 0.6))
    r_sym = run_afqmc_quotient(n_sites=2, num_slices=40, num_sweeps=600, burn_in=150, asymmetric_trial=False)
    r_asym = run_afqmc_quotient(n_sites=2, num_slices=40, num_sweeps=600, burn_in=150, asymmetric_trial=True)
    rows = synthetic_sign_amplification_demo()
    print("Hubbard dimer, t = 1, U = 4; exact E_0 = (U - sqrt(U^2 + 16 t^2))/2")
    print(f"  E_0 = {exact:.6f}; Trotterized mixed energy (dtau = 0.05, beta = 2):")
    print(f"  {ref_sym:.5f} (symmetric trial orbital), {ref_asym:.5f} (asymmetric trial orbital)")
    print("AFQMC, 600 sweeps; Green-function estimators, ratio (14.38), jackknife errors:")
    print(f"  symmetric orbital:  E = {r_sym['energy_quotient']:.5f} +/- {r_sym['energy_se']:.5f}; "
          f"Var(E_K) = {r_sym['kin_var']:.1e}")
    print(f"  asymmetric orbital: E = {r_asym['energy_quotient']:.5f} +/- {r_asym['energy_se']:.5f}; "
          f"Var(E_K) = {r_asym['kin_var']:.4f}")
    print("Synthetic samples with prescribed <sign> (true energy -1.25):")
    print("  <sign>    ratio (14.38)    spread    undivided average")
    for r in rows:
        print(f"   {r['s_target']:.2f}       {r['quotient_mean']:.4f}       {r['quotient_std']:.4f}       "
              f"{r['naive_mean']:.4f}")
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    s = np.array([r['s_target'] for r in rows]); q = np.array([r['quotient_mean'] for r in rows])
    qs = np.array([r['quotient_std'] for r in rows]); nv = np.array([r['naive_mean'] for r in rows])
    a.errorbar(s, q, yerr=qs, fmt="o-", color=S.BLUE, mec="black", mew=0.5, capsize=3, lw=1.4, label="ratio (14.38)")
    a.plot(s, nv, "s--", color=S.VERMILION, mec="black", mew=0.5, lw=1.4, label="undivided average")
    a.axhline(-1.25, color=S.BLACK, ls=":", lw=1.4, label="true value")
    a.set_xscale("log"); a.set_xlabel(r"average sign $\langle s \rangle$"); a.set_ylabel("estimate")
    a.set_title("(a) bias of the undivided average"); a.legend(loc="center right", fontsize=10)
    b.loglog(s, qs, "o-", color=S.BLUE, mec="black", mew=0.5, lw=1.4, label="spread of the ratio")
    b.loglog(s, qs[0] / s, ":", color=S.GREY, lw=1.4, label=r"$\propto 1/\langle s \rangle$")
    b.set_xlabel(r"average sign $\langle s \rangle$"); b.set_ylabel("standard error")
    b.set_title("(b) growth of the error"); b.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    S.save(fig, "fig_14_afqmc_sign")


if __name__ == "__main__":
    main()

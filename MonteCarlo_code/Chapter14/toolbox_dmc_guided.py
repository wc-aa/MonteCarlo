"""
Toolbox of Section 14.3.7: guided DMC for the hydrogen atom with a Metropolis-Hastings filter.

Hydrogen atom, V(r) = -1/r (E_0 = -1/2 Ha), guiding function Psi_T = e^{-alpha r}. Each step proposes a
drift-diffusion move with the quantum drift v_D = grad ln Psi_T, accepts it with the ratio of Green's
functions (14.24), and branches with the symmetrized weight of the local energies and the effective step
dtau_eff = p_acc dtau, Equations (14.23)-(14.26). The script checks the exact guide (alpha = 1, constant
local energy, no branching fluctuation, <r> = 3/2), runs an imperfect guide (alpha = 0.85) at four time
steps over the same imaginary time and extrapolates to dtau -> 0, and repeats two steps without the
Metropolis-Hastings filter to show its effect. Draws Figure 14.10 (figures/fig_14_dmc_guided).
Usage: python toolbox_dmc_guided.py
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


EPS = 1e-12


def local_energy(r: np.ndarray, alpha: float) -> np.ndarray:
    """Local energy E_L(r) = -alpha^2/2 + (alpha - 1)/r for Psi_T(r) = exp(-alpha r)."""
    r_safe = np.maximum(r, EPS)
    return -0.5 * alpha**2 + (alpha - 1.0) / r_safe


def drift_velocity(walkers: np.ndarray, r: np.ndarray, alpha: float) -> np.ndarray:
    """Quantum drift velocity v_D(R) = grad ln|Psi_T(R)| = -alpha R / r."""
    r_safe = np.maximum(r, EPS)[:, None]
    return -alpha * walkers / r_safe


MAX_COPIES = 3   # largest number of copies of one walker in a branching step


def run_dmc_importance_metropolis(
    target_walkers: int = 800,
    num_steps: int = 1200,
    dtau: float = 0.01,
    feedback: float = 0.2,
    alpha: float = 1.0,
    use_metropolis: bool = True,
    seed: int = 2026,
) -> dict[str, np.ndarray | float]:
    """
    Importance-sampled DMC with the Metropolis-Hastings acceptance filter for the 3D hydrogen
    atom (Z = 1).
    """
    rng = np.random.default_rng(seed)

    r0 = rng.gamma(shape=3.0, scale=1.0 / (2.0 * alpha), size=target_walkers)
    directions = rng.normal(size=(target_walkers, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    walkers = directions * r0[:, None]

    r_old = np.linalg.norm(walkers, axis=1)
    e_old = local_energy(r_old, alpha)
    e_ref = float(np.mean(e_old))

    e_mix_history = np.empty(num_steps)
    e_ref_history = np.empty(num_steps)
    pop_history = np.empty(num_steps, dtype=int)
    acc_history = np.empty(num_steps)
    r_history = np.empty(num_steps)
    radial_samples = []

    sigma = np.sqrt(dtau)

    for step in range(num_steps):
        n_cur = len(walkers)
        r_old = np.linalg.norm(walkers, axis=1)
        e_old = local_energy(r_old, alpha)
        v_old = drift_velocity(walkers, r_old, alpha)

        walkers_prop = walkers + v_old * dtau + rng.normal(0.0, sigma, size=walkers.shape)
        r_prop = np.linalg.norm(walkers_prop, axis=1)
        v_prop = drift_velocity(walkers_prop, r_prop, alpha)

        if use_metropolis:
            log_g_fwd = -np.sum((walkers_prop - walkers - v_old * dtau) ** 2, axis=1) / (2.0 * dtau)
            log_g_rev = -np.sum((walkers - walkers_prop - v_prop * dtau) ** 2, axis=1) / (2.0 * dtau)
            log_psi2_ratio = -2.0 * alpha * (r_prop - r_old)
            log_acc = log_psi2_ratio + (log_g_rev - log_g_fwd)
            p_acc_vec = np.minimum(1.0, np.exp(np.clip(log_acc, -80.0, 80.0)))
            accepted = rng.uniform(size=n_cur) < p_acc_vec
        else:
            accepted = np.ones(n_cur, dtype=bool)

        walkers_new = np.where(accepted[:, None], walkers_prop, walkers)
        r_new = np.where(accepted, r_prop, r_old)
        e_new = local_energy(r_new, alpha)

        acc_step = float(np.mean(accepted))
        acc_history[step] = acc_step
        dtau_eff = acc_step * dtau

        # Symmetrized branching weight (Reynolds et al., 1982)
        exponent = np.clip(-dtau_eff * (0.5 * (e_old + e_new) - e_ref), -20.0, 20.0)
        weights = np.exp(exponent)
        copies = np.floor(weights + rng.uniform(size=n_cur)).astype(int)
        # at most MAX_COPIES copies per walker and step: the clip of the exponent alone allows e^20 copies,
        # and a guide without the correct cusp then makes the population explode
        copies = np.minimum(copies, MAX_COPIES)

        if np.sum(copies) == 0:
            copies[rng.integers(0, n_cur)] = 1

        walkers = np.repeat(walkers_new, np.maximum(copies, 0), axis=0)
        r_curr = np.linalg.norm(walkers, axis=1)
        e_curr = local_energy(r_curr, alpha)

        e_mix = float(np.mean(e_curr))
        n_next = len(walkers)
        e_ref = e_mix - feedback * np.log(n_next / target_walkers) / max(dtau_eff, EPS)

        e_mix_history[step] = e_mix
        e_ref_history[step] = e_ref
        pop_history[step] = n_next
        r_history[step] = float(np.mean(r_curr))

        if step >= num_steps // 4 and step % 4 == 0:
            radial_samples.append(r_curr.copy())

    prod_slice = slice(num_steps // 4, num_steps)   # CORREGIDO (v6): first quarter discarded
    r_all = np.concatenate(radial_samples) if radial_samples else np.linalg.norm(walkers, axis=1)
    return {
        "e_mix_mean": float(np.mean(e_mix_history[prod_slice])),
        "e_mix_se": block_error(e_mix_history[prod_slice]),   # CORREGIDO (v6): block error
        "e_ref_mean": float(np.mean(e_ref_history[prod_slice])),
        "pop_var": float(np.var(pop_history[prod_slice])),
        "acc_mean": float(np.mean(acc_history[prod_slice])),
        "r_mean": float(np.mean(r_all)),
        "r_se": block_error(r_history[prod_slice]),
        "e_mix_history": e_mix_history,
        "pop_history": pop_history,
    }


def block_error(series, n_blocks: int = 20) -> float:
    """CORREGIDO (v6): standard error from block averages of a correlated series."""
    blocks = np.array([b.mean() for b in np.array_split(np.asarray(series), n_blocks)])
    return float(blocks.std(ddof=1) / np.sqrt(n_blocks))


def extrapolate_dtau(
    dtaus: tuple[float, ...] = (0.04, 0.02, 0.01, 0.005),
    alpha: float = 0.85,
    target_walkers: int = 2000,
    tau_total: float = 80.0,
    seed: int = 2026,
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """
    Guided DMC at several dtau over the same imaginary time tau_total, and a weighted linear
    extrapolation to dtau -> 0. Returns the intercept, its error, and the points with errors.
    """
    energies, errors = [], []
    for idx, dt in enumerate(dtaus):
        res = run_dmc_importance_metropolis(
            target_walkers=target_walkers,
            num_steps=int(round(tau_total / dt)),
            dtau=dt,
            alpha=alpha,
            use_metropolis=True,
            seed=seed + idx,
        )
        energies.append(float(res["e_mix_mean"]))
        errors.append(float(res["e_mix_se"]))
    dt_arr = np.asarray(dtaus, dtype=float)
    e_arr = np.asarray(energies, dtype=float)
    s_arr = np.asarray(errors, dtype=float)
    coef, cov = np.polyfit(dt_arr, e_arr, 1, w=1.0 / s_arr, cov="unscaled")
    return float(coef[1]), float(np.sqrt(cov[1, 1])), dt_arr, e_arr, s_arr


def main():
    res = run_dmc_importance_metropolis(alpha=1.0, dtau=0.02, target_walkers=2000, num_steps=4000)
    e0, e0_err, dts, es, ses = extrapolate_dtau(alpha=0.85)
    print("Guided DMC for the hydrogen atom (E_0 = -1/2 Ha), guide e^{-alpha r}")
    print("Exact guide, alpha = 1 (dtau = 0.02, 2000 walkers, 4000 steps):")
    print(f"  <E_L> = {res['e_mix_mean']:.6f} Ha; population variance {res['pop_var']:.2f}; "
          f"acceptance {res['acc_mean']:.4f}")
    print(f"  <r> = {res['r_mean']:.4f} +/- {res['r_se']:.4f} (exact 1.5)")
    print("Imperfect guide, alpha = 0.85 (E_VMC = -0.48875 Ha); 2000 walkers, tau = 80:")
    for dt, e, s in zip(dts, es, ses):
        print(f"  dtau = {dt:.3f}: E = {e:.5f} +/- {s:.5f} Ha")
    print(f"  weighted linear fit: E(dtau -> 0) = {e0:.5f} +/- {e0_err:.5f} Ha")
    print("Same guide without the Metropolis-Hastings filter (tau = 80):")
    off = {}
    for k, dt in enumerate((0.04, 0.01)):
        r = run_dmc_importance_metropolis(alpha=0.85, dtau=dt, target_walkers=2000, num_steps=int(round(80 / dt)),
                                          use_metropolis=False, seed=2100 + k)
        off[dt] = r['e_mix_mean']
        print(f"  dtau = {dt:.3f}: E = {r['e_mix_mean']:.5f} +/- {r['e_mix_se']:.5f} Ha")
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    a.errorbar(dts, es, yerr=ses, fmt="o", color=S.BLUE, mec="black", mew=0.5, capsize=3,
               label="with Metropolis-Hastings filter")
    xx = np.linspace(0, 0.045, 50)
    coef = np.polyfit(dts, es, 1, w=1.0 / ses)
    a.plot(xx, np.polyval(coef, xx), color=S.BLUE, lw=1.2)
    a.plot(list(off), list(off.values()), "s", color=S.VERMILION, mec="black", mew=0.5, label="without filter")
    a.axhline(-0.5, color=S.BLACK, ls="--", lw=1.4, label="exact")
    a.axhline(-0.48875, color=S.GREY, ls=":", lw=1.4, label=r"VMC, $\alpha = 0.85$")
    a.set_xlabel(r"time step $\Delta\tau$"); a.set_ylabel("DMC energy (Ha)")
    a.set_ylim(-0.5015, -0.4875)
    a.set_title(r"(a) imperfect guide, $\alpha = 0.85$"); a.legend(loc="center left", fontsize=9, bbox_to_anchor=(0.0, 0.62))
    rr = np.linspace(0, 6, 300)
    b.plot(rr, 4 * rr ** 2 * np.exp(-2 * rr), color=S.BLACK, lw=1.8, label=r"exact $4r^2e^{-2r}$")
    b.axvline(1.5, color=S.GREY, ls=":", lw=1.2)
    b.text(1.6, 0.05, rf"$\langle r\rangle = {res['r_mean']:.3f}$", fontsize=11)
    b.set_xlabel("$r$ (bohr)"); b.set_ylabel("radial density"); b.set_title(r"(b) exact guide: radial density")
    b.legend(loc="upper right", fontsize=10)
    fig.tight_layout()
    S.save(fig, "fig_14_dmc_guided")


if __name__ == "__main__":
    main()

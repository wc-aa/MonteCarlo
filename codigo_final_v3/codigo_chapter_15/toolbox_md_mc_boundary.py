"""
Toolbox of Section 15.6.3: the bias of omitting full_energy and an expanded ensemble with frozen weights.

(A) LAMMPS fix gcmc: a fluid with a short-range pair energy and a mean long-range contribution under the
hybrid MD/GCMC cycle (15.31)-(15.33), with full_energy on and off; the average number of particles is
compared with the exact grand canonical values of the full Hamiltonian and of the Hamiltonian without the
long-range term, and the kinetic temperature with T. (B) GROMACS expanded ensemble: K = 6 alchemical states,
Equations (15.34)-(15.36); the weights g_k are adapted by Wang-Landau until delta_WL < 1e-3 and then frozen
for 10^6 stationary samples, and Delta F is estimated by reweighting over all states and compared with the
exact value. Draws Figure 15.11 (figures/fig_15_md_mc_boundary). Usage: python toolbox_md_mc_boundary.py
"""

from __future__ import annotations

import math
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


def exact_gc_mean_N(z_act: float, V: float, u_pair: float, T: float, n_max: int = 120) -> float:
    """<N> of a grand-canonical system with U(N) = u_pair N (N - 1) / 2 (exact sum)."""
    n = np.arange(n_max)
    logw = n * math.log(z_act * V) - np.array([math.lgamma(k + 1) for k in n]) - 0.5 * u_pair * n * (n - 1) / T
    p = np.exp(logw - logw.max()); p /= p.sum()
    return float((n * p).sum())


def block_error(x, n_blocks: int = 20) -> float:
    b = np.array([blk.mean() for blk in np.array_split(np.asarray(x, float), n_blocks)])
    return float(b.std(ddof=1) / math.sqrt(n_blocks))


def run_hybrid_md_gcmc(full_energy: bool = True, n_cycles: int = 40000, T: float = 1.0, V: float = 50.0, z_act: float = 0.35,
                       u_sr_pair: float = 0.06, u_lr_pair: float = 0.05, seed: int = 2026) -> dict[str, float]:
    """Hybrid operator K_cycle = K_MD K_GCMC of LAMMPS (Equations 15.31-15.33) for a system with a short-range
    energy U_SR(N) = u_sr N (N - 1) / 2 and an Ewald/PPPM-like long-range term U_LR(N) = u_lr N (N - 1) / 2.
    With full_energy=False, fix gcmc evaluates Delta U without Delta U_LR (Equation 15.32)."""
    rng = np.random.default_rng(seed)
    N = 10
    v = rng.normal(0.0, math.sqrt(T), size=N)
    N_samples, kin = [], []
    for cyc in range(n_cycles):
        if N > 0:   # thermostatted MD stage (exact Ornstein-Uhlenbeck update of the velocities at T)
            v = 0.85 * v + math.sqrt(1.0 - 0.85 ** 2) * rng.normal(0.0, math.sqrt(T), size=N)
        for _ in range(4):   # burst of fix gcmc attempts
            if rng.random() < 0.5:
                dU = (u_sr_pair + (u_lr_pair if full_energy else 0.0)) * N
                if rng.random() < min(1.0, z_act * V / (N + 1) * math.exp(-dU / T)):
                    N += 1
                    v = np.append(v, rng.normal(0.0, math.sqrt(T)))   # Maxwell-Boltzmann velocity at T
            elif N > 0:
                dU = -(u_sr_pair + (u_lr_pair if full_energy else 0.0)) * (N - 1)
                if rng.random() < min(1.0, N / (z_act * V) * math.exp(-dU / T)):
                    N -= 1
                    v = v[:-1]
        if cyc >= 2000:
            N_samples.append(N)
            if N > 0:
                kin.append(float(np.mean(v * v)))
    return {"mean_N": float(np.mean(N_samples)), "N_err": block_error(N_samples), "N_samples": np.asarray(N_samples),
            "exact_N_full": exact_gc_mean_N(z_act, V, u_sr_pair + u_lr_pair, T),
            "exact_N_sr_only": exact_gc_mean_N(z_act, V, u_sr_pair, T),
            "mean_T_kinetic": float(np.mean(kin)), "T_err": block_error(kin)}


def run_expanded_ensemble_wl_mbar(max_adapt: int = 200000, n_prod: int = 1000000, wl_tol: float = 1e-3, seed: int = 2026) -> dict[str, float]:
    """GROMACS expanded ensemble (Equations 15.34-15.36) over K = 6 alchemical states lambda_k in [0, 1] for
    U(x; lambda) = k(lambda) (x - x0(lambda))^2 / 2 + c(lambda) at beta = 1.
    Phase 1: Wang-Landau adaptation of the weights g_k until delta_WL < wl_tol, then frozen.
    Phase 2: stationary chain with frozen g_k and reweighting over all states."""
    rng = np.random.default_rng(seed)
    lambdas = np.linspace(0.0, 1.0, 6); K = len(lambdas)
    stiffness, centers, offsets = 1.0 + 3.0 * lambdas, 1.5 * lambdas, 2.2 * lambdas ** 2
    # exact: F_k - F_0 = c_k + ln(k_k / k_0) / 2
    F_exact = offsets + 0.5 * np.log(stiffness / stiffness[0])

    def u_red(x, k):
        return 0.5 * stiffness[k] * (x - centers[k]) ** 2 + offsets[k]

    def step(x, k, g, rho):
        x = centers[k] + rho * (x - centers[k]) + math.sqrt(1.0 - rho * rho) * float(rng.normal(0.0, 1.0 / math.sqrt(stiffness[k])))
        if k == 0:
            kt, q = 1, 0.5
        elif k == K - 1:
            kt, q = K - 2, 0.5
        else:
            kt = k + (1 if rng.random() < 0.5 else -1)
            q = 2.0 if kt in (0, K - 1) else 1.0
        log_acc = math.log(q) - (u_red(x, kt) - u_red(x, k)) + (g[kt] - g[k])
        if math.log(rng.random()) < min(0.0, log_acc):
            k = kt
        return x, k

    g = np.zeros(K); hist = np.zeros(K, int); delta = 0.5; k = 0; x = 0.0; n_adapt = 0
    while delta >= wl_tol and n_adapt < max_adapt:     # Phase 1 (Equation 15.36)
        x, k = step(x, k, g, 0.6)
        hist[k] += 1; g[k] -= delta; g -= g[0]; n_adapt += 1
        if hist.min() > 25 and hist.min() / hist.mean() > 0.75:
            delta *= 0.65; hist[:] = 0
    xs, ks = np.empty(n_prod), np.empty(n_prod, int)
    for t in range(n_prod):                            # Phase 2: frozen weights
        x, k = step(x, k, g, 0.5)
        xs[t], ks[t] = x, k

    def delta_f(xa):
        U = np.vstack([u_red(xa, m) for m in range(K)])
        s = -U + g[:, None]; mx = s.max(axis=0)
        log_den = mx + np.log(np.exp(s - mx).sum(axis=0))
        lw = -U[-1] - log_den; lw0 = -U[0] - log_den
        f_last = -(lw.max() + math.log(np.mean(np.exp(lw - lw.max()))))
        f_0 = -(lw0.max() + math.log(np.mean(np.exp(lw0 - lw0.max()))))
        return f_last - f_0

    nb = 20; parts = np.array_split(xs, nb)
    jack = np.array([delta_f(np.concatenate(parts[:i] + parts[i + 1:])) for i in range(nb)])
    return {"delta_F_exact": float(F_exact[-1] - F_exact[0]), "delta_F_wl": float(g[-1] - g[0]),
            "delta_F_mbar": delta_f(xs), "delta_F_err": float(math.sqrt((nb - 1) / nb * np.sum((jack - jack.mean()) ** 2))),
            "wl_delta_final": delta, "n_adapt": n_adapt,
            "min_state_fraction": float(np.bincount(ks, minlength=K).min() / n_prod),
            "visits": np.bincount(ks, minlength=K) / n_prod, "F_exact": F_exact - F_exact[0], "g_frozen": g.copy()}


def main() -> None:
    a_ = run_hybrid_md_gcmc(full_energy=True, seed=2026)
    b_ = run_hybrid_md_gcmc(full_energy=False, seed=2027)
    print("(A) Hybrid MD/GCMC")
    print(f"  full_energy on : <N> = {a_['mean_N']:.3f} +/- {a_['N_err']:.3f}; exact, full Hamiltonian "
          f"{a_['exact_N_full']:.3f}")
    print(f"    kinetic T = {a_['mean_T_kinetic']:.4f} +/- {a_['T_err']:.4f}")
    print(f"  full_energy off: <N> = {b_['mean_N']:.3f} +/- {b_['N_err']:.3f}; exact without U_LR "
          f"{b_['exact_N_sr_only']:.3f}")
    print(f"    bias of the omission: {b_['exact_N_sr_only'] - b_['exact_N_full']:+.3f} molecules")
    e = run_expanded_ensemble_wl_mbar()
    print("(B) Expanded ensemble, K = 6 states")
    print(f"  Wang-Landau stopped after {e['n_adapt']} steps at delta_WL = {e['wl_delta_final']:.1e}")
    print(f"  g_K - g_0 = {e['delta_F_wl']:.4f}")
    print(f"  frozen weights, 10^6 steps: Delta F = {e['delta_F_mbar']:.4f} +/- {e['delta_F_err']:.4f} k_BT")
    print(f"  exact {e['delta_F_exact']:.4f}; least visited state {100 * e['min_state_fraction']:.1f}% of the steps")
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    for r, col, lb, ex in ((a_, S.BLUE, "full_energy on", a_["exact_N_full"]),
                           (b_, S.VERMILION, "full_energy off", b_["exact_N_sr_only"])):
        ns = np.asarray(r["N_samples"]); edges = np.arange(ns.min() - 0.5, ns.max() + 1.5)
        a.hist(ns, bins=edges, density=True, histtype="step", lw=1.8, color=col, label=lb)
        a.axvline(ex, color=col, ls="--", lw=1.2)
    a.axvline(a_["exact_N_full"], color=S.BLACK, ls=":", lw=1.4, label="exact, full Hamiltonian")
    a.set_xlabel("number of particles $N$"); a.set_ylabel("probability"); a.set_title("(a) hybrid MD/GCMC")
    a.legend(loc="upper right", fontsize=9.5)
    k = np.arange(len(e["visits"]))
    b.bar(k, e["visits"], color=S.GREEN, alpha=0.7, label="fraction of steps")
    b2 = b.twinx(); b2.grid(False)
    b2.plot(k, e["F_exact"], "k-", lw=1.6, label=r"exact $F_k - F_0$")
    b2.plot(k, e["g_frozen"] - e["g_frozen"][0], "o", color=S.BLUE, mec="black", mew=0.5, label=r"Wang-Landau $g_k$")
    b.set_xlabel(r"state $k$ ($\lambda_k = k/5$)"); b.set_ylabel("fraction of steps"); b2.set_ylabel(r"$F_k - F_0$ ($k_BT$)")
    b.set_ylim(0, 0.3); b.set_title("(b) expanded ensemble, frozen weights")
    h1, l1 = b.get_legend_handles_labels(); h2, l2 = b2.get_legend_handles_labels()
    b.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=9.5)
    fig.tight_layout()
    S.save(fig, "fig_15_md_mc_boundary")


if __name__ == "__main__":
    main()

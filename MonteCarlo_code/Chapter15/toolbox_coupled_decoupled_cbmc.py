"""
Toolbox of Section 15.5.5: coupled-decoupled CBMC and a GPU/CPU cost model.

A flexible trimer with a bending potential in theta, a torsional potential in phi, and an external
nonbonded field u_ext(theta, phi) at beta = 1 is regrown with the coupled-decoupled CBMC of GOMC,
Equation (15.28): k_ang trial angles chosen from the bending weight, then k_dih trial torsions chosen
from the torsional weight; the external energy u_ext of the grown configuration enters the acceptance.
The result is compared with exact quadrature and with a naive scheme that leaves u_ext out altogether.
A cost model of the parallel reduction, Equation (15.29), with illustrative constants, locates the
crossover N* at which a GPU beats the kernel launch latency. Draws Figure 15.9
(figures/fig_15_coupled_decoupled_cbmc). Usage: python toolbox_coupled_decoupled_cbmc.py
"""

from __future__ import annotations

import math
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S
from scipy.optimize import brentq

TH_MIN, TH_MAX = 0.4, math.pi - 0.4


def u_bend(theta, theta0: float = 1.95, k_theta: float = 25.0):
    return 0.5 * k_theta * (theta - theta0) ** 2


def u_tors(phi):
    return 0.8 * (1.0 + np.cos(phi)) + 0.4 * (1.0 - np.cos(2.0 * phi)) + 1.1 * (1.0 + np.cos(3.0 * phi))


def u_ext(theta, phi):
    """Nonbonded external interaction that couples the bending angle theta and the dihedral phi."""
    return 1.0 * np.sin(theta) * np.cos(phi) - 0.5 * np.cos(theta - phi)


def exact_trimer_distribution(beta: float = 1.0, n_theta: int = 600, n_phi: int = 720, include_ext: bool = True) -> dict:
    """Exact equilibrium P(theta, phi) on theta in [0.4, pi - 0.4] with the geometric factor sin(theta)."""
    th = TH_MIN + (np.arange(n_theta) + 0.5) * (TH_MAX - TH_MIN) / n_theta
    ph = -math.pi + (np.arange(n_phi) + 0.5) * 2 * math.pi / n_phi
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    U = u_bend(TH) + u_tors(PH) + (u_ext(TH, PH) if include_ext else 0.0)
    w = np.sin(TH) * np.exp(-beta * U)
    return {"phi_grid": ph, "prob_phi": w.sum(axis=0) / w.sum(), "mean_u_ext": float((u_ext(TH, PH) * w).sum() / w.sum())}


def run_coupled_decoupled_cbmc(n_steps: int = 40000, k_ang: int = 24, k_dih: int = 16, beta: float = 1.0,
                               seed: int = 2026, burn_in: int = 2000, ignore_ext: bool = False) -> dict[str, float]:
    """Coupled-decoupled CBMC of GOMC (Equation 15.28):
    1. k_ang candidate angles theta with weight sin(theta) exp(-beta u_bend);
    2. for the chosen theta, k_dih torsions phi with weight exp(-beta u_tors);
    3. the nonbonded energy u_ext of the grown configuration enters the acceptance W_new / W_old.
    With ignore_ext=True the third factor is left out (naive decoupled scheme)."""
    rng = np.random.default_rng(seed)
    theta, phi = 1.95, 0.0
    samples_u, samples_phi = [], []
    accepted = 0

    def ang_w(t):
        return np.sin(t) * np.exp(-beta * u_bend(t))

    for step in range(n_steps):
        th_tr = rng.uniform(TH_MIN, TH_MAX, size=k_ang); wa = ang_w(th_tr)
        th_new = float(th_tr[rng.choice(k_ang, p=wa / wa.sum())])
        ph_tr = rng.uniform(-math.pi, math.pi, size=k_dih); wd = np.exp(-beta * u_tors(ph_tr))
        ph_new = float(ph_tr[rng.choice(k_dih, p=wd / wd.sum())])
        W_new = wa.mean() * wd.mean() * (1.0 if ignore_ext else math.exp(-beta * u_ext(th_new, ph_new)))
        # old branch rebuilt with the current angles plus k - 1 fresh trials (detailed balance)
        wa_old = ang_w(np.concatenate([[theta], rng.uniform(TH_MIN, TH_MAX, size=k_ang - 1)]))
        wd_old = np.exp(-beta * u_tors(np.concatenate([[phi], rng.uniform(-math.pi, math.pi, size=k_dih - 1)])))
        W_old = wa_old.mean() * wd_old.mean() * (1.0 if ignore_ext else math.exp(-beta * u_ext(theta, phi)))
        if rng.random() < min(1.0, W_new / W_old):
            theta, phi = th_new, ph_new
            accepted += 1
        if step >= burn_in:
            samples_u.append(float(u_ext(theta, phi))); samples_phi.append(phi)

    ref = exact_trimer_distribution(beta=beta)
    edges = np.linspace(-math.pi, math.pi, 61)
    hist, _ = np.histogram(samples_phi, bins=edges)
    p_emp = (hist + 1e-9) / np.sum(hist + 1e-9)
    p_ref = ref["prob_phi"].reshape(60, -1).sum(axis=1)          # the same 60 bins
    blocks = np.array([b.mean() for b in np.array_split(np.asarray(samples_u), 20)])
    return {"mean_u_ext": float(np.mean(samples_u)), "u_ext_err": float(blocks.std(ddof=1) / math.sqrt(20)),
            "ref_u_ext": ref["mean_u_ext"], "kl_divergence": float(np.sum(p_ref * np.log(p_ref / p_emp))),
            "acceptance": accepted / n_steps, "edges": edges, "p_emp": p_emp, "p_ref": p_ref}


def gpu_cpu_speedup_model(N: float, k_trials: int, N_k: int = 1000, t_launch_us: float = 12.0, c_pair_cpu_us: float = 0.0085,
                          c_ew_cpu_us: float = 0.015, gpu_parallel_factor: float = 28.0) -> float:
    """GPU / CPU speedup per sequential MC move from Equation (15.29), including the CUDA kernel launch
    latency t_launch. The constants are illustrative, not measured."""
    work_cpu_us = c_pair_cpu_us * N * k_trials + c_ew_cpu_us * N_k
    return work_cpu_us / (t_launch_us + work_cpu_us / gpu_parallel_factor)


def main() -> None:
    cd = run_coupled_decoupled_cbmc(seed=2026)
    naive = run_coupled_decoupled_cbmc(seed=2027, ignore_ext=True)
    print("Coupled-decoupled CBMC of the flexible trimer (beta = 1)")
    print(f"  coupled-decoupled: <u_ext> = {cd['mean_u_ext']:.4f} +/- {cd['u_ext_err']:.4f} (exact {cd['ref_u_ext']:.4f})")
    print(f"    KL(phi) = {cd['kl_divergence']:.4f}, acceptance = {cd['acceptance']:.3f}")
    print(f"  naive (u_ext ignored): <u_ext> = {naive['mean_u_ext']:.4f} +/- {naive['u_ext_err']:.4f}, "
          f"KL(phi) = {naive['kl_divergence']:.4f}")
    n2 = brentq(lambda n: gpu_cpu_speedup_model(n, 2, 0) - 1.0, 1.0, 1e7)
    n16 = brentq(lambda n: gpu_cpu_speedup_model(n, 16, 0) - 1.0, 1.0, 1e7)
    print("Cost model (illustrative constants):")
    print(f"  speedup(N = 80, k = 2, no Ewald) = {gpu_cpu_speedup_model(80, 2, 0):.2f}x")
    print(f"  speedup(N = 8000, k = 16, N_k = 2000) = {gpu_cpu_speedup_model(8000, 16, 2000):.1f}x")
    print(f"  crossover N* without Ewald: {n2:.0f} molecules for k = 2 trials, {n16:.0f} for k = 16")
    print(f"  with N_k = 2000 Ewald vectors the GPU wins at any N: speedup(N = 1) = "
          f"{gpu_cpu_speedup_model(1, 16, 2000):.2f}x")
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    c = 0.5 * (cd["edges"][1:] + cd["edges"][:-1]); w = cd["edges"][1] - cd["edges"][0]
    a.plot(c, cd["p_ref"] / w, color=S.BLACK, lw=1.8, label="exact")
    a.plot(c, cd["p_emp"] / w, "o", color=S.BLUE, ms=4, mec="black", mew=0.4, label="coupled-decoupled")
    a.plot(c, naive["p_emp"] / w, "s", color=S.VERMILION, ms=4, mec="black", mew=0.4, label=r"naive ($u_{ext}$ ignored)")
    a.set_xlabel(r"torsion $\phi$"); a.set_ylabel(r"$P(\phi)$"); a.set_title("(a) torsional distribution")
    a.legend(loc="upper left", fontsize=9.5)
    NN = np.logspace(0, 4.3, 200)
    for k, nk, col, lb in ((2, 0, S.VERMILION, "$k = 2$, no Ewald"), (16, 0, S.ORANGE, "$k = 16$, no Ewald"),
                           (16, 2000, S.BLUE, "$k = 16$, $N_k = 2000$")):
        b.loglog(NN, [gpu_cpu_speedup_model(n, k, nk) for n in NN], color=col, lw=1.8, label=lb)
    b.axhline(1.0, color=S.BLACK, ls="--", lw=1.2)
    b.set_xlabel("number of molecules $N$"); b.set_ylabel("GPU/CPU speedup"); b.set_title("(b) cost model")
    b.legend(loc="upper left", fontsize=9.5)
    fig.tight_layout()
    S.save(fig, "fig_15_coupled_decoupled_cbmc")


if __name__ == "__main__":
    main()

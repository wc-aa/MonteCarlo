"""
Toolbox of Section 15.3.5: numerical verification of the intrafragment cancellation in CBMC.

A molecule of two fragments with stiff internal coordinates (U_frag,1, U_frag,2), joined by a torsion phi and
immersed in an external nonbonded field U_inter, at beta = 1. Three algorithms are compared for internal
stiffnesses k_intra = 8, 80, and 800: naive uniform insertion, exact Boltzmann quadrature, and the
fragment-based CBMC of Cassandra, Equations (15.16)-(15.19), with fragments presampled from their own
Boltzmann distribution. The script reports the interfragment energy, mu_ex from fragment Widom insertion,
the acceptance, and the relative spread of the Rosenbluth weights, and a run that counts U_frag twice.
Draws Figure 15.6 (figures/fig_15_fragment_cbmc). Usage: python toolbox_fragment_cbmc.py
"""

from __future__ import annotations

import math
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


def u_intra_fragment(q1, q2, k_intra: float = 80.0):
    """Internal energy of the two fragments (stiff deformation around q = 0)."""
    return 0.5 * k_intra * (q1 * q1 + q2 * q2)


def u_inter_fragment(q1, q2, phi):
    """Interfragment and environment energy: depends on the dihedral phi with a weak coupling to q."""
    return 1.2 * (1.0 - np.cos(phi)) + 0.6 * np.cos(2.0 * phi) + 0.4 * (q1 - q2) * np.sin(phi)


def exact_boltzmann_observables(k_intra: float = 80.0, beta: float = 1.0, nq: int = 81, nphi: int = 360) -> dict[str, float]:
    """Deterministic quadrature of <U_inter>, <U_intra>, and the excess chemical potential relative to the
    reference of ideal thermal fragments with a uniform dihedral."""
    s = 1.0 / math.sqrt(beta * k_intra)
    q = np.linspace(-7 * s, 7 * s, nq)
    phi = np.linspace(-math.pi, math.pi, nphi, endpoint=False)
    Q1, Q2, PHI = np.meshgrid(q, q, phi, indexing="ij")
    uf, ui = u_intra_fragment(Q1, Q2, k_intra), u_inter_fragment(Q1, Q2, PHI)
    w = np.exp(-beta * (uf + ui)); w0 = np.exp(-beta * uf)
    return {"mean_inter_energy": float((ui * w).sum() / w.sum()),
            "mean_intra_energy": float((uf * w).sum() / w.sum()),
            "mu_ex_exact": float(-math.log(w.sum() / w0.sum()) / beta)}


def block_error(x, n_blocks: int = 20) -> float:
    b = np.array([blk.mean() for blk in np.array_split(np.asarray(x, float), n_blocks)])
    return float(b.std(ddof=1) / math.sqrt(n_blocks))


def run_fragment_cbmc_chain(n_steps: int = 40000, kappa_dih: int = 10, k_intra: float = 80.0, beta: float = 1.0,
                            seed: int = 2026, burn_in: int = 2000, double_count: bool = False) -> dict[str, float]:
    """Cassandra fragment CBMC (Equations 15.16-15.19):
    1. the internal coordinates q1, q2 are drawn from the thermal library P_frag ~ exp(-beta U_frag);
    2. kappa_dih dihedrals are proposed and one is chosen with weight exp(-beta U_inter);
    3. the acceptance uses W_new / W_old of the interfragment weights only, because exp(-beta U_frag)
       cancels. With double_count=True the weights also include exp(-beta U_frag), the error discussed
       in the text (the fragment Boltzmann factor is then counted twice)."""
    rng = np.random.default_rng(seed)
    s = 1.0 / math.sqrt(beta * k_intra)
    q1, q2, phi = float(rng.normal(0, s)), float(rng.normal(0, s)), float(rng.uniform(-math.pi, math.pi))
    inter, intra, widom = [], [], []
    accepted = 0
    extra = (lambda a, b: math.exp(-beta * u_intra_fragment(a, b, k_intra))) if double_count else (lambda a, b: 1.0)

    for step in range(n_steps):
        q1n, q2n = float(rng.normal(0, s)), float(rng.normal(0, s))       # library (frag.dat)
        ph_new = rng.uniform(-math.pi, math.pi, size=kappa_dih)
        bw_new = np.exp(-beta * u_inter_fragment(q1n, q2n, ph_new))
        W_new = float(bw_new.mean())
        phn = float(ph_new[rng.choice(kappa_dih, p=bw_new / bw_new.sum())])
        ph_old = np.concatenate([[phi], rng.uniform(-math.pi, math.pi, size=kappa_dih - 1)])
        W_old = float(np.exp(-beta * u_inter_fragment(q1, q2, ph_old)).mean())
        if rng.random() < min(1.0, (W_new * extra(q1n, q2n)) / (W_old * extra(q1, q2))):
            q1, q2, phi = q1n, q2n, phn
            accepted += 1
        if step >= burn_in:
            widom.append(W_new)                   # ghost-insertion Rosenbluth weight (Equation 15.19)
            inter.append(float(u_inter_fragment(q1, q2, phi)))
            intra.append(float(u_intra_fragment(q1, q2, k_intra)))
    w = np.asarray(widom)
    return {"mean_inter_energy": float(np.mean(inter)), "inter_err": block_error(inter),
            "mean_intra_energy": float(np.mean(intra)), "intra_err": block_error(intra),
            "mu_ex_widom": float(-math.log(w.mean()) / beta), "mu_err": block_error(w) / (beta * w.mean()),
            "widom_rel_sd": float(w.std() / w.mean()), "acceptance": accepted / n_steps}


def naive_insertion(k_intra: float, n_samples: int = 40000, q_max: float = 1.5, beta: float = 1.0, seed: int = 7) -> dict[str, float]:
    """Naive insertion: q1, q2 uniform in [-q_max, q_max] and phi uniform, weighted by the full
    Boltzmann factor. Returns mu_ex (relative to the same ideal-fragment reference) and the relative
    standard deviation of the single-insertion weight, which measures how much the estimate degrades."""
    rng = np.random.default_rng(seed)
    q = rng.uniform(-q_max, q_max, size=(n_samples, 2))
    phi = rng.uniform(-math.pi, math.pi, size=n_samples)
    w = np.exp(-beta * (u_intra_fragment(q[:, 0], q[:, 1], k_intra) + u_inter_fragment(q[:, 0], q[:, 1], phi)))
    z_frag = 2.0 * math.pi / (beta * k_intra)                            # int exp(-beta U_frag) dq1 dq2
    w = w * (2.0 * q_max) ** 2 / z_frag
    return {"mu_ex": float(-math.log(w.mean()) / beta), "mu_err": float(w.std() / (math.sqrt(n_samples) * w.mean())),
            "rel_sd": float(w.std() / w.mean())}


def main() -> None:
    print("Fragment CBMC against exact quadrature (beta = 1, kappa_dih = 10)")
    print("  k_intra  <U_inter> sim     exact   mu_ex CBMC        exact   acc.  sd(W)/W")
    res = []
    for k, seed in ((8.0, 11), (80.0, 2026), (800.0, 13)):
        ref = exact_boltzmann_observables(k_intra=k)
        c = run_fragment_cbmc_chain(k_intra=k, seed=seed)
        nv = naive_insertion(k)
        res.append((k, ref, c, nv))
        print(f"  {k:6.0f}  {c['mean_inter_energy']:.4f}+/-{c['inter_err']:.4f} {ref['mean_inter_energy']:.4f}   "
              f"{c['mu_ex_widom']:.4f}+/-{c['mu_err']:.4f} {ref['mu_ex_exact']:.4f}  {c['acceptance']:.3f}  "
              f"{c['widom_rel_sd']:.3f}")
    print("Naive uniform insertion:")
    print("  k_intra   mu_ex naive        sd(w)/w")
    for k, ref, c, nv in res:
        print(f"  {k:6.0f}   {nv['mu_ex']:.3f} +/- {nv['mu_err']:.3f}    {nv['rel_sd']:.2f}")
    ref = exact_boltzmann_observables(k_intra=80.0)
    dc = run_fragment_cbmc_chain(k_intra=80.0, seed=2026, double_count=True)
    print("U_frag counted twice (k_intra = 80):")
    print(f"  <U_intra> = {dc['mean_intra_energy']:.4f} +/- "
          f"{dc['intra_err']:.4f}; exact {ref['mean_intra_energy']:.4f}")
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    ks = [r[0] for r in res]
    a.loglog(ks, [r[3]["rel_sd"] for r in res], "s-", color=S.VERMILION, mec="black", mew=0.5, lw=1.6, label="naive insertion")
    a.loglog(ks, [r[2]["widom_rel_sd"] for r in res], "o-", color=S.BLUE, mec="black", mew=0.5, lw=1.6, label="fragment CBMC")
    a.set_xlabel(r"internal stiffness $k_{\mathrm{intra}}$"); a.set_ylabel("relative spread of the weight")
    a.set_title("(a) spread of the insertion weights"); a.legend(loc="upper left", fontsize=10)
    a.set_xticks(ks); a.set_xticklabels([f"{k:.0f}" for k in ks])
    b.plot(ks, [r[1]["mu_ex_exact"] for r in res], "k_", ms=22, mew=2, label="quadrature")
    b.errorbar(np.array(ks) * 0.93, [r[2]["mu_ex_widom"] for r in res], yerr=[r[2]["mu_err"] for r in res], fmt="o",
               color=S.BLUE, mec="black", mew=0.5, capsize=3, label="fragment CBMC")
    b.errorbar(np.array(ks) * 1.07, [r[3]["mu_ex"] for r in res], yerr=[r[3]["mu_err"] for r in res], fmt="s",
               color=S.VERMILION, mec="black", mew=0.5, capsize=3, label="naive insertion")
    b.set_xscale("log"); b.set_xticks(ks); b.set_xticklabels([f"{k:.0f}" for k in ks])
    b.set_xlabel(r"internal stiffness $k_{\mathrm{intra}}$"); b.set_ylabel(r"$\beta\mu_{ex}$")
    b.set_title("(b) excess chemical potential"); b.legend(loc="lower left", fontsize=10)
    fig.tight_layout()
    S.save(fig, "fig_15_fragment_cbmc")


if __name__ == "__main__":
    main()

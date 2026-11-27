"""
Toolbox of Section 15.2.7: GCMC in a porous framework with BlockPockets and the absolute-excess conversion.

A periodic two-dimensional model of zeolitic channels with an isolated sodalite-type cavity reproduces the
RASPA workflow: (1) the helium void fraction by Widom integration, Equation (15.12); (2) grand canonical
chains of methane at 300 K with and without blocking of the cavity, BlockPockets (15.11); (3) the conversion
of <N_abs> into the excess loading N_ex(T, P), Equation (15.13); and (4) the isosteric heat from
fluctuations, Equation (15.14). Because guests interact only through a constant repulsion per pair inside
each compartment, the grand partition function factorizes, and <N_abs>, q_st, and phi_He are computed
exactly by quadrature; every GCMC result is compared with them. Draws Figure 15.4
(figures/fig_15_raspa_porous_gcmc). Usage: python toolbox_raspa_porous_gcmc.py
"""

from __future__ import annotations

import math
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S

from toolbox_reservoir_conventions import peng_robinson_fugacity, KB_SI

L_CELL = 20.0
POCKET_CENTER = (15.0, 15.0)
POCKET_RADIUS = 4.0
U_GG_CHANNEL_K = 45.0     # constant guest-guest repulsion per pair in the channel (K)
U_GG_POCKET_K = 120.0     # constant guest-guest repulsion per pair in the cavity (K)
U_CUT_K = 1.0e4           # insertions with U_GH above this value are not attempted


def _periodic_dist(x, y, cx, cy, L=L_CELL):
    dx = (x - cx + 0.5 * L) % L - 0.5 * L
    dy = (y - cy + 0.5 * L) % L - 0.5 * L
    return np.sqrt(dx * dx + dy * dy)


def host_guest_potential_K(x, y, L: float = L_CELL):
    """Guest-host field U_GH / k_B (K) of a channel along z through (7, 7) and an isolated cavity
    through (15, 15). Vectorized in x and y."""
    r_c = _periodic_dist(x, y, 7.0, 7.0, L)
    r_p = _periodic_dist(x, y, *POCKET_CENTER, L)
    u_chan = np.where(r_c < 4.2, -1450.0 * np.cos(0.5 * np.pi * r_c / 4.2) ** 2, 2.5e4 * ((r_c - 4.2) ** 2 + 0.2))
    u_pock = np.where(r_p < 3.2, -1650.0 * np.cos(0.5 * np.pi * r_p / 3.2) ** 2, 2.5e4)
    return np.minimum(u_chan, u_pock)


def in_pocket(x, y, L: float = L_CELL):
    """Geometric BlockPockets condition (Equation 15.11)."""
    return _periodic_dist(x, y, *POCKET_CENTER, L) < POCKET_RADIUS


def helium_probe_K(u_ch4):
    """Helium probe: 8 % of the methane well, the same steric repulsion."""
    return np.where(u_ch4 < 0.0, 0.08 * u_ch4, u_ch4)


def _grid(n: int = 2000):
    g = (np.arange(n) + 0.5) * L_CELL / n
    X, Y = np.meshgrid(g, g, indexing="ij")
    return X, Y, (L_CELL / n) ** 2


def helium_void_fraction(T_he: float = 298.0, block_pockets: bool = True, n: int = 2000) -> float:
    """phi_He by quadrature of Equation (15.12) (the field does not depend on z)."""
    X, Y, dA = _grid(n)
    u = helium_probe_K(host_guest_potential_K(X, Y))
    w = np.where(u < 80.0 * T_he, np.exp(-np.minimum(u, 80.0 * T_he) / T_he), 0.0)
    if block_pockets:
        w = np.where(in_pocket(X, Y), 0.0, w)
    return float(w.sum() * dA / L_CELL ** 2)


def compartment_integrals(T: float, n: int = 2000) -> dict[str, tuple[float, float]]:
    """For each compartment: I = int exp(-U_GH/T) d^3r over the allowed region (A^3) and the mean
    U_GH of a single guest in it (K)."""
    X, Y, dA = _grid(n)
    u = host_guest_potential_K(X, Y)
    ok = u < U_CUT_K
    w = np.where(ok, np.exp(-np.where(ok, u, 0.0) / T), 0.0)
    out = {}
    for name, mask in (("channel", ~in_pocket(X, Y)), ("pocket", in_pocket(X, Y))):
        wm = w * mask
        I = float(wm.sum() * dA * L_CELL)
        out[name] = (I, float((wm * u).sum() / wm.sum()) if wm.sum() > 0 else 0.0)
    return out


def exact_reference(P_bar: float, T: float = 300.0, block_pockets: bool = True, integrals=None) -> dict[str, float]:
    """Exact <N_abs>, N_ex, and q_st of the model (Equations 15.13-15.14)."""
    eos = peng_robinson_fugacity(T=T, P_pa=P_bar * 1.0e5)
    z = eos["f_pa"] / (KB_SI * T) * 1.0e-30
    integ = integrals or compartment_integrals(T)
    moments = []
    for name, ugg in (("channel", U_GG_CHANNEL_K), ("pocket", U_GG_POCKET_K)):
        I, ubar = integ[name]
        if name == "pocket" and block_pockets:
            moments.append((0.0, 0.0, 0.0, 0.0, 0.0)); continue
        n = np.arange(0, 200)
        logw = n * math.log(z * I) - np.array([math.lgamma(k + 1) for k in n]) - ugg * n * (n - 1) / (2 * T)
        p = np.exp(logw - logw.max()); p /= p.sum()
        U_n = n * ubar + 0.5 * ugg * n * (n - 1)          # <U | n> in this compartment
        moments.append(((p * n).sum(), (p * n * n).sum(), (p * U_n).sum(), (p * U_n * n).sum(), 0.0))
    (n1, nn1, u1, un1, _), (n2, nn2, u2, un2, _) = moments
    N = n1 + n2
    varN = (nn1 - n1 ** 2) + (nn2 - n2 ** 2)
    UN = un1 + u1 * n2 + u2 * n1 + un2
    cov = UN - (u1 + u2) * N
    V_he = helium_void_fraction(block_pockets=block_pockets) * L_CELL ** 3
    return {"N_abs": N, "N_ex": N - eos["rho_num_ang3"] * V_he, "q_st_K": T - cov / varN, "V_he": V_he,
            "rho_bulk": eos["rho_num_ang3"], "z": z}


def q_st_infinite_dilution(T: float = 300.0, block_pockets: bool = True, integrals=None) -> float:
    """q_st(N -> 0) = k_B T - <U e^{-beta U}> / <e^{-beta U}> over the accessible region (K)."""
    integ = integrals or compartment_integrals(T)
    Ic, uc = integ["channel"]; Ip, up = integ["pocket"]
    if block_pockets:
        return T - uc
    return T - (Ic * uc + Ip * up) / (Ic + Ip)


def run_porous_gcmc(
    P_bar: float,
    T: float = 300.0,
    block_pockets: bool = True,
    n_steps: int = 200000,
    burn_in: int = 20000,
    seed: int = 2026,
) -> dict[str, float]:
    """GCMC of methane in the model framework (insertion and deletion with equal probability)."""
    rng = np.random.default_rng(seed)
    V_cell = L_CELL ** 3
    eos = peng_robinson_fugacity(T=T, P_pa=P_bar * 1.0e5)
    z_ang3 = (eos["f_pa"] / (KB_SI * T)) * 1.0e-30
    u_gh_list: list[float] = []
    pocket_flags: list[bool] = []
    n_pock = 0
    u_gh_sum = 0.0
    N_trace, U_trace = [], []

    for step in range(n_steps):
        n_curr = len(u_gh_list)
        n_chan = n_curr - n_pock
        if rng.random() < 0.5:
            x, y = rng.uniform(0.0, L_CELL, size=2)          # z is irrelevant for this field
            pk = bool(in_pocket(x, y))
            if not (block_pockets and pk):
                u_gh = float(host_guest_potential_K(x, y))
                if u_gh < U_CUT_K:
                    dU = u_gh + (U_GG_POCKET_K * n_pock if pk else U_GG_CHANNEL_K * n_chan)
                    if rng.random() < z_ang3 * V_cell / (n_curr + 1) * math.exp(-dU / T):
                        u_gh_list.append(u_gh); pocket_flags.append(pk)
                        n_pock += pk; u_gh_sum += u_gh
        elif n_curr > 0:
            idx = int(rng.integers(0, n_curr))
            pk = pocket_flags[idx]
            dU = -u_gh_list[idx] - (U_GG_POCKET_K * (n_pock - 1) if pk else U_GG_CHANNEL_K * (n_chan - 1))
            if rng.random() < n_curr / (z_ang3 * V_cell) * math.exp(-dU / T):
                u_gh_sum -= u_gh_list[idx]; n_pock -= pk
                u_gh_list[idx] = u_gh_list[-1]; pocket_flags[idx] = pocket_flags[-1]
                u_gh_list.pop(); pocket_flags.pop()
        if step >= burn_in:
            n = len(u_gh_list); nc = n - n_pock
            N_trace.append(n)
            U_trace.append(u_gh_sum + 0.5 * U_GG_CHANNEL_K * nc * (nc - 1) + 0.5 * U_GG_POCKET_K * n_pock * (n_pock - 1))

    N_arr, U_arr = np.asarray(N_trace, float), np.asarray(U_trace, float)

    def q_st(Na, Ua):
        var_N = Na.var()
        return T - (np.mean(Ua * Na) - Ua.mean() * Na.mean()) / var_N

    nb = 20
    Nb, Ub = np.array_split(N_arr, nb), np.array_split(U_arr, nb)
    block_N = np.array([b.mean() for b in Nb])
    jack = np.array([q_st(np.concatenate(Nb[:k] + Nb[k + 1:]), np.concatenate(Ub[:k] + Ub[k + 1:])) for k in range(nb)])
    return {
        "N_abs": float(N_arr.mean()),
        "N_abs_err": float(block_N.std(ddof=1) / math.sqrt(nb)),
        "q_st_K": float(q_st(N_arr, U_arr)),
        "q_st_err": float(math.sqrt((nb - 1) / nb * np.sum((jack - jack.mean()) ** 2))),
    }


def main() -> None:
    T = 300.0
    integ = compartment_integrals(T)
    phi_he = helium_void_fraction(block_pockets=True)
    rng = np.random.default_rng(7)
    pts = rng.uniform(0.0, L_CELL, size=(200000, 2))
    u = helium_probe_K(host_guest_potential_K(pts[:, 0], pts[:, 1]))
    w = np.where(in_pocket(pts[:, 0], pts[:, 1]) | (u >= 80 * 298.0), 0.0, np.exp(-np.minimum(u, 80 * 298.0) / 298.0))
    print(f"Helium void fraction (BlockPockets): quadrature {phi_he:.4f};")
    print(f"  Widom check with 2e5 points {w.mean():.4f} +/- {w.std() / math.sqrt(len(w)):.4f}")
    print("GCMC of methane at 300 K, 200 000 steps, block errors; exact model values:")
    print("  P (bar)  Block   <N_abs> sim       exact   N_ex   q_st sim (K)    exact")
    rows = []
    for P_bar, bp, seed in ((5.0, True, 1), (5.0, False, 2), (1.0, True, 3), (25.0, True, 4), (100.0, True, 5), (300.0, True, 6)):
        sim = run_porous_gcmc(P_bar, T=T, block_pockets=bp, seed=seed)
        ex = exact_reference(P_bar, T, bp, integ)
        rows.append((P_bar, bp, sim, ex))
        print(f"  {P_bar:6.0f}  {'yes' if bp else 'no':>5}  {sim['N_abs']:6.3f} +/- {sim['N_abs_err']:.3f}  {ex['N_abs']:6.3f}  "
              f"{ex['N_ex']:5.3f}  {sim['q_st_K']:6.1f} +/- {sim['q_st_err']:4.1f}  {ex['q_st_K']:6.1f}")
    Ps = np.array([1, 2, 5, 10, 25, 50, 75, 100, 150, 200, 300], float)
    nex = np.array([exact_reference(p, T, True, integ)["N_ex"] for p in Ps])
    print("Exact excess isotherm with BlockPockets (bar: molecules per cell):")
    print("  " + "  ".join(f"{p:.0f}:{v:.3f}" for p, v in zip(Ps[:6], nex[:6])))
    print("  " + "  ".join(f"{p:.0f}:{v:.3f}" for p, v in zip(Ps[6:], nex[6:])))
    k = int(np.argmax(nex))
    print(f"Maximum of N_ex near {Ps[k]:.0f} bar; q_st at infinite dilution = "
          f"{q_st_infinite_dilution(T, True, integ):.1f} K")
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    pp = np.logspace(-0.5, np.log10(300), 80)
    exs = [exact_reference(p, T, True, integ) for p in pp]
    a.semilogx(pp, [e["N_abs"] for e in exs], color=S.BLUE, lw=1.8, label=r"$\langle N_{abs}\rangle$, exact")
    a.semilogx(pp, [e["N_ex"] for e in exs], color=S.GREEN, lw=1.8, ls="--", label=r"$N_{ex}$, exact")
    sel = [r for r in rows if r[1]]
    a.errorbar([r[0] for r in sel], [r[2]["N_abs"] for r in sel], yerr=[r[2]["N_abs_err"] for r in sel], fmt="o",
               color=S.BLUE, mec="black", mew=0.5, capsize=3, label="GCMC, BlockPockets")
    nb = [r for r in rows if not r[1]][0]
    a.errorbar([nb[0]], [nb[2]["N_abs"]], yerr=[nb[2]["N_abs_err"]], fmt="s", color=S.VERMILION, mec="black", mew=0.5,
               capsize=3, label="GCMC, cavity not blocked")
    a.set_xlabel("pressure (bar)"); a.set_ylabel("molecules per cell"); a.set_title("(a) absolute and excess loading")
    a.legend(loc="upper left", fontsize=9.5)
    b.semilogx(pp, [e["q_st_K"] for e in exs], color=S.BLUE, lw=1.8, label="exact")
    b.errorbar([r[0] for r in sel], [r[2]["q_st_K"] for r in sel], yerr=[r[2]["q_st_err"] for r in sel], fmt="o",
               color=S.BLUE, mec="black", mew=0.5, capsize=3, label="GCMC fluctuations")
    b.set_xlabel("pressure (bar)"); b.set_ylabel(r"$q_{st}$ (K)"); b.set_title("(b) isosteric heat")
    b.legend(loc="lower left", fontsize=10)
    fig.tight_layout()
    S.save(fig, "fig_15_raspa_porous_gcmc")


if __name__ == "__main__":
    main()

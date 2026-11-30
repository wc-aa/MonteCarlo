"""
Toolbox of Section 15.7.5: a frozen-configuration energy auditor and a correlated-series analyzer.

Rung 1: for a frozen configuration of three charged diatomic molecules in a periodic box, the seven terms of
Equation (15.37) are computed separately, including the real- and reciprocal-space Ewald sums and the
self-interaction and intramolecular-exclusion corrections (15.38); the Ewald total is checked for
independence of the splitting parameter, and three engines with different conventions (no tail correction,
shifted LJ, exclusion not subtracted) are diagnosed automatically. Rung 3: two correlated series that start
far from equilibrium are analyzed for burn-in, tau_int, N_eff (15.39), the blocking curve, and the
compatibility statistic Z_cross (15.40). Draws Figure 15.13 (figures/fig_15_frozen_energy_audit).
Usage: python toolbox_frozen_energy_audit.py
"""

from __future__ import annotations

import math
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S

FE_KELVIN_ANG = 167100.95  # e^2 / (4 pi eps_0 k_B), K A / e^2


def minimum_image(vec: np.ndarray, box_L: float) -> np.ndarray:
    return (vec + 0.5 * box_L) % box_L - 0.5 * box_L


def frozen_config_energy_audit(mol_coords, mol_charges, eps_K: float = 98.0, sigma_ang: float = 3.6, box_L: float = 24.0,
                               r_cut: float = 10.0, alpha_ew: float = 0.28, k_max: int = 10, lj_shift: bool = False) -> dict:
    """Term-by-term decomposition of U / k_B (K) of a frozen configuration of polyatomic molecules into the
    seven terms of Equation (15.37). lj_shift=True reproduces an engine that shifts the LJ potential at r_c."""
    V = box_L ** 3
    u_lj_sr = u_coul_real = u_intra = u_bonded = 0.0
    pos, q = [], []
    for coords, charges in zip(mol_coords, mol_charges):
        for a in range(len(coords)):
            pos.append(coords[a]); q.append(float(charges[a]))
            for b in range(a + 1, len(coords)):
                r = float(np.linalg.norm(coords[a] - coords[b]))
                if b == a + 1:
                    u_bonded += 0.5 * 25000.0 * (r - 1.45) ** 2                 # harmonic bond
                u_intra -= FE_KELVIN_ANG * charges[a] * charges[b] * math.erf(alpha_ew * r) / r   # Equation 15.38
    sr6c = (sigma_ang / r_cut) ** 6
    u_cut = 4.0 * eps_K * (sr6c * sr6c - sr6c)
    for m1 in range(len(mol_coords)):
        for m2 in range(m1 + 1, len(mol_coords)):
            for a, ra in enumerate(mol_coords[m1]):
                for b, rb in enumerate(mol_coords[m2]):
                    r = float(np.linalg.norm(minimum_image(ra - rb, box_L)))
                    if r < r_cut:
                        sr6 = (sigma_ang / r) ** 6
                        u_lj_sr += 4.0 * eps_K * (sr6 * sr6 - sr6) - (u_cut if lj_shift else 0.0)
                        u_coul_real += FE_KELVIN_ANG * mol_charges[m1][a] * mol_charges[m2][b] * math.erfc(alpha_ew * r) / r
    n_sites = len(pos)
    sr3c = (sigma_ang / r_cut) ** 3
    u_lj_tail = (8.0 * math.pi * n_sites ** 2 / (3.0 * V)) * eps_K * sigma_ang ** 3 * (sr3c ** 3 / 3.0 - sr3c)
    q_arr, pos_arr = np.asarray(q), np.asarray(pos)
    u_self = -(alpha_ew / math.sqrt(math.pi)) * FE_KELVIN_ANG * float(np.sum(q_arr ** 2))
    n = np.arange(-k_max, k_max + 1)
    NX, NY, NZ = np.meshgrid(n, n, n, indexing="ij")
    sel = (NX ** 2 + NY ** 2 + NZ ** 2 > 0) & (NX ** 2 + NY ** 2 + NZ ** 2 <= k_max ** 2)
    kv = (2.0 * math.pi / box_L) * np.stack([NX[sel], NY[sel], NZ[sel]], axis=1).astype(float)
    k2 = np.sum(kv * kv, axis=1)
    phase = pos_arr @ kv.T
    S2 = (q_arr @ np.cos(phase)) ** 2 + (q_arr @ np.sin(phase)) ** 2
    u_recip = float(np.sum((2.0 * math.pi * FE_KELVIN_ANG / V) * np.exp(-k2 / (4.0 * alpha_ew ** 2)) / k2 * S2))
    comp = {"U_LJ_SR": u_lj_sr, "U_LJ_tail": u_lj_tail, "U_Coul_real": u_coul_real, "U_Coul_recip": u_recip,
            "U_Coul_self": u_self, "U_Coul_intra_excl": u_intra, "U_bonded": u_bonded}
    return {"U_total": float(sum(comp.values())), "components": comp,
            "U_Coul": u_coul_real + u_recip + u_self + u_intra, "n_pairs_in_cut_shift": u_cut}


def diagnose_discrepancy(ref: dict, total_other: float, ref_shifted_total: float, tol: float = 1e-6) -> str:
    """Rung 1 diagnosis: which convention difference explains the total of another engine."""
    c = ref["components"]
    candidates = {
        "same Hamiltonian": ref["U_total"],
        "tail correction omitted": ref["U_total"] - c["U_LJ_tail"],
        "intramolecular Ewald exclusion not subtracted": ref["U_total"] - c["U_Coul_intra_excl"],
        "self-interaction not subtracted": ref["U_total"] - c["U_Coul_self"],
        "shifted LJ potential at r_c": ref_shifted_total,
    }
    hits = [k for k, v in candidates.items() if abs(v - total_other) < tol * max(1.0, abs(v))]
    return ", ".join(hits) if hits else "not one of the known conventions"


def integrated_autocorrelation(series, c_window: float = 6.0) -> float:
    """tau_int = 1/2 + sum_t rho(t) with Sokal's automatic window (stop at the first M >= c tau_int(M))."""
    x = np.asarray(series, float) - np.mean(series)
    n = len(x)
    f = np.fft.rfft(np.concatenate([x, np.zeros(n)]))
    acf = np.fft.irfft(f * np.conj(f))[:n] / np.arange(n, 0, -1)
    rho = acf / acf[0]
    tau = 0.5
    for M in range(1, n // 2):
        tau += rho[M]
        if M >= c_window * tau:
            break
    return float(tau)


def block_error(series, n_blocks: int = 25) -> float:
    x = np.asarray(series, float)
    b = x[: (len(x) // n_blocks) * n_blocks].reshape(n_blocks, -1).mean(axis=1)
    return float(b.std(ddof=1) / math.sqrt(n_blocks))


def flyvbjerg_petersen(series) -> list[tuple[int, float]]:
    """Blocking curve: standard error of the mean after k successive halvings (block length 2^k)."""
    x = np.asarray(series, float); out = []; k = 0
    while len(x) >= 32:
        out.append((2 ** k, float(x.std(ddof=1) / math.sqrt(len(x)))))
        x = 0.5 * (x[: len(x) // 2 * 2:2] + x[1: len(x) // 2 * 2:2]); k += 1
    return out


def detect_burn_in(series, step: int = 50) -> int:
    """MSER rule: the burn-in d minimizes the squared standard error of the mean of the remaining data."""
    x = np.asarray(series, float); best, d_best = math.inf, 0
    for d in range(0, len(x) // 2, step):
        y = x[d:]; v = y.var() / len(y)
        if v < best:
            best, d_best = v, d
    return d_best


def cross_code_statistical_test(series_code1, series_code2, n_blocks: int = 25) -> dict[str, float]:
    """Inter-code compatibility statistic Z_cross of Equation (15.40)."""
    m1, m2 = float(np.mean(series_code1)), float(np.mean(series_code2))
    e1, e2 = block_error(series_code1, n_blocks), block_error(series_code2, n_blocks)
    t1, t2 = integrated_autocorrelation(series_code1), integrated_autocorrelation(series_code2)
    return {"mean_1": m1, "mean_2": m2, "err_1": e1, "err_2": e2, "tau_int_1": t1, "tau_int_2": t2,
            "N_eff_1": len(series_code1) / (2 * t1), "N_eff_2": len(series_code2) / (2 * t2),
            "Z_cross": abs(m1 - m2) / math.hypot(e1, e2)}


def main() -> None:
    mol1 = np.array([[2.0, 2.0, 2.0], [3.46, 2.0, 2.0]])
    mol2 = np.array([[6.2, 2.5, 2.1], [7.65, 2.5, 2.1]])
    mol3 = np.array([[12.0, 14.0, 9.0], [12.9, 15.1, 9.3]])
    q = np.array([0.35, -0.35])
    mols, charges = [mol1, mol2, mol3], [q, q, q]
    ref = frozen_config_energy_audit(mols, charges)
    print("Rung 1 - terms of Equation (15.37), K:")
    for k, v in ref["components"].items():
        print(f"  {k:18s} {v:14.4f}")
    print(f"  {'U_total':18s} {ref['U_total']:14.4f}")
    alt = frozen_config_energy_audit(mols, charges, alpha_ew=0.34, k_max=12)
    print(f"  Ewald: U_Coul = {ref['U_Coul']:.4f} K (alpha = 0.28), {alt['U_Coul']:.4f} K (alpha = 0.34)")
    old = frozen_config_energy_audit(mols, charges, k_max=4)
    print(f"  with k_max = 4: U_Coul = {old['U_Coul']:.4f} K (error {old['U_Coul'] - ref['U_Coul']:+.4f} K)")
    shifted = frozen_config_energy_audit(mols, charges, lj_shift=True)["U_total"] - ref["components"]["U_LJ_tail"]
    c = ref["components"]
    for label, other in (("engine B: no tail correction", ref["U_total"] - c["U_LJ_tail"]),
                         ("engine C: shifted LJ, no tail", shifted),
                         ("engine D: exclusion not subtracted", ref["U_total"] - c["U_Coul_intra_excl"])):
        print(f"  {label}: U = {other:.4f} K")
        print(f"    diagnosis: {diagnose_discrepancy(ref, other, shifted)}")
    rng = np.random.default_rng(2026)
    phi = 0.82
    tau_exact = 0.5 + phi / (1.0 - phi)

    def ar1(n, start):
        s = np.empty(n); s[0] = start
        for t in range(1, n):
            s[t] = phi * s[t - 1] + rng.normal()
        return s + 15.0

    s1, s2 = ar1(8000, 25.0), ar1(8000, -25.0)
    d1, d2 = detect_burn_in(s1), detect_burn_in(s2)
    st = cross_code_statistical_test(s1[d1:], s2[d2:])
    print(f"Rung 3 - burn-in detected at {d1} and {d2} steps")
    print(f"  tau_int = {st['tau_int_1']:.2f} and {st['tau_int_2']:.2f} (exact {tau_exact:.2f}); "
          f"N_eff = {st['N_eff_1']:.0f}, {st['N_eff_2']:.0f}")
    fp = flyvbjerg_petersen(s1[d1:])[:9]
    print("  blocking curve (block length: standard error):")
    print("  " + ", ".join(f"{b}: {e:.4f}" for b, e in fp[:5]))
    print("  " + ", ".join(f"{b}: {e:.4f}" for b, e in fp[5:]))
    print(f"  means {st['mean_1']:.3f} +/- {st['err_1']:.3f} and {st['mean_2']:.3f} +/- {st['err_2']:.3f}: "
          f"Z_cross = {st['Z_cross']:.2f}")
    bad = cross_code_statistical_test(s1[d1:], s2[d2:] + 0.6)
    print(f"  same pair, code 2 shifted by 0.6 (another Hamiltonian): Z_cross = {bad['Z_cross']:.2f}")
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    names = list(c.keys()); vals = [c[n] for n in names]
    y = np.arange(len(names))
    a.barh(y, vals, color=[S.BLUE if v >= 0 else S.VERMILION for v in vals])
    a.set_xscale("symlog", linthresh=10.0); a.set_yticks(y, [n.replace("_", " ") for n in names], fontsize=10)
    a.invert_yaxis(); a.axvline(0, color=S.BLACK, lw=0.8)
    a.set_xlabel("energy (K), symmetric log scale"); a.set_title("(a) terms of Equation (15.37)")
    a.grid(axis="y", visible=False)
    bl = [x[0] for x in fp]; er = [x[1] for x in fp]
    b.semilogx(bl, er, "o-", color=S.BLUE, mec="black", mew=0.5, lw=1.6, base=2, label="block estimate")
    b.axhline(np.std(s1[d1:], ddof=1) * np.sqrt(2 * tau_exact / len(s1[d1:])), color=S.GREEN, ls="--", lw=1.4,
              label=r"$\sigma\sqrt{2\tau_{\mathrm{int}}/M}$, exact $\tau_{\mathrm{int}}$")
    b.axhline(er[0], color=S.VERMILION, ls=":", lw=1.6, label="naive (independent records)")
    b.set_xlabel("block length"); b.set_ylabel("standard error of the mean"); b.set_ylim(0, 0.075)
    b.set_title("(b) blocking curve, series 1"); b.legend(loc="lower right", fontsize=9.5)
    fig.tight_layout()
    S.save(fig, "fig_15_frozen_energy_audit")


if __name__ == "__main__":
    main()

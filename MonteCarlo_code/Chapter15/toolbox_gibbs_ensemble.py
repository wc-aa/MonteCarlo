"""
Toolbox of Section 15.4.5: a Gibbs-ensemble engine with a Towhee-style cumulative selector.

GEMC-NVT governed by Equations (15.21)-(15.25): the cumulative-probability ladder of towhee_input is decoded
into move probabilities (pmvol, pm2boxcbswap, pmcb, pmtracm, pmrotate), and the run alternates logarithmic
volume steps ln(V_I/V_II) and interbox transfers. Each box holds the mean-field van der Waals fluid, whose
partition function Q(N, V) = (V - N b)^N exp(a N^2/(V T))/N! depends only on N and V, so that the transfer
needs no trial positions and the model has an exact coexistence curve (Maxwell construction). Starting from
boxes out of equilibrium at T = 0.95 (T_c = 1.25), the script compares densities, pressures, and chemical
potentials with the exact coexistence point. Draws Figure 15.7 (figures/fig_15_gibbs_ensemble).
Usage: python toolbox_gibbs_ensemble.py
"""

from __future__ import annotations

import math
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S
from scipy.optimize import brentq

A_VDW, B_COVOL = 1.35, 0.32


def decode_towhee_cumulative_probs(cum_probs: list[float]) -> np.ndarray:
    """Converts the cumulative-probability vector of towhee_input (for example pmvol, pm2boxcbswap,
    pmcb, pmtracm, pmrotate) into the individual probabilities p_m = P_m - P_{m-1} (Equation 15.25),
    checking that it is nondecreasing and ends at 1.
    """
    arr = np.asarray(cum_probs, dtype=float)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("The cumulative-probability vector cannot be empty.")
    if np.any(np.diff(arr) < -1e-12) or arr[0] < 0.0 or abs(arr[-1] - 1.0) > 1e-9:
        raise ValueError("Invalid Towhee cumulative probabilities: they must increase and end at 1.0.")
    prev = np.concatenate([[0.0], arr[:-1]])
    return arr - prev


def log_q(N: int, V: float, T: float, a: float = A_VDW, b: float = B_COVOL) -> float:
    """ln Q(N, V, T) of the mean-field van der Waals fluid (-inf outside V > N b)."""
    vf = V - N * b
    if vf <= 0.0:
        return -math.inf
    return N * math.log(vf) - math.lgamma(N + 1) + a * N * N / (V * T)


def pressure(N: int, V: float, T: float, a: float = A_VDW, b: float = B_COVOL) -> float:
    """P = N T / (V - N b) - a (N / V)^2."""
    return N * T / (V - N * b) - a * (N / V) ** 2


def widom_weight(N: int, V: float, T: float) -> float:
    """Exact Widom insertion weight Q(N+1, V, T) / Q(N, V, T); mu = -T ln <weight>."""
    return math.exp(log_q(N + 1, V, T) - log_q(N, V, T))


def exact_coexistence(T: float, a: float = A_VDW, b: float = B_COVOL) -> dict[str, float]:
    """Maxwell construction of the mean-field model: equal P and mu in the two phases."""
    P = lambda r: r * T / (1 - r * b) - a * r * r
    mu = lambda r: T * math.log(r / (1 - r * b)) + T * r * b / (1 - r * b) - 2 * a * r
    rs = np.linspace(1e-6, 1 / b - 1e-6, 200001)
    dp = np.diff(P(rs))
    i = np.where(np.diff(np.sign(dp)) != 0)[0]
    r1, r2 = rs[i[0] + 1], rs[i[1] + 1]             # spinodal densities
    # lower bracket of the vapor root: P(r) < r T, so P(p/(10T)) < p/10 < p for any p > 0
    # (a fixed bracket of 1e-14 fails for 1 < T < ~1.06, where P(r2) < 0 and p can be ~1e-14)
    roots = lambda p: (brentq(lambda r: P(r) - p, p / (10.0 * T), r1), brentq(lambda r: P(r) - p, r2, 1 / b - 1e-14))
    p_sat = brentq(lambda p: mu(roots(p)[1]) - mu(roots(p)[0]), max(P(r2), 0.0) + 1e-14, P(r1) - 1e-14)
    rv, rl = roots(p_sat)
    return {"rho_vapor": rv, "rho_liquid": rl, "P": p_sat, "mu": mu(rv)}


def block_error(series, n_blocks: int = 20) -> float:
    blocks = np.array([blk.mean() for blk in np.array_split(np.asarray(series, dtype=float), n_blocks)])
    return float(blocks.std(ddof=1) / np.sqrt(n_blocks))


def run_gibbs_ensemble_coexistence(
    N_tot: int = 400,
    V_tot: float = 1000.0,
    T: float = 0.95,
    n_cycles: int = 20000,
    n_equil: int = 4000,
    seed: int = 2026,
) -> dict[str, float]:
    """GEMC-NVT with a coupled volume move in ln(V_I / V_II) (Equation 15.22) and interbox transfers
    (Equation 15.23), starting from two boxes out of mechanical and chemical equilibrium.
    Each cycle has 20 moves chosen with a Towhee-style cumulative selector."""
    rng = np.random.default_rng(seed)
    cum_probs = [0.15, 1.00]         # pmvol (volume, 15 %), pm2boxcbswap (interbox transfer, 85 %)
    N1, V1 = int(0.72 * N_tot), 0.30 * V_tot
    N2, V2 = N_tot - N1, V_tot - V1
    s = {k: [] for k in ("rho_l", "rho_v", "P_l", "P_v", "w_l", "w_v")}

    def log_weight(n1, v1, n2, v2):
        return log_q(n1, v1, T) + log_q(n2, v2, T)

    for cycle in range(n_cycles):
        for _ in range(20):
            u = rng.random()
            if u <= cum_probs[0]:
                # coupled volume change in ln(V1/V2); Jacobian V1 V2 (Equation 15.22)
                ln_ratio = math.log(V1 / V2) + float(rng.uniform(-0.08, 0.08))
                V1n = V_tot * math.exp(ln_ratio) / (1.0 + math.exp(ln_ratio))
                V2n = V_tot - V1n
                log_acc = (log_weight(N1, V1n, N2, V2n) - log_weight(N1, V1, N2, V2)
                           + math.log((V1n * V2n) / (V1 * V2)))
                if math.log(rng.random()) < min(0.0, log_acc):
                    V1, V2 = V1n, V2n
            else:
                # interbox transfer; direction with probability 1/2, empty source rejected
                if rng.random() < 0.5:
                    if N2 == 0:
                        continue
                    n1n, n2n = N1 + 1, N2 - 1
                else:
                    if N1 == 0:
                        continue
                    n1n, n2n = N1 - 1, N2 + 1
                log_acc = log_weight(n1n, V1, n2n, V2) - log_weight(N1, V1, N2, V2)
                if math.log(rng.random()) < min(0.0, log_acc):
                    N1, N2 = n1n, n2n
        if cycle >= n_equil:
            # label the boxes by density (they may exchange roles)
            (nl, vl), (nv, vv) = sorted([(N1, V1), (N2, V2)], key=lambda x: -x[0] / x[1])
            s["rho_l"].append(nl / vl); s["rho_v"].append(nv / vv)
            s["P_l"].append(pressure(nl, vl, T)); s["P_v"].append(pressure(nv, vv, T))
            s["w_l"].append(widom_weight(nl, vl, T)); s["w_v"].append(widom_weight(nv, vv, T))

    out = {"trace_rho_l": np.asarray(s["rho_l"]), "trace_rho_v": np.asarray(s["rho_v"])}
    for k in ("rho_l", "rho_v", "P_l", "P_v"):
        out[k] = float(np.mean(s[k])); out[k + "_err"] = block_error(s[k])
    for k in ("w_l", "w_v"):
        w = np.asarray(s[k]); m = w.mean()
        out["mu_" + k[2]] = -T * math.log(m)
        out["mu_" + k[2] + "_err"] = T * block_error(w) / m
    return out


def main() -> None:
    probs = decode_towhee_cumulative_probs([0.01, 0.30, 0.50, 0.75, 1.00])
    print("Decoded towhee_input probabilities")
    print("  (pmvol, pm2boxcbswap, pmcb, pmtracm, pmrotate):")
    print("  " + "  ".join(f"{p:.2f}" for p in probs))
    T = 0.95
    ex = exact_coexistence(T)
    g = run_gibbs_ensemble_coexistence(T=T)
    print(f"GEMC-NVT of the mean-field fluid at T = {T} (T_c = {8 * A_VDW / (27 * B_COVOL):.3f})")
    print(f"  rho_liquid = {g['rho_l']:.4f} +/- {g['rho_l_err']:.4f}   exact {ex['rho_liquid']:.4f}")
    print(f"  rho_vapor  = {g['rho_v']:.4f} +/- {g['rho_v_err']:.4f}   exact {ex['rho_vapor']:.4f}")
    print(f"  P_liquid   = {g['P_l']:.4f} +/- {g['P_l_err']:.4f}   P_vapor = {g['P_v']:.4f} +/- {g['P_v_err']:.4f}")
    print(f"  exact P = {ex['P']:.4f}")
    print(f"  mu_liquid  = {g['mu_l']:.4f} +/- {g['mu_l_err']:.4f}   mu_vapor = {g['mu_v']:.4f} +/- {g['mu_v_err']:.4f}")
    print(f"  exact mu = {ex['mu']:.4f}")
    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    t = np.arange(len(g["trace_rho_l"]))
    a.plot(t, g["trace_rho_l"], color=S.BLUE, lw=0.8, label="liquid box")
    a.plot(t, g["trace_rho_v"], color=S.VERMILION, lw=0.8, label="vapor box")
    a.axhline(ex["rho_liquid"], color=S.BLACK, ls="--", lw=1.2); a.axhline(ex["rho_vapor"], color=S.BLACK, ls="--", lw=1.2,
                                                                     label="exact coexistence")
    a.set_xlabel("recorded sample"); a.set_ylabel(r"density $\rho$"); a.set_title("(a) densities of the two boxes")
    a.legend(loc="center right", fontsize=10)
    rho = np.linspace(0.05, 2.6, 400)
    for TT, col in ((0.95, S.BLUE), (1.25, S.GREY)):
        b.plot(rho, rho * TT / (1 - rho * B_COVOL) - A_VDW * rho ** 2, color=col, lw=1.6, label=f"$T = {TT}$")
    b.plot([ex["rho_vapor"], ex["rho_liquid"]], [ex["P"], ex["P"]], "k--", lw=1.2, label="Maxwell construction")
    b.errorbar([g["rho_v"], g["rho_l"]], [g["P_v"], g["P_l"]], xerr=[g["rho_v_err"], g["rho_l_err"]],
               yerr=[g["P_v_err"], g["P_l_err"]], fmt="o", color=S.VERMILION, mec="black", mew=0.5, capsize=3, label="GEMC")
    b.set_ylim(-0.4, 0.8); b.set_xlabel(r"density $\rho$"); b.set_ylabel("pressure $P$")
    b.set_title("(b) van der Waals isotherm"); b.legend(loc="upper left", fontsize=9.5)
    fig.tight_layout()
    S.save(fig, "fig_15_gibbs_ensemble")


if __name__ == "__main__":
    main()

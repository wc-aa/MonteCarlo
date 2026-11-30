"""
Reference Laboratory of Section 10.6.7 (book run): NH3 oxidation on Pt(533) with the reaction network and
kinetic parameters of Rafti et al., Surface Science 606 (2012) 12-20 (nh3_pt533_model.py, nh3_kmc.py).
Conditions: p_O2 = 1e-4 mbar, p_O2 : p_NH3 = 3 : 1 (one of the ratios of Fig. 2 of the paper).
(0) Self-tests: local rate updates of the lattice equal a global rebuild; N, O, and H atom balances.
    Mean-field (MF) check of the rate rescaling: k16 and k17 (N + O <-> NO) multiplied by s = 1e-3.
(a) Well-mixed KMC on M = 10000 sites against the MF rate equations: N2 and NO production against T.
(b) Finite-size effect at 650 K: well-mixed KMC with M = 500 ... 32000 sites against MF.
(c) Square lattice (L = 20) at 550 K with hop rates h = 0, 100, 1000 s^-1 per direction, against the
    well-mixed result.
Writes rl_10_6_nh3_*.csv and figures/rl_10_6_nh3_oxidation.png/.svg.
Usage: python rl_10_6_nh3_oxidation_book.py (about 10 minutes); python rl_10_6_nh3_oxidation_book.py plot.
"""
import csv
import time
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S
import nh3_pt533_model as m
import nh3_kmc as K

P_O2 = 1e-4
P_NH3 = P_O2 / 3
SCALE = 1e-3
TEMPS = [450, 500, 550, 600, 650, 700, 750, 800, 850]
SIZES = [(500, 16.0), (2000, 8.0), (8000, 2.0), (32000, 1.0)]       # (M, observation time in s)
HOPS = [0.0, 100.0, 1000.0]


def main():
    t0 = time.time()
    worst, nev, bl, bw = K.self_test()
    print(f"(0) Lattice (L = 8, {nev} events): largest difference local update - global rebuild {worst:.1e}; "
          f"N, O, H atom balances {tuple(int(x) for x in bl)} (lattice), {tuple(int(x) for x in bw)} (well mixed)")
    rows = []
    for T in np.linspace(420, 900, 49):
        _, r1 = m.mf_steady(T, P_O2, P_NH3)
        _, rs = m.mf_steady(T, P_O2, P_NH3, scale_R11=SCALE)
        rows.append(("mf", T, r1["N2"], r1["NO"], rs["N2"], rs["NO"]))
    print(f"    MF rate equations with k16 and k17 multiplied by s = {SCALE:g} (relative change of the production rates):")
    for T in TEMPS:
        _, r1 = m.mf_steady(T, P_O2, P_NH3)
        _, rs = m.mf_steady(T, P_O2, P_NH3, scale_R11=SCALE)
        no = f"{100 * (rs['NO'] / r1['NO'] - 1):+5.1f}%" if r1["NO"] > 1e-3 else "  (NO < 1e-3)"
        print(f"      T = {T} K: N2 {r1['N2']:.4f} -> {rs['N2']:.4f} ({100 * (rs['N2'] / r1['N2'] - 1):+5.1f}%), "
              f"NO {r1['NO']:.4f} -> {rs['NO']:.4f} {no}")
    print("(a) Well-mixed KMC, M = 10000 sites, start from the MF state, 0.5 s discarded, 2 s observed (4 blocks)")
    print("      T (K)   N2 KMC            N2 MF    NO KMC            NO MF    N2O KMC")
    for i, T in enumerate(TEMPS):
        th, r = m.mf_steady(T, P_O2, P_NH3, scale_R11=SCALE)
        out, cov = K.run_well_mixed(10000, T, P_O2, P_NH3, 0.5, 2.0, 4, seed=100 + i, scale_R11=SCALE, start=th)
        print(f"      {T:4d}   {out['N2'][0]:.4f} +/- {out['N2'][1]:.4f}  {r['N2']:.4f}   "
              f"{out['NO'][0]:.4f} +/- {out['NO'][1]:.4f}  {r['NO']:.4f}   {out['N2O'][0]:.4f}", flush=True)
        rows.append(("wm", T, out["N2"][0], out["N2"][1], out["NO"][0], out["NO"][1]))
    th, r = m.mf_steady(650, P_O2, P_NH3, scale_R11=SCALE)
    print(f"(b) Finite size at 650 K (MF: N2 {r['N2']:.4f}, NO {r['NO']:.4f}, theta_O {th[0]:.4f}, theta_NO {th[6]:.4f})")
    for j, (M, tobs) in enumerate(SIZES):
        out, cov = K.run_well_mixed(M, 650, P_O2, P_NH3, 0.5, tobs, 4, seed=200 + j, scale_R11=SCALE, start=th)
        print(f"      M = {M:5d}: N2 {out['N2'][0]:.4f} +/- {out['N2'][1]:.4f}, NO {out['NO'][0]:.4f} +/- "
              f"{out['NO'][1]:.4f}; mean numbers of O and NO on the surface {cov[0] * M:.1f}, {cov[6] * M:.1f}", flush=True)
        rows.append(("size", M, out["N2"][0], out["N2"][1], out["NO"][0], out["NO"][1]))
    th, r = m.mf_steady(550, P_O2, P_NH3, scale_R11=SCALE)
    print(f"(c) Lattice L = 20 at 550 K, 800000 events per run (first half discarded), two runs per hop rate; "
          f"MF: N2 {r['N2']:.4f}, NO {r['NO']:.4f}")
    for h in HOPS:
        res = [K.run(20, 550.0, P_O2, P_NH3, hop=h, n_events=800_000, seed=300 + s, scale_R11=SCALE) for s in range(2)]
        n2 = np.array([q[0]["N2"] for q in res])
        no = np.array([q[0]["NO"] for q in res])
        cov = np.mean([q[1] for q in res], axis=0)
        tot = sum(sum(q[3].count.values()) for q in res)
        flips = sum(q[3].count["R5"] + q[3].count["R5-"] for q in res)
        nr11 = sum(q[3].count["R11"] + q[3].count["R11-"] for q in res)
        hops = sum(q[3].count["hop"] for q in res)
        print(f"      h = {h:6.0f}: N2 {n2.mean():.4f} +/- {n2.std(ddof=1) / np.sqrt(2):.4f}, NO {no.mean():.4f} "
              f"+/- {no.std(ddof=1) / np.sqrt(2):.4f}; simulated time {np.mean([q[2] for q in res]):.3f} s per run; "
              f"theta_N {cov[5]:.3f}, theta_NH {cov[4]:.3f}, theta_NO {cov[6]:.3f}, theta_O {cov[0]:.3f}; share of events: "
              f"R5/R5- {flips / tot:.2f}, R11/R11- {nr11 / tot:.2f}, hops {hops / tot:.2f}", flush=True)
        rows.append(("lattice", h, n2.mean(), n2.std(ddof=1) / np.sqrt(2), no.mean(), no.std(ddof=1) / np.sqrt(2)))
    with open("rl_10_6_nh3.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["part", "x", "a", "b", "c", "d"])
        w.writerows(rows)
    plot()
    print(f"Total running time: {time.time() - t0:.0f} s")


def plot():
    data = list(csv.reader(open("rl_10_6_nh3.csv")))[1:]
    part = {p: np.array([[float(v) for v in r[1:]] for r in data if r[0] == p]) for p in ("mf", "wm", "size", "lattice")}
    S.apply()
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14.0, 4.3), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
    mf, wm = part["mf"], part["wm"]
    a.plot(mf[:, 0], mf[:, 1], "-", color=S.BLUE, lw=1.8, label=r"N$_2$, rate equations")
    a.plot(mf[:, 0], mf[:, 2], "-", color=S.VERMILION, lw=1.8, label="NO, rate equations")
    a.plot(mf[:, 0], mf[:, 3], ":", color=S.BLACK, lw=1.2, label=r"rate equations, $s = 10^{-3}$")
    a.plot(mf[:, 0], mf[:, 4], ":", color=S.BLACK, lw=1.2)
    a.errorbar(wm[:, 0], wm[:, 1], yerr=wm[:, 2], fmt="o", color=S.BLUE, mec="black", mew=0.5, ms=7, capsize=0,
               label=r"N$_2$, KMC ($M = 10^4$)")
    a.errorbar(wm[:, 0], wm[:, 3], yerr=wm[:, 4], fmt="s", color=S.VERMILION, mec="black", mew=0.5, ms=7, capsize=0,
               label=r"NO, KMC ($M = 10^4$)")
    a.set_xlabel("temperature $T$ (K)")
    a.set_ylabel(r"production rate (site$^{-1}$ s$^{-1}$)")
    a.set_title("(a) well mixed")
    a.set_ylim(-0.05, 1.75)
    a.legend(loc="upper center", ncol=2, fontsize=8.5)
    sz = part["size"]
    _, r = m.mf_steady(650, P_O2, P_NH3, scale_R11=SCALE)
    b.axhline(r["NO"], ls="--", color=S.BLACK, lw=1.4, label="rate equations")
    b.errorbar(sz[:, 0], sz[:, 3], yerr=sz[:, 4], fmt="s", color=S.VERMILION, mec="black", mew=0.5, ms=7, capsize=0,
               label="KMC")
    b.set_xscale("log")
    b.set_xlabel("number of sites $M$")
    b.set_ylabel(r"NO production at 650 K (site$^{-1}$ s$^{-1}$)")
    b.set_title("(b) finite size")
    b.legend(loc="upper right")
    la = part["lattice"]
    _, r = m.mf_steady(550, P_O2, P_NH3, scale_R11=SCALE)
    x = np.arange(len(la))
    c.axhline(r["N2"], ls="--", color=S.BLUE, lw=1.4, label=r"N$_2$, rate equations")
    c.axhline(r["NO"], ls=":", color=S.VERMILION, lw=1.4, label="NO, rate equations")
    c.errorbar(x - 0.08, la[:, 1], yerr=la[:, 2], fmt="o", color=S.BLUE, mec="black", mew=0.5, ms=7, capsize=0,
               label=r"N$_2$, lattice KMC")
    c.errorbar(x + 0.08, la[:, 3], yerr=la[:, 4], fmt="s", color=S.VERMILION, mec="black", mew=0.5, ms=7, capsize=0,
               label="NO, lattice KMC")
    c.set_xticks(x)
    c.set_xticklabels(["%g" % h for h in la[:, 0]])
    c.set_xlim(-0.5, len(la) - 0.5)
    c.set_xlabel(r"hop rate $h$ (s$^{-1}$)")
    c.set_ylabel(r"production at 550 K (site$^{-1}$ s$^{-1}$)")
    c.set_title(r"(c) lattice, $L = 20$")
    c.set_ylim(-0.05, 1.3)
    c.legend(loc="center right", fontsize=9)
    fig.tight_layout()
    S.save(fig, "rl_10_6_nh3_oxidation")


if __name__ == "__main__":
    import sys
    plot() if sys.argv[1:] == ["plot"] else main()

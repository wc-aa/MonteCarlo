"""
Reference Laboratory 8.1 (book run): Gibbs-ensemble Monte Carlo of the Lennard-Jones
fluid compared with the NIST benchmark coexistence densities (SAT-TMMC; potential
truncated at 3 sigma with standard long-range corrections).

Uses the energy, tail-correction, and lattice functions of the author's script
gemc_lj_monocomponente.py without modifying them, with a corrected main loop:
  1. the box energies U1 and U2 are updated after every accepted displacement and
     transfer (in the original loop they are only updated by volume moves, so the
     volume acceptance compares new energies with stale ones);
  2. the transfer acceptance includes the change of the tail corrections of both
     boxes (the original includes it only in volume moves);
  3. a volume proposal that makes a box side shorter than 2 r_c is rejected (Eq. 8.41);
  4. the densities are labeled vapor/liquid sample by sample (Section 8.4.2) instead of
     being averaged by fixed box identity;
  5. the run length is set in cycles of N moves that are feasible in Python.
The maximum displacement is tuned during equilibration only.
Usage: python rl_8_1_gemc_lj_book.py run 0.85  (one temperature);  python rl_8_1_gemc_lj_book.py  (table and figure).
"""
import csv
import sys
import time
import numpy as np
import mcbook_style
import matplotlib.pyplot as plt
import gemc_lj_monocomponente as g

NIST = {0.85: (9.64024e-03, 7.76854e-01), 1.00: (2.95686e-02, 7.01018e-01), 1.10: (5.50768e-02, 6.40799e-01)}
RC = 3.0
N_TOTAL = 300
N_EQUIL, N_PROD = 5000, 20000
FRAC_DISP, FRAC_VOL = 0.75, 0.02


def utail(n, v):
    return g.tail_corrections(n, n / v, RC)[0]


def run(T, seed):
    rng = np.random.default_rng(seed)
    beta = 1.0 / T
    rv0, rl0 = NIST[T]
    n1 = int(N_TOTAL * 0.8); n2 = N_TOTAL - n1
    v1, v2 = n1 / rl0, max(n2 / max(rv0, 0.02), (2.2 * RC) ** 3)
    pos = [g.fcc_lattice(n1, v1 ** (1 / 3)), g.fcc_lattice(n2, v2 ** (1 / 3))]
    vol = [v1, v2]
    u = [g.total_energy(pos[k], vol[k] ** (1 / 3), RC) for k in (0, 1)]
    dr = [0.15, 0.5]; acc = np.zeros((2, 2)); dv = 0.05 * min(vol)
    acc_v = [0, 0]; samples = []
    for cycle in range(N_EQUIL + N_PROD):
        for _ in range(N_TOTAL):
            r = rng.random()
            if r < FRAC_DISP:
                k = int(rng.integers(2)); n = len(pos[k])
                if n == 0:
                    continue
                L = vol[k] ** (1 / 3); i = int(rng.integers(n))
                e_old = g.particle_energy(pos[k], i, L, RC)
                old = pos[k][i].copy()
                pos[k][i] = (old + rng.uniform(-1, 1, 3) * dr[k]) % L
                d_u = g.particle_energy(pos[k], i, L, RC) - e_old
                acc[k, 1] += 1
                if d_u <= 0 or rng.random() < np.exp(-beta * d_u):
                    u[k] += d_u; acc[k, 0] += 1
                else:
                    pos[k][i] = old
            elif r < FRAC_DISP + FRAC_VOL:
                d = rng.uniform(-1, 1) * dv
                nv = [vol[0] + d, vol[1] - d]
                acc_v[1] += 1
                if min(nv) <= 0 or min(nv) ** (1 / 3) < 2 * RC:
                    continue
                npos = [pos[k] * (nv[k] / vol[k]) ** (1 / 3) for k in (0, 1)]
                nu = [g.total_energy(npos[k], nv[k] ** (1 / 3), RC) for k in (0, 1)]
                n = [len(pos[0]), len(pos[1])]
                d_u = sum(nu[k] + utail(n[k], nv[k]) - u[k] - utail(n[k], vol[k]) for k in (0, 1))
                arg = -beta * d_u + sum(n[k] * np.log(nv[k] / vol[k]) for k in (0, 1))
                if arg >= 0 or rng.random() < np.exp(arg):
                    pos, vol, u = npos, nv, nu; acc_v[0] += 1
            else:
                s = int(rng.integers(2)); t = 1 - s
                ns, nt = len(pos[s]), len(pos[t])
                if ns == 0:
                    continue
                i = int(rng.integers(ns))
                e_rem = g.particle_energy(pos[s], i, vol[s] ** (1 / 3), RC)
                trial = rng.uniform(0, vol[t] ** (1 / 3), 3)
                tpos = np.vstack([pos[t], trial])
                e_ins = g.particle_energy(tpos, nt, vol[t] ** (1 / 3), RC)
                d_tail = (utail(ns - 1, vol[s]) - utail(ns, vol[s])) + (utail(nt + 1, vol[t]) - utail(nt, vol[t]))
                d_u = e_ins - e_rem + d_tail
                arg = -beta * d_u + np.log(ns * vol[t] / ((nt + 1) * vol[s]))
                if arg >= 0 or rng.random() < np.exp(arg):
                    pos[s] = np.delete(pos[s], i, axis=0); pos[t] = tpos
                    u[s] -= e_rem; u[t] += e_ins
        if cycle < N_EQUIL and (cycle + 1) % 20 == 0:
            for k in (0, 1):
                if acc[k, 1] > 0:
                    dr[k] = float(np.clip(dr[k] * (1.05 if acc[k, 0] / acc[k, 1] > 0.4 else 0.95), 0.02, 0.5 * vol[k] ** (1 / 3)))
            if acc_v[1] > 0:
                dv *= 1.05 if acc_v[0] / acc_v[1] > 0.4 else 0.95
            acc[:] = 0; acc_v = [0, 0]
        if cycle >= N_EQUIL:
            rho = sorted([len(pos[0]) / vol[0], len(pos[1]) / vol[1]])
            samples.append(rho)
        if (cycle + 1) % 500 == 0:
            print(f"    T* = {T}: cycle {cycle + 1}, N = {len(pos[0])}/{len(pos[1])}, rho = {len(pos[0]) / vol[0]:.4f}/{len(pos[1]) / vol[1]:.4f}", flush=True)
    # energy bookkeeping check against a full recalculation
    drift = max(abs(u[k] - g.total_energy(pos[k], vol[k] ** (1 / 3), RC)) for k in (0, 1))
    return np.array(samples), drift


def blocks(x, nb=10):
    m = np.array([b.mean() for b in np.array_split(x, nb)])
    return m.mean(), m.std(ddof=1) / np.sqrt(nb)


def run_one(T):
    t0 = time.time()
    s, drift = run(T, seed=2026 + int(100 * T))
    np.savetxt(f"rl_8_1_samples_T{T:.2f}.csv", s, delimiter=",", header="rho_vapor,rho_liquid (one sample per cycle)")
    rv, ev = blocks(s[:, 0], 20); rl, el = blocks(s[:, 1], 20)
    print(f"T* = {T:.2f}: rho_v = {rv:.4f} +/- {ev:.4f} (NIST {NIST[T][0]:.4f}), rho_l = {rl:.4f} +/- {el:.4f} (NIST {NIST[T][1]:.4f}), energy drift {drift:.1e}, {time.time() - t0:.0f} s", flush=True)


def plot():
    rows = []
    for T in sorted(NIST):
        s = np.loadtxt(f"rl_8_1_samples_T{T:.2f}.csv", delimiter=",")
        rv, ev = blocks(s[:, 0], 20); rl, el = blocks(s[:, 1], 20)
        rows.append((T, rv, ev, rl, el, NIST[T][0], NIST[T][1]))
    with open("rl_8_1_gemc_lj.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["T", "rho_v", "err_v", "rho_l", "err_l", "rho_v_NIST", "rho_l_NIST"]); w.writerows(rows)
    a = np.array(rows)
    # book typography (serif + STIX, Okabe-Ito colours), as the other Chapter 8 figures
    mcbook_style.apply()
    fig, ax = plt.subplots(figsize=(7.0, 4.8))
    tn = sorted(NIST)
    ax.plot([NIST[t][0] for t in tn], tn, "s--", mfc="none", color=mcbook_style.BLUE, ms=9, lw=1.6, mew=1.8, label="NIST SAT-TMMC")
    ax.plot([NIST[t][1] for t in tn], tn, "s--", mfc="none", color=mcbook_style.BLUE, ms=9, lw=1.6, mew=1.8)
    ax.errorbar(a[:, 1], a[:, 0], xerr=a[:, 2], fmt="o", color=mcbook_style.VERMILION, ms=6, capsize=3, label="GEMC (this run)")
    ax.errorbar(a[:, 3], a[:, 0], xerr=a[:, 4], fmt="o", color=mcbook_style.VERMILION, ms=6, capsize=3)
    ax.text(0.12, 0.30, "vapor", transform=ax.transAxes, fontsize=14); ax.text(0.80, 0.30, "liquid", transform=ax.transAxes, ha="right", fontsize=14)
    ax.set_xlabel(r"$\rho^*$"); ax.set_ylabel(r"$T^*$"); ax.legend(loc="center")
    fig.tight_layout(); fig.savefig("rl_8_1_gemc_lj.png"); fig.savefig("rl_8_1_gemc_lj.pdf"); fig.savefig("rl_8_1_gemc_lj_1000dpi.png", dpi=1000)
    for T, rv, ev, rl, el, nv, nl in rows:
        print("T* = %.2f: rho_v = %.4f +/- %.4f (NIST %.4f); rho_l = %.4f +/- %.4f (NIST %.4f)" % (T, rv, ev, nv, rl, el, nl))


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "run":
        run_one(float(sys.argv[2]))
    else:
        plot()


if __name__ == "__main__":
    main()

"""
Toolbox of Section 13.8.5: a common validation harness.

Each check runs a reduced version of one toolbox of the chapter with a declared seed and compares
an observable with an exact or independent reference: the quadrature histogram, Delta F = 0 for
a translated trap and for the symmetric alchemical exchange, Delta F = (1/2) ln(k_B/k_A) for a
change of stiffness, the identity of a one-stage NCMC move with an instantaneous move, the
soft-core limit, <e^{-beta Delta H}> = 1 in HMC, the time reversibility of velocity Verlet, the PMF
of the double well, the absence of current without drive and the Fokker-Planck current with
drive, and the energy decrease after a quench. Each record contains the method, seed, observable,
reference, error, and tolerance; a failure names the check that failed. No figure.
Usage: python toolbox_validation_harness.py
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


import toolbox_double_well_mixing as t1
import toolbox_jarzynski_trap as t2
import toolbox_crooks_bar as t3
import toolbox_ncmc_trap as t4
import toolbox_gcncmc_insertion as t5
import toolbox_hmc_double_well as t6
import toolbox_verlet_euler as t7
import toolbox_bar_exp as t8
import toolbox_ncmc_alchemical as t9
import toolbox_umbrella_wham as t10
import toolbox_ness_particle as t11
import toolbox_quench_ising as t12


def record(method, seed, observable, value, reference, tolerance):
    error = abs(value - reference)
    return dict(method=method, seed=seed, observable=observable, value=value,
                reference=reference, error=error, tolerance=tolerance, ok=error <= tolerance)


def checks():
    out = []
    grid = np.linspace(-3.6, 3.6, 73)
    ref = t1.normalized_boltzmann_grid(t1.potential, 1.0, grid)
    s, _ = t1.run_chain(t1.mixed_kernel, 200_000, seed=11)
    out.append(record("mixed kernel", 11, "max histogram error", t1.histogram_error(s, ref, grid), 0.0, 0.03))
    np.random.seed(12)
    w = t2.simulate_ensemble(5.0, n_paths=400, d=3.0, k=1.5)
    out.append(record("Jarzynski, moving trap", 12, "-ln<exp(-W)>", float(-np.log(np.mean(np.exp(-w)))), 0.0, 0.25))
    wf, wr = t3.simulate(n_paths=2000, n_steps=20, n_prop=1, rng=np.random.default_rng(13))
    out.append(record("Crooks/BAR, k 1 -> 4", 13, "Delta F", t3.bar_delta_f(wf, wr), 0.5 * np.log(4.0), 0.05))
    np.random.seed(14)
    out.append(record("NCMC, one stage", 14, "W(1 stage) - Delta E", t4.ncmc_move(0.7, 1, n_prop=0)[1] - t4.standard_mc_move(0.7)[1], 0.0, 1e-12))
    out.append(record("soft core, lambda = 1", 0, "U - U_LJ at r = 1.1", t5.soft_core_potential(1.21, 1.0) - 4 * (1.1 ** -12 - 1.1 ** -6), 0.0, 1e-12))
    np.random.seed(15)
    _, dh, _ = t6.run_hmc(-2.0, n_sweeps=3000, n_md_steps=25, dt_md=0.06)
    out.append(record("HMC", 15, "<exp(-Delta H)>", float(np.mean(np.exp(-dh))), 1.0, 0.01))
    out.append(record("velocity Verlet", 0, "reversibility error", t7.verlet_reversibility_error(1.0, 0.0), 0.0, 1e-10))
    wf, wr = t8.sample_works(1.0, 5.0, 3000, rng=np.random.default_rng(17))
    out.append(record("BAR, k 1 -> 5", 17, "Delta F", t8.bar_free_energy(wf, wr), 0.5 * np.log(5.0), 0.1))
    np.random.seed(18)
    w = np.array([t9.run_ncmc_alchemical(200, 1.0, 0.4, 5) for _ in range(1500)])
    out.append(record("alchemical NCMC, 200 x 5", 18, "Jarzynski Delta F", float(-np.log(np.mean(np.exp(-w)))), 0.0, 0.15))
    rng = np.random.default_rng(19); centers = np.linspace(-2.4, 2.4, 13)
    xc, pmf = t10.wham([t10.run_window(c, 12.0, n_steps=32000, rng=rng) for c in centers], centers, 12.0)
    reg = np.isfinite(pmf) & (np.abs(xc) <= 2.6)
    rmsd = float(np.sqrt(np.mean((pmf[reg] - np.mean(pmf[reg] - t10.V(xc[reg])) - t10.V(xc[reg])) ** 2)))
    out.append(record("umbrella + WHAM", 19, "RMSD(PMF - V)", rmsd, 0.0, 0.15))
    v, _ = t11.simulate_ness(0.0, n_walkers=200, n_steps=10000, rng=np.random.default_rng(20))
    out.append(record("NESS, no drive", 20, "<v_x> at F = 0", float(v.mean()), 0.0, 3 * float(v.std(ddof=1) / np.sqrt(len(v)))))
    v, _ = t11.simulate_ness(3.0, n_walkers=200, n_steps=10000, rng=np.random.default_rng(21))
    out.append(record("NESS, F = 3", 21, "<v_x> - Fokker-Planck", float(v.mean()), t11.stationary_fp(3.0)[2],
                      3 * float(v.std(ddof=1) / np.sqrt(len(v))) + 0.02))
    e, _, _ = t12.run_quench(16, 1.5, 100, seed=22, snapshots=())
    out.append(record("quench", 22, "e(100) < e(1)", float(e[-1] < e[0]), 1.0, 0.0))
    return out


def main():
    results = checks()
    print(f"{'check':24s} {'seed':>4s} {'value':>10s} {'reference':>9s} {'error':>9s} {'tol':>7s}  status")
    failed = []
    for r in results:
        print(f"{r['method']:24s} {r['seed']:4d} {r['value']:10.4g} {r['reference']:9.4g} {r['error']:9.2e} "
              f"{r['tolerance']:7.2g}  {'PASS' if r['ok'] else 'FAIL'}")
        if not r["ok"]:
            failed.append(r["method"] + " (" + r["observable"] + ")")
    print(f"{len(results) - len(failed)} of {len(results)} checks passed")
    if failed:
        raise SystemExit("Failed checks: " + "; ".join(failed))


if __name__ == "__main__":
    main()

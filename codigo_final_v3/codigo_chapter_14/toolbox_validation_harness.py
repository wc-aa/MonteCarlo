"""
Toolbox of Section 14.7.5: a cross-cutting validation harness for Chapter 14.

Each check runs a reduced version of one Toolbox of the chapter and compares the estimate with an exact
reference of the model that is actually simulated: the discretized ring for PIMC (bead variance and
exchange probability), the exact energy and zero variance of the Gaussian VMC, the exact and Hartree-Fock
bounds for helium, the amplitude phi_0 sampled by bare DMC, E_0 = -1/2 for hydrogen and E_0 = 2 for two
fermions in guided DMC, the Trotterized mixed energy of the Hubbard dimer for AFQMC, and E_0 = 1/2 for the
neural ansatz. A stochastic check passes when the estimate lies within three standard errors of the
reference; exact identities are tested to rounding error. No figure.
Usage: python toolbox_validation_harness.py
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


import toolbox_zero_point as t_zp
import toolbox_vmc_harmonic as t_vh
import toolbox_vmc_helium as t_he
import toolbox_dmc_bare as t_db
import toolbox_dmc_guided as t_dg
import toolbox_pimc_staging as t_st
import toolbox_pimc_bosons as t_bo
import toolbox_fixed_node as t_fn
import toolbox_afqmc_sign as t_af
import toolbox_nqs_vmc as t_nq

E_HE_EXACT, E_HE_HF = -2.903724, -2.8617


def block_error(series, n_blocks=20):
    """Standard error from block averages of a correlated series."""
    blocks = np.array([b.mean() for b in np.array_split(np.asarray(series), n_blocks)])
    return float(blocks.std(ddof=1) / np.sqrt(n_blocks))


def record(name, reference, estimate, error, passed, note=""):
    return dict(name=name, reference=float(reference), estimate=float(estimate), error=float(error),
                passed=bool(passed), note=note)


def ring_variance(beta, P):
    lam = (P / beta) * 4.0 * np.sin(np.pi * np.arange(P) / P) ** 2 + beta / P
    return float(np.mean(1.0 / lam))


def checks():
    np.random.seed(2026)
    out = []
    pos, _, _, _ = t_zp.run_pimc_simulation(beta=6.0, num_beads=32, num_steps=20000)
    x2 = (np.asarray(pos) ** 2).reshape(-1, 32).mean(axis=1)
    out.append(record("PIMC ring, <x^2>", ring_variance(6.0, 32), x2.mean(), block_error(x2),
                      abs(x2.mean() - ring_variance(6.0, 32)) < 3 * block_error(x2) and x2.mean() > 2 / 6.0, "above twice 1/beta"))
    e, v, acc = t_vh.run_vmc_simulation(0.5, num_steps=4000, delta=1.0, burn_in=500)
    out.append(record("VMC, zero variance", 0.5, e, v, abs(e - 0.5) < 1e-12 and v < 1e-24, "error column: Var(E_L)"))
    e_he, err_he, _, _ = t_he.run_vmc_helium_walkers(0.2, n_walkers=500, num_steps=1500, burn_in=300, seed=2026)
    out.append(record("VMC helium, b = 0.2", E_HE_EXACT, e_he, err_he,
                      E_HE_EXACT - 3 * err_he < e_he < E_HE_HF - 3 * err_he, "between exact and Hartree-Fock"))
    e_ref, _, xf, _ = t_db.run_dmc_simulation(target_walkers=1000, num_steps=2000, dtau=0.01, feedback=0.2)
    out.append(record("bare DMC, Var(x)", 1.0, np.var(xf), 0.05, abs(np.var(xf) - 1.0) < 0.1,
                      "amplitude phi_0, not |phi_0|^2"))
    res = t_dg.run_dmc_importance_metropolis(target_walkers=500, num_steps=500, dtau=0.02, alpha=1.0, seed=2026)
    e0, e0_err, _, _, _ = t_dg.extrapolate_dtau(dtaus=(0.04, 0.02, 0.01), alpha=0.85, target_walkers=1000,
                                                tau_total=40.0, seed=2026)
    out.append(record("guided DMC, hydrogen", -0.5, e0, e0_err,
                      abs(res["e_mix_mean"] + 0.5) < 1e-10 and abs(e0 + 0.5) < 3 * e0_err))
    c_loc, _ = t_st.run_pimc_local(beta=6.0, num_beads=32, num_steps=3000)
    c_stg, p_stg = t_st.run_pimc_staging(beta=6.0, num_beads=32, num_steps=8000, stage_length=8)
    x2 = (p_stg ** 2).reshape(-1, 32).mean(axis=1)
    out.append(record("PIMC staging, <x^2>", ring_variance(6.0, 32), x2.mean(), block_error(x2),
                      t_st.autocorrelation_time(c_stg) < t_st.autocorrelation_time(c_loc)
                      and abs(x2.mean() - ring_variance(6.0, 32)) < 3 * block_error(x2), "and tau(staging) < tau(local)"))
    ex, _ = t_bo.run_pimc_bosons(beta=8.0, num_beads=16, num_steps=8000)
    p_exact, _ = t_bo.exact_discrete(8.0, 16)
    ex = np.asarray(ex[4000:], float)
    out.append(record("bosons, exchange", p_exact, ex.mean(), block_error(ex), abs(ex.mean() - p_exact) < 3 * block_error(ex)))
    r1 = t_fn.run_guided_fn_dmc(target_walkers=500, num_steps=500, dtau=0.02, alpha=1.0, seed=2026)
    r2 = t_fn.run_guided_fn_dmc(target_walkers=2000, num_steps=2000, dtau=0.02, alpha=0.85, seed=2026)
    out.append(record("fixed node, two fermions", 2.0, r2["e_mix_mean"], r2["e_mix_se"],
                      abs(r1["e_mix_mean"] - 2.0) < 1e-10 and r1["node_violations"] + r2["node_violations"] == 0
                      and abs(r2["e_mix_mean"] - 2.0) < 3 * r2["e_mix_se"], "no node violations"))
    ref = t_af.trotter_mixed_energy_dimer(dtau=0.05, num_slices=30, orbital=(1.0, 0.6))
    ra = t_af.run_afqmc_quotient(n_sites=2, num_slices=30, num_sweeps=400, burn_in=80, asymmetric_trial=True, seed=2026)
    demo = t_af.synthetic_sign_amplification_demo(n_samples=2000, n_trials=40, seed=2026)
    out.append(record("AFQMC dimer, ratio", ref, ra["energy_quotient"], ra["energy_se"],
                      abs(ra["energy_quotient"] - ref) < 3 * ra["energy_se"] and ra["kin_var"] > 1e-4
                      and demo[-1]["quotient_std"] > 4 * demo[0]["quotient_std"], "Var(E_K) > 0; error grows"))
    bh, eh, _, _ = t_nq.train(num_iterations=35, lr=0.03, n_hidden=4, seed=1)
    e_n, s_n = float(np.mean(eh[-5:])), float(np.std(eh[-5:], ddof=1) / np.sqrt(5))
    out.append(record("neural ansatz, VMC", 0.5, e_n, s_n,
                      e_n > 0.5 - 3 * s_n - 1e-4 and e_n - 0.5 < 0.01 and abs(bh[-1] - 0.5) < 0.05))
    return out


def main():
    res = checks()
    print(f"{'check':26s} {'reference':>10s} {'estimate':>10s} {'error':>9s}  status")
    failed = []
    for r in res:
        print(f"{r['name']:26s} {r['reference']:10.5f} {r['estimate']:10.5f} {r['error']:9.2e}  "
              f"{'PASS' if r['passed'] else 'FAIL'}")
        if not r["passed"]:
            failed.append(r["name"])
    print(f"{len(res) - len(failed)} of {len(res)} checks passed")
    if failed:
        raise SystemExit("Failed checks: " + "; ".join(failed))


if __name__ == "__main__":
    main()

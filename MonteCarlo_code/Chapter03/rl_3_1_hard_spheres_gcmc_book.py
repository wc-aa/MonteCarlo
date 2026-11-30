"""
Reference Laboratory 3.1 (book run): grand canonical Monte Carlo of hard spheres at the
activity predicted by the Carnahan-Starling equation of state for a target packing fraction.

Uses the author's script s8_esferas_duras_muvt_carnahan_starling.py with ONE correction:
in the original, add_particle_gcmc() retries up to 100 random positions until it finds a
non-overlapping one. That inflates the insertion probability and breaks detailed balance
(the run with the original code ends at eta = 0.486 instead of 0.40). Here an insertion
uses a single random trial position and is rejected if it overlaps, as in Toolbox 3.4.
Everything else (N_target = 64, eta_target = 0.40, activity from CS, move probability,
maximum displacement, initial FCC lattice) is the author's.
"""
import csv
import random
import numpy as np
import bookstyle
import matplotlib.pyplot as plt
import s8_esferas_duras_muvt_carnahan_starling as m

SEED = 2026
N_STEPS = 3_000_000


def add_particle_single_trial(box_L):
    """Corrected insertion: one random position; rejected if it overlaps."""
    pos = np.random.uniform(0.0, box_L, size=m.DIM)
    if not m.verificar_solapamiento_unica(pos, None, m.positions, box_L, m.DIAMETRO_ESFERA**2):
        m.positions.append(pos)
        return True
    return False


def main():
    random.seed(SEED); np.random.seed(SEED)
    m.add_particle_gcmc = add_particle_single_trial
    m.calc_g_r = False
    N_hist, N_avg, N_std, pos, radii, g_r = m.run_simulation_gcmc_hs(
        m.L, m.activity_param, m.DIAMETRO_ESFERA, N_STEPS, m.eq_fraction, m.move_probability, m.delta_max_move)
    eta = N_hist * m.VOL_ESFERA / m.V
    np.savetxt("rl_3_1_hs_gcmc_N.csv", N_hist[::100], fmt="%d", header="N (every 100 production steps)")
    # block error of <eta>
    nb = 20; blocks = np.array_split(eta, nb); bm = np.array([b.mean() for b in blocks])
    err = bm.std(ddof=1) / np.sqrt(nb)
    print(f"eta_target = {m.FRACCION_EMPAQ_TARGET}, activity Z = {m.activity_param:.1f}, steps = {N_STEPS}, seed = {SEED}")
    print(f"<N> = {N_avg:.2f} (target {m.N_TARGET}), sigma_N = {N_std:.2f}, <eta> = {eta.mean():.4f} +/- {err:.4f} (block error)")

    bookstyle.apply()
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 3.0), gridspec_kw={"width_ratios": [2, 1]})
    steps = np.arange(len(N_hist)) + int(N_STEPS * m.eq_fraction)
    ax[0].plot(steps[::200] / 1e6, eta[::200], "-", color=bookstyle.RED, lw=0.8)
    ax[0].axhline(m.FRACCION_EMPAQ_TARGET, color=bookstyle.BLUE, ls="--", lw=1.2, label="Carnahan–Starling target")
    ax[0].set_xlabel(r"MC steps ($\times 10^6$)"); ax[0].set_ylabel(r"$\eta$"); ax[0].set_title("(a) Packing fraction", loc="left")
    ax[0].legend(loc="lower right")
    vals, counts = np.unique(N_hist, return_counts=True)
    ax[1].bar(vals * m.VOL_ESFERA / m.V, counts / counts.sum(), width=0.8 * m.VOL_ESFERA / m.V, color=bookstyle.RED)
    ax[1].axvline(m.FRACCION_EMPAQ_TARGET, color=bookstyle.BLUE, ls="--", lw=1.2)
    ax[1].set_xlabel(r"$\eta$"); ax[1].set_ylabel("probability"); ax[1].set_title("(b) Distribution", loc="left")
    fig.tight_layout(); fig.savefig("rl_3_1_hs_gcmc.png")


if __name__ == "__main__":
    main()

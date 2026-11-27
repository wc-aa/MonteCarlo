"""
s1_ewald_incremental.py (corrected version for the book, Reference Laboratory of Section 6.7.2).
Changes with respect to the original repository script:
  1. k_max = 8 instead of 5: with |n| <= 5 the Ewald energy of the initial rock-salt lattice
     differs by 0.3% from the Madelung + repulsion lattice sum; with |n| <= 8 by 0.02%.
  2. The maximum displacement is adapted only during equilibration (adapting it during
     production breaks detailed balance).
  3. g(r) is averaged over production configurations (one every 1000 steps) instead of
     being computed from the final configuration only.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.special import erfc
import time

# ===================================================================== #
# "ACADEMIC PAPER" THEME
# ===================================================================== #
plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor':   'white',
    'axes.edgecolor':   'black',
    'axes.labelcolor':  'black',
    'xtick.color':      'black',
    'ytick.color':      'black',
    'text.color':       'black',
    'grid.color':       '#e0e0e0',
    'grid.linewidth':   0.8,
    'grid.linestyle':   '--',
    'axes.titlesize':   11,
    'axes.labelsize':   10,
    'font.family':      'serif',
    'mathtext.fontset': 'cm',
})

# ===================================================================== #
# BULK EWALD PHYSICS
# ===================================================================== #

def generate_soft_rpm_crystal(n_side, box_length):
    x, y, z = np.mgrid[0:n_side, 0:n_side, 0:n_side]
    positions = np.vstack([x.ravel(), y.ravel(), z.ravel()]).T * (box_length / n_side)
    charges = np.ones(n_side**3)
    charges[(x + y + z).ravel() % 2 == 1] = -1.0
    return positions, charges

def initialize_k_space(box_length, alpha, k_max_int):
    k_vecs, weights = [], []
    prefactor = 2 * np.pi / (box_length**3)
    k_sq_max = (2 * np.pi * k_max_int / box_length)**2
    for kx in range(-k_max_int, k_max_int + 1):
        for ky in range(-k_max_int, k_max_int + 1):
            for kz in range(-k_max_int, k_max_int + 1):
                if kx == 0 and ky == 0 and kz == 0: continue
                k_vec = (2 * np.pi / box_length) * np.array([kx, ky, kz])
                k_sq = np.dot(k_vec, k_vec)
                if k_sq > k_sq_max: continue
                weight = prefactor * (np.exp(-k_sq / (4 * alpha**2)) / k_sq)
                k_vecs.append(k_vec)
                weights.append(weight)
    return np.array(k_vecs), np.array(weights)

def compute_global_Sk(positions, charges, k_vecs):
    projections = np.dot(k_vecs, positions.T)
    return np.dot(np.exp(1j * projections), charges)

def compute_absolute_total_energy(positions, charges, box_length, r_cut, alpha, k_vecs, weights, sigma, epsilon):
    e_real = 0.0
    n_particles = len(charges)
    d_min = 1e-6
    for i in range(n_particles - 1):
        rij = positions[i] - positions[i+1:]
        rij -= box_length * np.round(rij / box_length)
        d = np.linalg.norm(rij, axis=1)
        if np.any(d < d_min): return np.inf, None
        mask = d < r_cut
        d_cut = d[mask]
        q_pairs = charges[i] * charges[i+1:][mask]
        repulsion = 4.0 * epsilon * (sigma / d_cut)**12
        coulomb = q_pairs * erfc(alpha * d_cut) / d_cut
        e_real += np.sum(repulsion + coulomb)
    Sk = compute_global_Sk(positions, charges, k_vecs)
    e_recip = np.sum(weights * np.abs(Sk)**2)
    e_self  = -(alpha / np.sqrt(np.pi)) * np.sum(charges**2)
    return e_real + e_recip + e_self, Sk

def compute_real_space_delta(i, r_old, r_new, positions, charges, all_idx, box_length, r_cut, alpha, sigma, epsilon):
    q_i = charges[i]
    d_min = 1e-6
    mask = all_idx != i
    pos_others = positions[mask]
    q_others   = charges[mask]
    
    rij_new = r_new - pos_others
    rij_new -= box_length * np.round(rij_new / box_length)
    d_new = np.linalg.norm(rij_new, axis=1)
    if np.any(d_new < d_min): return np.inf
    mask_new  = d_new < r_cut
    d_new_cut = d_new[mask_new]
    e_new = np.sum(4.0*epsilon*(sigma/d_new_cut)**12 + q_i*q_others[mask_new]*erfc(alpha*d_new_cut)/d_new_cut)
    
    rij_old = r_old - pos_others
    rij_old -= box_length * np.round(rij_old / box_length)
    d_old = np.linalg.norm(rij_old, axis=1)
    mask_old  = d_old < r_cut
    d_old_cut = d_old[mask_old]
    e_old = np.sum(4.0*epsilon*(sigma/d_old_cut)**12 + q_i*q_others[mask_old]*erfc(alpha*d_old_cut)/d_old_cut)
    
    return e_new - e_old

def compute_reciprocal_space_delta(r_old, r_new, q_i, k_vecs, weights, Sk_current):
    k_dot_r_old = np.dot(k_vecs, r_old)
    k_dot_r_new = np.dot(k_vecs, r_new)
    delta_Sk    = q_i * (np.exp(1j*k_dot_r_new) - np.exp(1j*k_dot_r_old))
    delta_e_recip = np.sum(weights*(2*np.real(np.conj(Sk_current)*delta_Sk) + np.abs(delta_Sk)**2))
    return delta_e_recip, Sk_current + delta_Sk


# ===================================================================== #
# THERMODYNAMIC COLLECTOR
# ===================================================================== #

def compute_thermodynamics(energy_history, n_particles, temperature, n_blocks=10):
    half   = len(energy_history) // 2
    prod   = np.array(energy_history[half:])
    n_prod = len(prod)

    U_mean   = np.mean(prod)
    U_var    = np.var(prod, ddof=1)
    Cv_per_N = U_var / (temperature**2 * n_particles)

    bs          = n_prod // n_blocks
    block_means = np.array([np.mean(prod[k*bs:(k+1)*bs]) for k in range(n_blocks)])
    block_cv    = np.array([np.var( prod[k*bs:(k+1)*bs], ddof=1) / (temperature**2 * n_particles) for k in range(n_blocks)])
    U_sem  = np.std(block_means, ddof=1) / np.sqrt(n_blocks)
    cv_sem = np.std(block_cv,    ddof=1) / np.sqrt(n_blocks)

    running_mean = np.cumsum(prod) / np.arange(1, n_prod + 1)

    hist_counts, hist_edges = np.histogram(prod, bins=35, density=True)
    hist_centers = 0.5 * (hist_edges[:-1] + hist_edges[1:])
    gauss = (np.exp(-0.5*((hist_centers - U_mean)**2 / U_var)) / np.sqrt(2*np.pi*U_var))

    return {
        'U_mean': U_mean, 'U_sem': U_sem, 'U_var': U_var,
        'Cv_per_N': Cv_per_N, 'cv_sem': cv_sem,
        'block_cv': block_cv, 'block_means': block_means,
        'n_blocks': n_blocks, 'n_prod': n_prod, 'prod': prod,
        'running_mean': running_mean,
        'hist_counts': hist_counts, 'hist_centers': hist_centers, 'gauss': gauss,
    }


# ===================================================================== #
# VISUALIZATION COMPONENTS
# ===================================================================== #

def plot_snapshot(positions, charges, box_length, ax3d, title):
    pos_c = positions[charges > 0]
    pos_a = positions[charges < 0]
    # Size reduction and edge addition for paper aesthetics
    ax3d.scatter(pos_c[:,0], pos_c[:,1], pos_c[:,2],
                 c='#d62728', s=12, alpha=0.85, edgecolors='black', linewidth=0.2, depthshade=True)
    ax3d.scatter(pos_a[:,0], pos_a[:,1], pos_a[:,2],
                 c='#1f77b4', s=12, alpha=0.85, edgecolors='black', linewidth=0.2, depthshade=True)
    ax3d.set_xlim(0, box_length)
    ax3d.set_ylim(0, box_length)
    ax3d.set_zlim(0, box_length)
    ax3d.set_title(title, pad=8, fontsize=10)
    ax3d.tick_params(labelsize=0)
    ax3d.set_xlabel('x', fontsize=7, labelpad=-8)
    ax3d.set_ylabel('y', fontsize=7, labelpad=-8)
    ax3d.set_zlabel('z', fontsize=7, labelpad=-8)

def plot_ewald_potential(alpha, r_cut, ax):
    r    = np.linspace(0.3, r_cut*1.1, 500)
    mask = r <= r_cut
    v_coul  = np.where(mask, 1.0/r, np.nan)
    v_ewald = np.where(mask, erfc(alpha*r)/r, np.nan)
    
    ax.axvline(r_cut, color='black', linestyle=':', linewidth=1.0)
    ax.axhline(0,     color='black', linestyle='-',  linewidth=0.4)
    ax.plot(r, v_coul,  color='gray',    linewidth=1.5, linestyle='--', label=r'Coulomb $1/r$')
    ax.plot(r, v_ewald, color='#1f77b4', linewidth=2.5, label=rf'Ewald real  $\mathrm{{erfc}}(\alpha r)/r$  ($\alpha$={alpha:.2f})')
    ax.scatter([r_cut], [erfc(alpha*r_cut)/r_cut], color='white', edgecolor='black', s=40, zorder=5)
    
    ax.set_xlim(0.3, r_cut*1.05)
    ax.set_ylim(-0.1, min(3.5, 1.5/0.3))
    ax.set_title('Real-space Ewald Potential', pad=6)
    ax.set_xlabel(r'$r / \sigma$')
    ax.set_ylabel(r'$V(r)$')
    ax.legend(fontsize=8)
    ax.grid(True)

def plot_rdf(snapshots, charges, box_length, ax1, ax2, n_bins=80):
    """g(r) averaged over a list of configurations."""
    r_max   = box_length / 2.0
    bins    = np.linspace(0, r_max, n_bins + 1)
    centers = 0.5 * (bins[:-1] + bins[1:])
    rho     = len(charges) / box_length**3

    n_c, n_a = int(np.sum(charges > 0)), int(np.sum(charges < 0))

    def pair_hist(pA, pB, same):
        h = np.zeros(n_bins)
        for i in range(len(pA)):
            s   = i+1 if same else 0
            rij = pA[i] - pB[s:]
            rij -= box_length * np.round(rij / box_length)
            d   = np.linalg.norm(rij, axis=1)
            hh, _ = np.histogram(d[d < r_max], bins=bins)
            h += hh
        return h

    shell = (4/3)*np.pi*(bins[1:]**3 - bins[:-1]**3)
    h_pm = np.zeros(n_bins); h_pp = np.zeros(n_bins); h_mm = np.zeros(n_bins)
    for positions in snapshots:
        pos_c = positions[charges > 0]; pos_a = positions[charges < 0]
        h_pm += pair_hist(pos_c, pos_a, False); h_pp += pair_hist(pos_c, pos_c, True); h_mm += pair_hist(pos_a, pos_a, True)
    h_pm /= len(snapshots); h_pp /= len(snapshots); h_mm /= len(snapshots)
    g_pm  = h_pm / np.where(n_c*n_a*rho*shell/len(charges) > 1e-9, n_c*n_a*rho*shell/len(charges), 1)
    g_pp  = h_pp  / np.where(0.5*n_c*(n_c-1)*rho*shell/len(charges) > 1e-9, 0.5*n_c*(n_c-1)*rho*shell/len(charges), 1)
    g_mm  = h_mm  / np.where(0.5*n_a*(n_a-1)*rho*shell/len(charges) > 1e-9, 0.5*n_a*(n_a-1)*rho*shell/len(charges), 1)

    ax1.plot(centers, g_pm, color='#1f77b4', linewidth=2.0, label=r'$g_{+-}(r)$  (cation-anion)')
    ax1.axhline(1.0, color='black', linestyle=':', alpha=0.6, linewidth=1.0)
    ax1.fill_between(centers, 1, g_pm, where=(g_pm > 1), alpha=0.15, color='#1f77b4')
    ax1.set_title(r'Radial Distribution Function $g_{+-}(r)$', pad=6)
    ax1.set_xlabel(r'$r / \sigma$'); ax1.set_ylabel(r'$g(r)$')
    ax1.legend(fontsize=9); ax1.grid(True)

    ax2.plot(centers, g_pp, color='#d62728', linewidth=2.0, label=r'$g_{++}(r)$  (cation-cation)')
    ax2.plot(centers, g_mm, color='#2ca02c', linewidth=2.0, linestyle='--', label=r'$g_{--}(r)$  (anion-anion)')
    ax2.axhline(1.0, color='black', linestyle=':', alpha=0.6, linewidth=1.0)
    ax2.set_title(r'Like-charge RDF $g_{++}$ and $g_{--}$', pad=6)
    ax2.set_xlabel(r'$r / \sigma$'); ax2.set_ylabel(r'$g(r)$')
    ax2.legend(fontsize=9); ax2.grid(True)

def plot_thermodynamics(thermo, temperature, n_particles, steps, ax_conv, ax_hist, ax_cv):
    prod         = thermo['prod']
    n_prod       = thermo['n_prod']
    U_mean       = thermo['U_mean']
    U_sem        = thermo['U_sem']
    Cv_per_N     = thermo['Cv_per_N']
    cv_sem       = thermo['cv_sem']
    running_mean = thermo['running_mean']

    # Dynamic X-axis fix
    x_prod = np.arange(steps + 1 - n_prod, steps + 1)

    ax_conv.plot(x_prod, prod, color='#1f77b4', linewidth=0.5, alpha=0.35, label='U(t)  production')
    ax_conv.plot(x_prod, running_mean, color='black', linewidth=2.0, label=r'Running $\langle U \rangle$')
    ax_conv.axhline(U_mean, color='#d62728', linestyle='--', linewidth=1.5, label=rf'$\langle U \rangle = {U_mean:.1f} \pm {U_sem:.1f}$')
    ax_conv.fill_between(x_prod, U_mean - U_sem, U_mean + U_sem, color='#d62728', alpha=0.10, label='±1 SEM (block)')
    ax_conv.set_title(r'Energy Convergence  $\langle U \rangle$  (production phase)', pad=6)
    ax_conv.set_xlabel('MC Steps'); ax_conv.set_ylabel('Total Energy U')
    ax_conv.legend(fontsize=8, loc='lower right'); ax_conv.grid(True)

    dw = thermo['hist_centers'][1] - thermo['hist_centers'][0]
    ax_hist.bar(thermo['hist_centers'], thermo['hist_counts'], width=dw, color='#1f77b4', alpha=0.65, edgecolor='black', linewidth=0.5, label='P(U) histogram')
    ax_hist.plot(thermo['hist_centers'], thermo['gauss'], color='#d62728', linewidth=2.0, label=rf'Gaussian  ($\sigma$={np.sqrt(thermo["U_var"]):.2f})')
    ax_hist.axvline(U_mean, color='#ff7f0e', linewidth=1.5, linestyle='--')
    ax_hist.set_title(r'Energy Distribution $P(U)$ — NVT', pad=6); ax_hist.set_xlabel('U'); ax_hist.set_ylabel('Probability density')
    ax_hist.legend(fontsize=8); ax_hist.grid(True)

    block_ids = np.arange(1, thermo['n_blocks'] + 1)
    ax_cv.bar(block_ids, thermo['block_cv'], color='#9467bd', alpha=0.80, edgecolor='black', linewidth=0.8, label=r'$C_v/N$ per block')
    ax_cv.axhline(Cv_per_N, color='#d62728', linewidth=2.0, linestyle='--', label=rf'Global $C_v/N$ = {Cv_per_N:.4f}')
    ax_cv.fill_between([0.5, thermo['n_blocks'] + 0.5], Cv_per_N - cv_sem, Cv_per_N + cv_sem, color='#d62728', alpha=0.12, label=rf'±1 SEM = {cv_sem:.4f}')
    txt = (rf"$\langle U \rangle/N$ = {U_mean/n_particles:.3f} $\pm$ {U_sem/n_particles:.3f}" + "\n"
           rf"$C_v/N$ = {Cv_per_N:.4f} $\pm$ {cv_sem:.4f}" + "\n"
           rf"$\sigma^2(U)$ = {thermo['U_var']:.2f}" + "\n"
           rf"$T^*$ = {temperature:.1f},   $N$ = {n_particles}")
    ax_cv.text(0.98, 0.98, txt, transform=ax_cv.transAxes, fontsize=8, va='top', ha='right', bbox=dict(facecolor='white', edgecolor='black', alpha=0.95, boxstyle='round,pad=0.4'))
    ax_cv.set_title(r'Heat Capacity $C_v/N$ — fluctuation formula', pad=6); ax_cv.set_xlabel('Block index'); ax_cv.set_ylabel(r'$C_v/N$  ($k_B = 1$)')
    ax_cv.set_xticks(block_ids); ax_cv.legend(fontsize=8, loc='upper left'); ax_cv.grid(True, axis='y')

# ===================================================================== #
# MAIN SIMULATION
# ===================================================================== #

def run_soft_rpm_benchmark(temperature=5.0, steps=100000, k_max_int=8, rdf_every=1000):
    np.random.seed(42)

    box_length  = 8.0
    n_side      = 6          # N = 216
    sigma, epsilon = 1.0, 1.0
    r_cut       = box_length / 2.0
    alpha       = 3.0 / r_cut
    max_disp    = 0.3
    equil_steps = steps // 2

    positions, charges = generate_soft_rpm_crystal(n_side, box_length)
    n_particles = len(charges)
    positions_init = positions.copy()
    
    # Logical O(1) pre-allocation
    all_idx = np.arange(n_particles)

    k_vecs, weights = initialize_k_space(box_length, alpha, k_max_int)

    total_energy, Sk_current = compute_absolute_total_energy(
        positions, charges, box_length, r_cut, alpha, k_vecs, weights, sigma, epsilon
    )

    print(f"Soft-RPM Ewald MC | N={n_particles} | K-vecs={len(k_vecs)} | T*={temperature} | {steps} steps")
    print(f"Equilibration: {equil_steps} | Production: {steps - equil_steps}")
    print(f"Initial E: {total_energy:.3f}")

    energy_history   = [total_energy]
    acc_rate_history = []
    local_accepted   = 0
    total_accepted   = 0
    acc_rate         = 0.0
    start_t          = time.time()
    rdf_snapshots    = []

    for step in range(1, steps + 1):
        i     = np.random.randint(n_particles)
        r_old = positions[i].copy()
        r_new = r_old + (np.random.rand(3) - 0.5) * max_disp
        r_new %= box_length

        delta_e_real = compute_real_space_delta(
            i, r_old, r_new, positions, charges, all_idx,
            box_length, r_cut, alpha, sigma, epsilon
        )
        if np.isinf(delta_e_real):
            energy_history.append(total_energy)
            continue

        delta_e_recip, Sk_trial = compute_reciprocal_space_delta(
            r_old, r_new, charges[i], k_vecs, weights, Sk_current
        )
        delta_e_total = delta_e_real + delta_e_recip

        if delta_e_total < 0 or np.random.rand() < np.exp(-delta_e_total / temperature):
            positions[i]  = r_new
            Sk_current     = Sk_trial
            total_energy  += delta_e_total
            local_accepted += 1
            total_accepted += 1

        energy_history.append(total_energy)

        if step % 200 == 0:
            acc_rate = local_accepted / 200.0
            acc_rate_history.append((step, acc_rate * 100))
            if step <= equil_steps:      # adapt only during equilibration
                if acc_rate > 0.55: max_disp *= 1.05
                elif acc_rate < 0.45: max_disp *= 0.95
                max_disp   = np.clip(max_disp, 0.01, box_length / 4)
            local_accepted = 0

        if step > equil_steps and step % rdf_every == 0:
            rdf_snapshots.append(positions.copy())

        if step % 500 == 0:
            exact_energy, Sk_exact = compute_absolute_total_energy(
                positions, charges, box_length, r_cut, alpha, k_vecs, weights, sigma, epsilon
            )
            if Sk_exact is None or not np.isfinite(exact_energy):
                continue
            Sk_current   = Sk_exact
            total_energy = exact_energy
            energy_history[-1] = total_energy

        if step % 10000 == 0:
            elapsed = time.time() - start_t
            g_acc   = total_accepted / step * 100
            print(f"  Step {step:7d} | Acc: {g_acc:4.1f}% | E: {total_energy:10.3f} | {10000/elapsed:.0f} steps/s")
            start_t = time.time()

        if step == equil_steps:
            print(f"  → Equilibration done. E={total_energy:.3f}. Production starts.")

    print("Computing thermodynamics and g(r)...")
    thermo = compute_thermodynamics(energy_history, n_particles, temperature, n_blocks=10)
    thermo['acceptance'] = total_accepted / steps
    print(f"<U>/N = {thermo['U_mean']/n_particles:.4f} +- {thermo['U_sem']/n_particles:.4f} | Cv/N = {thermo['Cv_per_N']:.4f} +- {thermo['cv_sem']:.4f} | acceptance {100*total_accepted/steps:.1f}% | g(r) samples {len(rdf_snapshots)}")

    # ================================================================= #
    # DASHBOARD 
    # ================================================================= #
    fig = plt.figure(figsize=(18, 20), facecolor='white')
    fig.suptitle(
        rf"Soft-RPM Ewald MC  |  $N$={n_particles}  |  $T^*$={temperature}  |  "
        rf"$\alpha R_c$={alpha*r_cut:.1f}  |  {steps} steps  "
        rf"(equil={equil_steps} | prod={steps-equil_steps})",
        fontsize=14, fontweight='bold', y=0.995
    )

    gs = gridspec.GridSpec(4, 4, figure=fig,
                           height_ratios=[1.3, 1.0, 1.0, 1.0],
                           hspace=0.65, wspace=0.38,
                           left=0.07, right=0.97, top=0.965, bottom=0.04)

    # ---- Row 0: initial config | final config | potential (span 2) ----
    ax3d_i = fig.add_subplot(gs[0, 0], projection='3d')
    plot_snapshot(positions_init, charges, box_length, ax3d_i, 'Initial Crystal')

    ax3d_f = fig.add_subplot(gs[0, 1], projection='3d')
    plot_snapshot(positions, charges, box_length, ax3d_f, f'Final State  ($T^*$={temperature})')

    ax_pot = fig.add_subplot(gs[0, 2:])
    plot_ewald_potential(alpha, r_cut, ax_pot)

    # ---- Row 1: absolute energy convergence | acceptance rate ----
    ax_e = fig.add_subplot(gs[1, :2])
    steps_arr = np.arange(len(energy_history))
    ax_e.plot(steps_arr, energy_history, color='#1f77b4', linewidth=0.5, alpha=0.5)
    window = max(steps // 100, 10)
    rolled = np.convolve(energy_history, np.ones(window)/window, mode='valid')
    ax_e.plot(np.arange(window - 1, len(energy_history)), rolled, color='black', linewidth=2.0, label=f'Rolling mean ({window} steps)')
    ax_e.axvline(equil_steps, color='#ff7f0e', linewidth=1.5, linestyle='--', label='Equilibration end')
    ax_e.set_title('Absolute Energy Convergence', pad=6); ax_e.set_xlabel('MC Steps'); ax_e.set_ylabel('Total Energy U'); ax_e.legend(fontsize=9); ax_e.grid(True)

    ax_acc = fig.add_subplot(gs[1, 2:])
    steps_acc, rates_plot = zip(*acc_rate_history)
    ax_acc.plot(steps_acc, rates_plot, color='#8c564b', linewidth=1.5, marker='o', markersize=2, markevery=max(len(steps_acc)//40, 1))
    ax_acc.axhline(50, color='#ff7f0e', linestyle='--', linewidth=1.5, label='Target 50%')
    ax_acc.fill_between(steps_acc, 45, 55, alpha=0.10, color='#ff7f0e')
    ax_acc.axvline(equil_steps, color='gray', linestyle=':', linewidth=1.0)
    ax_acc.set_title('Local Acceptance Rate (per 200 steps)', pad=6); ax_acc.set_xlabel('MC Steps'); ax_acc.set_ylabel('Acceptance (%)'); ax_acc.set_ylim(0, 100); ax_acc.legend(fontsize=9); ax_acc.grid(True)

    # ---- Row 2: g+-(r) | g++ and g-- ----
    ax_rdf1 = fig.add_subplot(gs[2, :2])
    ax_rdf2 = fig.add_subplot(gs[2, 2:])
    print("Computing g(r)...")
    plot_rdf(rdf_snapshots, charges, box_length, ax_rdf1, ax_rdf2)

    # ---- Row 3: thermodynamic collector ----
    ax_conv = fig.add_subplot(gs[3, :2])
    ax_hist = fig.add_subplot(gs[3, 2])
    ax_cv   = fig.add_subplot(gs[3, 3])
    plot_thermodynamics(thermo, temperature, n_particles, steps, ax_conv, ax_hist, ax_cv)

    # Save locally to avoid path errors
    plt.savefig('softrpm_dashboard.png', dpi=150, bbox_inches='tight', facecolor='white')
    print("Dashboard saved → softrpm_dashboard.png")
    plt.show()

if __name__ == "__main__":
    run_soft_rpm_benchmark(temperature=5.0, steps=100000, k_max_int=8)

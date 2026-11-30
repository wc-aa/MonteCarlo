import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.special import erfc
import time

# ===================================================================== #
# THEME "PAPER ACADEMIC" 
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
# PART 1: EWALD ENGINE (3D sum + slab correction)
# ===================================================================== #

def initialize_k_space(box_length, alpha, k_max_int):
    k_vecs, weights = [], []
    prefactor = 2 * np.pi / (box_length**3)
    k_sq_max  = (2 * np.pi * k_max_int / box_length)**2

    for kx in range(-k_max_int, k_max_int + 1):
        for ky in range(-k_max_int, k_max_int + 1):
            for kz in range(-k_max_int, k_max_int + 1):
                if kx == 0 and ky == 0 and kz == 0: continue
                k_vec = (2 * np.pi / box_length) * np.array([kx, ky, kz])
                k_sq  = np.dot(k_vec, k_vec)
                if k_sq > k_sq_max: continue
                weight = prefactor * (np.exp(-k_sq / (4 * alpha**2)) / k_sq)
                k_vecs.append(k_vec)
                weights.append(weight)
    return np.array(k_vecs), np.array(weights)

def compute_global_Sk(positions, charges, k_vecs):
    return np.dot(np.exp(1j * np.dot(k_vecs, positions.T)), charges)

def compute_absolute_total_energy(positions, charges, box_length, r_cut, alpha, k_vecs, weights, sigma, epsilon):
    """O(N^2) exact energy used only for initialization and drift purge."""
    n = len(charges); d_min = 1e-6; e_real = 0.0

    for i in range(n - 1):
        rij = positions[i] - positions[i+1:]
        rij[:, :2] -= box_length * np.round(rij[:, :2] / box_length)  # MIC X,Y only
        d = np.linalg.norm(rij, axis=1)
        if np.any(d < d_min): return np.inf, None
        mask  = d < r_cut
        d_cut = d[mask]
        q_pairs = charges[i] * charges[i+1:][mask]
        e_real += np.sum(4.0 * epsilon * (sigma / d_cut)**12 + q_pairs * erfc(alpha * d_cut) / d_cut)

    Sk      = compute_global_Sk(positions, charges, k_vecs)
    e_recip = np.sum(weights * np.abs(Sk)**2)
    e_self  = -(alpha / np.sqrt(np.pi)) * np.sum(charges**2)
    return e_real + e_recip + e_self, Sk

def compute_real_space_delta(i, r_old, r_new, positions, charges, all_idx, box_length, r_cut, alpha, sigma, epsilon):
    q_i = charges[i]; d_min = 1e-6
    mask_others = all_idx != i
    pos_o  = positions[mask_others]
    q_o    = charges[mask_others]

    def local_e(r_target):
        rij = r_target - pos_o
        rij[:, :2] -= box_length * np.round(rij[:, :2] / box_length) # MIC XY only
        d = np.linalg.norm(rij, axis=1) 
        if np.any(d < d_min): return np.inf
        mask = d < r_cut
        d_m  = d[mask]
        return np.sum(4.0 * epsilon * (sigma / d_m)**12 + q_i * q_o[mask] * erfc(alpha * d_m) / d_m)

    e_new = local_e(r_new)
    if np.isinf(e_new): return np.inf
    return e_new - local_e(r_old)

def compute_reciprocal_delta(r_old, r_new, q_i, k_vecs, weights, Sk):
    delta_Sk = q_i * (np.exp(1j * np.dot(k_vecs, r_new)) - np.exp(1j * np.dot(k_vecs, r_old)))
    de = np.sum(weights * (2 * np.real(np.conj(Sk) * delta_Sk) + np.abs(delta_Sk)**2))
    return de, Sk + delta_Sk

# ===================================================================== #
# PART 2: SLAB GEOMETRY
# ===================================================================== #

def wall_energy_total(z, z_min, z_max, k=50.0):
    return np.sum(np.where(z < z_min, k*(z_min-z)**2, np.where(z > z_max, k*(z-z_max)**2, 0.0)))

def wall_delta(z_old, z_new, z_min, z_max, k=50.0):
    def ew(z):
        if z < z_min: return k*(z_min-z)**2
        if z > z_max: return k*(z-z_max)**2
        return 0.0
    return ew(z_new) - ew(z_old)

def yb_delta(q_i, z_old_c, z_new_c, Mz, volume):
    """Yeh-Berkowitz slab correction incremental update."""
    dMz    = q_i * (z_new_c - z_old_c)
    Mz_new = Mz + dMz
    de     = (2 * np.pi / volume) * (Mz_new**2 - Mz**2)
    return de, Mz_new

# ===================================================================== #
# PART 3: THERMODYNAMIC COLLECTOR
# ===================================================================== #

def compute_thermodynamics(energy_history, mz_history, n_particles, temperature, n_blocks=10):
    half  = len(energy_history) // 2
    prod  = np.array(energy_history[half:])
    mz    = np.array(mz_history[half:])
    n_prod = len(prod)

    U_mean   = np.mean(prod)
    U_var    = np.var(prod, ddof=1)
    Cv_per_N = U_var / (temperature**2 * n_particles)

    bs = n_prod // n_blocks
    block_means = np.array([np.mean(prod[k*bs:(k+1)*bs]) for k in range(n_blocks)])
    block_cv    = np.array([np.var( prod[k*bs:(k+1)*bs], ddof=1) / (temperature**2 * n_particles) for k in range(n_blocks)])
    U_sem  = np.std(block_means, ddof=1) / np.sqrt(n_blocks)
    cv_sem = np.std(block_cv,    ddof=1) / np.sqrt(n_blocks)

    running_mean = np.cumsum(prod) / np.arange(1, n_prod + 1)
    hist_counts, hist_edges = np.histogram(prod, bins=35, density=True)
    hist_centers = 0.5 * (hist_edges[:-1] + hist_edges[1:])
    gauss = (np.exp(-0.5 * ((hist_centers - U_mean)**2 / U_var)) / np.sqrt(2 * np.pi * U_var))

    Mz_mean = np.mean(mz)
    Mz_std  = np.std(mz, ddof=1)

    return {'U_mean': U_mean, 'U_sem': U_sem, 'U_var': U_var, 'Cv_per_N': Cv_per_N, 'cv_sem': cv_sem, 'block_cv': block_cv, 'block_means': block_means, 'n_blocks': n_blocks, 'n_prod': n_prod, 'prod': prod, 'running_mean': running_mean, 'hist_counts': hist_counts, 'hist_centers': hist_centers, 'gauss': gauss, 'mz_prod': mz, 'Mz_mean': Mz_mean, 'Mz_std': Mz_std}

# ===================================================================== #
# PART 4: VISUALIZATION COMPONENTS
# ===================================================================== #

def plot_slab_snapshot(positions, charges, box_length, z_min, z_max, ax3d, title):
    pos_c = positions[charges > 0]
    pos_a = positions[charges < 0]
    
    ax3d.scatter(pos_c[:,0], pos_c[:,1], pos_c[:,2], c='#d62728', s=8, alpha=0.8, edgecolors='black', linewidth=0.2, depthshade=True)
    ax3d.scatter(pos_a[:,0], pos_a[:,1], pos_a[:,2], c='#1f77b4', s=8, alpha=0.8, edgecolors='black', linewidth=0.2, depthshade=True)

    xx, yy = np.meshgrid([0, box_length], [0, box_length])
    for z_wall in [z_min, z_max]:
        ax3d.plot_surface(xx, yy, np.full_like(xx, z_wall), color='gray', alpha=0.2, edgecolor='none')

    ax3d.set_xlim(0, box_length); ax3d.set_ylim(0, box_length); ax3d.set_zlim(0, box_length)
    ax3d.set_title(title, pad=8, fontsize=10); ax3d.tick_params(labelsize=0)
    ax3d.set_xlabel('x', fontsize=7, labelpad=-8); ax3d.set_ylabel('y', fontsize=7, labelpad=-8); ax3d.set_zlabel('z', fontsize=7, labelpad=-8)

def plot_ewald_potential(alpha, r_cut, ax):
    r    = np.linspace(0.3, r_cut * 1.1, 500)
    mask = r <= r_cut
    v_coul  = np.where(mask, 1.0 / r, np.nan)
    v_ewald = np.where(mask, erfc(alpha * r) / r, np.nan)

    ax.axvline(r_cut, color='black', linestyle=':', linewidth=1.0)
    ax.axhline(0,     color='black', linestyle='-',  linewidth=0.4)
    ax.plot(r, v_coul,  color='gray',    linewidth=1.5, linestyle='--', label='Coulomb $1/r$')
    ax.plot(r, v_ewald, color='#1f77b4', linewidth=2.5, label=rf'Ewald real  $\mathrm{{erfc}}(\alpha r)/r$  ($\alpha={alpha:.2f}$)')
    ax.scatter([r_cut], [erfc(alpha*r_cut)/r_cut], color='white', edgecolor='black', s=40, zorder=5)
    ax.set_xlim(0.3, r_cut * 1.05); ax.set_ylim(-0.1, max(2.5, 1.2/r_cut))
    ax.set_title('Real-space Ewald Potential', pad=6); ax.set_xlabel(r'$r / \sigma$'); ax.set_ylabel(r'$V(r)$')
    ax.legend(fontsize=8); ax.grid(True)

def plot_z_density(positions, charges, box_length, z_min, z_max, ax):
    n_bins = 60
    bins   = np.linspace(0, box_length, n_bins + 1)
    z_c    = positions[charges > 0, 2]
    z_a    = positions[charges < 0, 2]
    bin_vol = (box_length / n_bins) * box_length**2

    h_c, _ = np.histogram(z_c, bins=bins)
    h_a, _ = np.histogram(z_a, bins=bins)
    centers = 0.5 * (bins[:-1] + bins[1:])

    ax.bar(centers, h_c / bin_vol, width=box_length/n_bins, color='#d62728', alpha=0.55, label='Cations (+)', edgecolor='none')
    ax.bar(centers, -h_a / bin_vol, width=box_length/n_bins, color='#1f77b4', alpha=0.55, label='Anions (−)', edgecolor='none')
    ax.axhline(0, color='black', linewidth=0.6)
    ax.axvline(z_min, color='gray', linestyle='--', linewidth=1.2, label='Slab walls')
    ax.axvline(z_max, color='gray', linestyle='--', linewidth=1.2)
    ax.set_title(r'Density Profile $\rho(z)$  (final config)', pad=6); ax.set_xlabel(r'$z / \sigma$'); ax.set_ylabel(r'$\rho(z)$  [a.u.]')
    ax.legend(fontsize=8); ax.grid(True)

def plot_thermodynamics(thermo, temperature, n_particles, steps, ax_conv, ax_hist, ax_cv):
    prod         = thermo['prod']
    n_prod       = thermo['n_prod']
    U_mean       = thermo['U_mean']
    U_sem        = thermo['U_sem']
    Cv_per_N     = thermo['Cv_per_N']
    cv_sem       = thermo['cv_sem']
    running_mean = thermo['running_mean']

    x_prod = np.arange(steps + 1 - n_prod, steps + 1)

    ax_conv.plot(x_prod, prod, color='#1f77b4', linewidth=0.5, alpha=0.35, label='U(t)  production')
    ax_conv.plot(x_prod, running_mean, color='black', linewidth=2.0, label=r'Running $\langle U \rangle$')
    ax_conv.axhline(U_mean, color='#d62728', linestyle='--', linewidth=1.5, label=rf'$\langle U \rangle = {U_mean:.1f} \pm {U_sem:.1f}$')
    ax_conv.fill_between(x_prod, U_mean - U_sem, U_mean + U_sem, color='#d62728', alpha=0.10, label='±1 SEM (block)')
    ax_conv.set_title(r'Energy Convergence  $\langle U \rangle$  (production phase)', pad=6); ax_conv.set_xlabel('MC Steps'); ax_conv.set_ylabel('Total Energy U')
    ax_conv.legend(fontsize=8, loc='lower right'); ax_conv.grid(True)

    dw = thermo['hist_centers'][1] - thermo['hist_centers'][0]
    ax_hist.bar(thermo['hist_centers'], thermo['hist_counts'], width=dw, color='#1f77b4', alpha=0.65, edgecolor='black', linewidth=0.5, label='P(U) histogram')
    ax_hist.plot(thermo['hist_centers'], thermo['gauss'], color='#d62728', linewidth=2.0, label=rf'Gaussian  ($\sigma$={np.sqrt(thermo["U_var"]):.1f})')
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
# PART 5: MAIN SIMULATION
# ===================================================================== #

def run_slab_simulation(temperature=3.0, steps=120000):
    np.random.seed(42)
    n_particles = 216
    box_length  = 18.0
    volume      = box_length**3

    z_min    = 7.0
    z_max    = 11.0
    z_center = box_length / 2.0

    sigma, epsilon = 1.0, 1.0
    r_cut     = 5.0
    alpha     = 3.0 / r_cut    
    k_max_int = 7
    stiffness = 50.0
    max_disp  = 0.3

    equil_steps = steps // 2
    purge_every = 500           

    positions = np.zeros((n_particles, 3))
    positions[:, 0] = np.random.rand(n_particles) * box_length
    positions[:, 1] = np.random.rand(n_particles) * box_length
    positions[:, 2] = z_min + np.random.rand(n_particles) * (z_max - z_min)

    charges = np.ones(n_particles)
    charges[:n_particles//2] = -1.0
    np.random.shuffle(charges)
    
    all_idx = np.arange(n_particles)
    positions_init = positions.copy()
    k_vecs, weights = initialize_k_space(box_length, alpha, k_max_int)
    print(f"Slab Ewald MC | N={n_particles} | K-vecs={len(k_vecs)} | αRc={alpha*r_cut:.1f} | {steps} steps")

    Mz_current  = np.sum(charges * (positions[:, 2] - z_center))
    ewald_e, Sk = compute_absolute_total_energy(positions, charges, box_length, r_cut, alpha, k_vecs, weights, sigma, epsilon)
    wall_e      = wall_energy_total(positions[:, 2], z_min, z_max, stiffness)
    yb_e        = (2 * np.pi / volume) * Mz_current**2
    total_energy = ewald_e + wall_e + yb_e

    energy_history   = [total_energy]
    mz_history       = [Mz_current]
    acc_rate_history = []
    local_acc = 0; total_acc = 0; start_t   = time.time()

    for step in range(1, steps + 1):
        i     = np.random.randint(n_particles)
        r_old = positions[i].copy()
        r_new = r_old + (np.random.rand(3) - 0.5) * max_disp

        # TOPOLOGICAL DECOUPLING: wrap X,Y only
        r_new[:2] %= box_length

        de_real = compute_real_space_delta(i, r_old, r_new, positions, charges, all_idx, box_length, r_cut, alpha, sigma, epsilon)
        if np.isinf(de_real):
            energy_history.append(total_energy); mz_history.append(Mz_current)
            continue

        de_recip, Sk_trial = compute_reciprocal_delta(r_old, r_new, charges[i], k_vecs, weights, Sk)
        de_wall = wall_delta(r_old[2], r_new[2], z_min, z_max, stiffness)
        de_yb, Mz_trial = yb_delta(charges[i], r_old[2] - z_center, r_new[2] - z_center, Mz_current, volume)

        delta_e = de_real + de_recip + de_wall + de_yb

        if delta_e < 0 or np.random.rand() < np.exp(-delta_e / temperature):
            positions[i] = r_new
            Sk            = Sk_trial
            Mz_current    = Mz_trial
            total_energy += delta_e
            total_acc    += 1
            local_acc    += 1

        energy_history.append(total_energy)
        mz_history.append(Mz_current)

        if step % 200 == 0:
            rate = local_acc / 200.0
            acc_rate_history.append((step, rate * 100))
            if step <= equil_steps:     # adapt only during equilibration; frozen in production (detailed balance)
                if rate > 0.55: max_disp *= 1.05
                elif rate < 0.45: max_disp *= 0.95
                max_disp  = np.clip(max_disp, 0.01, box_length / 4)
            local_acc = 0

        if step % purge_every == 0:
            margin = 1.0
            escaped = (np.any(positions[:, 2] < z_min - margin) or np.any(positions[:, 2] > z_max + margin))
            if escaped: print(f"  WARNING: particle escaped at step {step}!")

            exact_e, Sk_exact = compute_absolute_total_energy(positions, charges, box_length, r_cut, alpha, k_vecs, weights, sigma, epsilon)
            if Sk_exact is None or not np.isfinite(exact_e): continue

            Mz_exact     = np.sum(charges * (positions[:, 2] - z_center))
            wall_exact   = wall_energy_total(positions[:, 2], z_min, z_max, stiffness)
            yb_exact     = (2 * np.pi / volume) * Mz_exact**2

            Sk            = Sk_exact
            Mz_current    = Mz_exact
            total_energy  = exact_e + wall_exact + yb_exact
            energy_history[-1] = total_energy
            mz_history[-1]     = Mz_current

        if step % 10000 == 0:
            elapsed = time.time() - start_t
            g_acc   = total_acc / step * 100
            print(f"  Step {step:7d} | Acc: {g_acc:4.1f}% | Mz: {Mz_current:7.3f} | E: {total_energy:10.2f} | {10000/elapsed:.0f} steps/s")
            start_t = time.time()

    thermo = compute_thermodynamics(energy_history, mz_history, n_particles, temperature, n_blocks=10)

    # ================================================================= #
    # DASHBOARD
    # ================================================================= #
    fig = plt.figure(figsize=(18, 20), facecolor='white')
    fig.suptitle(rf"Slab Ewald MC  |  $N$={n_particles}  |  $T^*$={temperature}  |  $\alpha R_c$={alpha*r_cut:.1f}  |  {steps} steps", fontsize=14, fontweight='bold', y=0.995)
    gs = gridspec.GridSpec(4, 4, figure=fig, height_ratios=[1.3, 1.0, 1.0, 1.0], hspace=0.65, wspace=0.38, left=0.07, right=0.97, top=0.965, bottom=0.04)

    ax3d_i = fig.add_subplot(gs[0, 0], projection='3d')
    plot_slab_snapshot(positions_init, charges, box_length, z_min, z_max, ax3d_i, 'Initial Configuration')

    ax3d_f = fig.add_subplot(gs[0, 1], projection='3d')
    plot_slab_snapshot(positions, charges, box_length, z_min, z_max, ax3d_f, f'Final Configuration  ($T^*$={temperature})')

    ax_rho = fig.add_subplot(gs[0, 2])
    plot_z_density(positions, charges, box_length, z_min, z_max, ax_rho)

    ax_pot = fig.add_subplot(gs[0, 3])
    plot_ewald_potential(alpha, r_cut, ax_pot)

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

    ax_mz = fig.add_subplot(gs[2, :2])
    mz_arr = np.array(mz_history)
    ax_mz.plot(np.arange(len(mz_arr)), mz_arr, color='#2ca02c', linewidth=0.5, alpha=0.6)
    window_mz = max(steps // 100, 10)
    rolled_mz = np.convolve(mz_arr, np.ones(window_mz)/window_mz, mode='valid')
    ax_mz.plot(np.arange(window_mz - 1, len(mz_arr)), rolled_mz, color='black', linewidth=1.8, label=f'Rolling mean ({window_mz} steps)')
    ax_mz.axhline(0, color='#d62728', linestyle='--', linewidth=1.2, label=r'$\langle M_z \rangle = 0$  (expected)')
    ax_mz.axvline(equil_steps, color='#ff7f0e', linewidth=1.2, linestyle=':', alpha=0.8)
    ax_mz.set_title(r'Macroscopic Dipole  $M_z$  Fluctuations', pad=6); ax_mz.set_xlabel('MC Steps'); ax_mz.set_ylabel(r'$M_z = \sum q_i z_i$'); ax_mz.legend(fontsize=8); ax_mz.grid(True)

    ax_mzdist = fig.add_subplot(gs[2, 2:])
    mz_prod = thermo['mz_prod']
    h_mz, edges_mz = np.histogram(mz_prod, bins=40, density=True)
    centers_mz = 0.5 * (edges_mz[:-1] + edges_mz[1:])
    ax_mzdist.bar(centers_mz, h_mz, width=(centers_mz[1]-centers_mz[0]), color='#2ca02c', alpha=0.65, edgecolor='black', linewidth=0.5, label=r'$P(M_z)$  histogram')
    mz_var = thermo['Mz_std']**2; mz_mean = thermo['Mz_mean']
    gauss_mz = (np.exp(-0.5*((centers_mz - mz_mean)**2 / mz_var)) / np.sqrt(2 * np.pi * mz_var))
    ax_mzdist.plot(centers_mz, gauss_mz, color='#d62728', linewidth=2.0, label=rf'Gaussian fit  ($\sigma_{{M_z}}$={thermo["Mz_std"]:.3f})')
    ax_mzdist.axvline(mz_mean, color='#ff7f0e', linewidth=1.5, linestyle='--', label=rf'$\langle M_z \rangle = {mz_mean:.3f}$')
    ax_mzdist.set_title(r'Dipole Distribution $P(M_z)$  — production phase', pad=6); ax_mzdist.set_xlabel(r'$M_z$'); ax_mzdist.set_ylabel('Probability density'); ax_mzdist.legend(fontsize=8); ax_mzdist.grid(True)

    ax_conv = fig.add_subplot(gs[3, :2]); ax_hist = fig.add_subplot(gs[3, 2]); ax_cv   = fig.add_subplot(gs[3, 3])
    plot_thermodynamics(thermo, temperature, n_particles, steps, ax_conv, ax_hist, ax_cv)

    plt.savefig('slab_dashboard.png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.show()

if __name__ == "__main__":
    run_slab_simulation(temperature=3.0, steps=120000)

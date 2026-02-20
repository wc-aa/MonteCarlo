import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle
from scipy.special import erfc
import time

# ===================================================================== #
# THEME CONFIGURATION (ACADEMIC PAPER)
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
# PART 1: CELL LIST ARCHITECTURE (O(N) neighbor search)
# ===================================================================== #

class CellList:
    def __init__(self, box_length, r_cut):
        self.box_length = box_length
        self.n_cells_1d = int(np.floor(box_length / r_cut))
        if self.n_cells_1d < 3:
            raise ValueError("Box too small for Cell Lists (need >= 3 cells per dimension).")
        self.cell_size = box_length / self.n_cells_1d
        self.cells = {}
        self.particle_to_cell = {}

    def get_cell_index(self, pos):
        pos_wrapped = np.mod(pos, self.box_length)
        idx = np.floor(pos_wrapped / self.cell_size).astype(int)
        return tuple(np.clip(idx, 0, self.n_cells_1d - 1))

    def build(self, positions):
        self.cells = {}
        self.particle_to_cell = {}
        for i, pos in enumerate(positions):
            c_idx = self.get_cell_index(pos)
            if c_idx not in self.cells:
                self.cells[c_idx] = []
            self.cells[c_idx].append(i)
            self.particle_to_cell[i] = c_idx

    def get_neighbor_indices(self, pos):
        c_idx = self.get_cell_index(pos)
        neighbors = []
        for dx in [-1, 0, 1]:
            for dy in [-1, 0, 1]:
                for dz in [-1, 0, 1]:
                    nx = (c_idx[0] + dx) % self.n_cells_1d
                    ny = (c_idx[1] + dy) % self.n_cells_1d
                    nz = (c_idx[2] + dz) % self.n_cells_1d
                    n_idx = (nx, ny, nz)
                    if n_idx in self.cells:
                        neighbors.extend(self.cells[n_idx])
        return neighbors

    def update_particle(self, particle_idx, old_pos, new_pos):
        old_c = self.particle_to_cell[particle_idx]
        new_c = self.get_cell_index(new_pos)
        if old_c != new_c:
            self.cells[old_c].remove(particle_idx)
            if new_c not in self.cells:
                self.cells[new_c] = []
            self.cells[new_c].append(particle_idx)
            self.particle_to_cell[particle_idx] = new_c


# ===================================================================== #
# PART 2: WOLF POTENTIAL (C0 Damped Shifted Coulomb)
# ===================================================================== #

def compute_wolf_absolute_energy(positions, charges, box_length, r_cut, alpha, sigma, epsilon):
    """O(N^2) exact energy used only for initialization and periodic drift purge."""
    n_particles = len(charges)
    e_real = 0.0
    shift_term = erfc(alpha * r_cut) / r_cut

    for i in range(n_particles - 1):
        rij = positions[i] - positions[i+1:]
        rij -= box_length * np.round(rij / box_length)
        d = np.linalg.norm(rij, axis=1)
        mask = d < r_cut
        d_cut = d[mask]
        q_pairs = charges[i] * charges[i+1:][mask]
        e_rep   = 4.0 * epsilon * (sigma / d_cut)**12
        v_wolf  = q_pairs * (erfc(alpha * d_cut) / d_cut - shift_term)
        e_real += np.sum(e_rep + v_wolf)

    self_wolf = -0.5 * np.sum(charges**2) * (shift_term + 2.0 * alpha / np.sqrt(np.pi))
    return e_real + self_wolf

def compute_wolf_delta_vectorized(i, r_old, r_new, positions, charges, cell_list,
                                  box_length, r_cut, alpha, sigma, epsilon):
    """O(1) incremental Wolf energy delta via Cell List neighbor lookup."""
    shift_term = erfc(alpha * r_cut) / r_cut
    q_i = charges[i]

    def eval_local_energy(pos_target, skip_idx):
        idx_neighbors = cell_list.get_neighbor_indices(pos_target)
        if skip_idx in idx_neighbors:
            idx_neighbors.remove(skip_idx)
        if not idx_neighbors:
            return 0.0
        pos_n = positions[idx_neighbors]
        q_n   = charges[idx_neighbors]
        rij   = pos_target - pos_n
        rij  -= box_length * np.round(rij / box_length)
        d     = np.linalg.norm(rij, axis=1)
        mask  = d < r_cut
        if not np.any(mask):
            return 0.0
        d_mask = d[mask]
        q_mask = q_n[mask]
        e_rep  = np.sum(4.0 * epsilon * (sigma / d_mask)**12)
        v_wolf = q_i * q_mask * (erfc(alpha * d_mask) / d_mask - shift_term)
        return e_rep + np.sum(v_wolf)

    return eval_local_energy(r_new, i) - eval_local_energy(r_old, i)


# ===================================================================== #
# PART 3: RADIAL DISTRIBUTION FUNCTION
# ===================================================================== #

def compute_rdf(positions, charges, box_length, n_bins=80, r_max=None):
    if r_max is None:
        r_max = box_length / 2.0
    bins      = np.linspace(0, r_max, n_bins + 1)
    r_centers = 0.5 * (bins[:-1] + bins[1:])
    pos_cat   = positions[charges > 0]
    pos_ani   = positions[charges < 0]
    n_cat, n_ani, n = len(pos_cat), len(pos_ani), len(positions)
    rho = n / box_length**3

    def pair_hist(posA, posB, same):
        hist = np.zeros(n_bins)
        for i in range(len(posA)):
            start = i + 1 if same else 0
            rij   = posA[i] - posB[start:]
            rij  -= box_length * np.round(rij / box_length)
            d     = np.linalg.norm(rij, axis=1)
            h, _  = np.histogram(d[d < r_max], bins=bins)
            hist += h
        return hist

    hist_pm = pair_hist(pos_cat, pos_ani, False)
    hist_pp = pair_hist(pos_cat, pos_cat, True)
    hist_mm = pair_hist(pos_ani, pos_ani, True)
    shell   = (4.0/3.0) * np.pi * (bins[1:]**3 - bins[:-1]**3)

    g_pm = hist_pm / np.where(n_cat * n_ani * rho * shell / n > 1e-9, n_cat * n_ani * rho * shell / n, 1)
    g_pp = hist_pp / np.where(0.5 * n_cat * (n_cat-1) * rho * shell / n > 1e-9, 0.5 * n_cat * (n_cat-1) * rho * shell / n, 1)
    g_mm = hist_mm / np.where(0.5 * n_ani * (n_ani-1) * rho * shell / n > 1e-9, 0.5 * n_ani * (n_ani-1) * rho * shell / n, 1)
    return r_centers, g_pm, g_pp, g_mm


# ===================================================================== #
# PART 4: VISUALIZATION COMPONENTS
# ===================================================================== #

def plot_cell_list_diagram(positions, charges, cell_list, box_length, r_cut, ax, highlight_particle=42):
    nc = cell_list.n_cells_1d
    cs = cell_list.cell_size

    for ix in range(nc):
        for iy in range(nc):
            rect = Rectangle((ix*cs, iy*cs), cs, cs, linewidth=0.5, edgecolor='#cccccc', facecolor='none')
            ax.add_patch(rect)

    hp   = highlight_particle
    home = cell_list.particle_to_cell[hp]

    for dx in [-1, 0, 1]:
        for dy in [-1, 0, 1]:
            nx = (home[0] + dx) % nc
            ny = (home[1] + dy) % nc
            is_home  = (nx == home[0] and ny == home[1])
            bg_color = '#b3d9ff' if is_home else '#e6f2ff'
            rect = Rectangle((nx*cs, ny*cs), cs, cs, linewidth=1.2, edgecolor='#0066cc', facecolor=bg_color, alpha=0.6)
            ax.add_patch(rect)

    mask_z   = np.abs(positions[:, 2] - positions[hp, 2]) < cs * 1.5
    pos_sl   = positions[mask_z]
    chg_sl   = charges[mask_z]

    ax.scatter(pos_sl[chg_sl > 0, 0], pos_sl[chg_sl > 0, 1], s=15, c='#ff9999', alpha=0.6, zorder=2)
    ax.scatter(pos_sl[chg_sl < 0, 0], pos_sl[chg_sl < 0, 1], s=15, c='#99ccff', alpha=0.6, zorder=2)

    nb_idx    = cell_list.get_neighbor_indices(positions[hp])
    nb_slice  = [j for j in nb_idx if mask_z[j] and j != hp]
    if nb_slice:
        ax.scatter(positions[nb_slice, 0], positions[nb_slice, 1], s=50, c='gold', edgecolors='black', linewidth=0.8, zorder=3)

    ax.scatter(positions[hp, 0], positions[hp, 1], s=180, c='#2ca02c', marker='*', edgecolors='black', linewidth=1.0, zorder=5)

    theta = np.linspace(0, 2*np.pi, 200)
    ax.plot(positions[hp, 0] + r_cut*np.cos(theta), positions[hp, 1] + r_cut*np.sin(theta), '--', color='#2ca02c', linewidth=1.5, alpha=0.9, label=r'$r_c$')

    ax.set_xlim(0, box_length); ax.set_ylim(0, box_length); ax.set_aspect('equal')
    ax.set_title(f'Cell List XY Slice (Particle {hp}, marker=*)', pad=6)
    ax.set_xlabel('x'); ax.set_ylabel('y'); ax.legend(fontsize=8, loc='upper right')

def plot_wolf_potential(alpha, r_cut, ax):
    r    = np.linspace(0.5, r_cut * 1.1, 500)
    mask = r <= r_cut
    v_coulomb = np.where(mask, 1.0 / r, np.nan)
    erfc_rc   = erfc(alpha * r_cut)
    v_wolf    = np.where(mask, erfc(alpha * r) / r - erfc_rc / r_cut, np.nan)

    ax.axvline(r_cut, color='black', linestyle=':', linewidth=1.0)
    ax.axhline(0,     color='black', linestyle='-',  linewidth=0.5)
    ax.plot(r, v_coulomb, color='gray',    linewidth=1.5, linestyle='--', label='Coulomb (truncated)')
    ax.plot(r, v_wolf,    color='#ff7f0e', linewidth=2.5, label=r'Wolf $C^0$  ($\alpha R_c=$' + f'{alpha*r_cut:.1f})')
    ax.scatter([r_cut], [0], color='white', edgecolor='black', s=40, zorder=5)
    ax.set_xlim(0.5, r_cut * 1.05); ax.set_ylim(-0.6, 1.2)
    ax.set_title('Pair Potential Comparison', pad=6)
    ax.set_xlabel(r'$r / \sigma$'); ax.set_ylabel(r'$V(r)$'); ax.legend(fontsize=9, loc='upper right')


# ===================================================================== #
# PART 5: THERMODYNAMIC COLLECTOR
# ===================================================================== #

def compute_thermodynamics(energy_history, n_particles, temperature, n_blocks=10):
    prod   = np.array(energy_history[len(energy_history) // 2:])
    n_prod = len(prod)

    U_mean = np.mean(prod)
    U_var  = np.var(prod, ddof=1)
    Cv_per_N = U_var / (temperature**2 * n_particles)

    block_size  = n_prod // n_blocks
    block_means = np.array([np.mean(prod[k * block_size : (k+1) * block_size]) for k in range(n_blocks)])
    U_sem = np.std(block_means, ddof=1) / np.sqrt(n_blocks)

    block_cv = np.array([np.var(prod[k * block_size : (k+1) * block_size], ddof=1) / (temperature**2 * n_particles) for k in range(n_blocks)])
    cv_sem = np.std(block_cv, ddof=1) / np.sqrt(n_blocks)

    running_mean = np.cumsum(prod) / np.arange(1, n_prod + 1)
    hist_counts, hist_edges = np.histogram(prod, bins=35, density=True)
    hist_centers = 0.5 * (hist_edges[:-1] + hist_edges[1:])
    gauss = (np.exp(-0.5 * ((hist_centers - U_mean)**2 / U_var)) / (np.sqrt(2 * np.pi * U_var)))

    return {'U_mean': U_mean, 'U_sem': U_sem, 'U_var': U_var, 'Cv_per_N': Cv_per_N, 'cv_sem': cv_sem, 'block_cv': block_cv, 'n_blocks': n_blocks, 'n_prod': n_prod, 'prod': prod, 'running_mean': running_mean, 'hist_counts': hist_counts, 'hist_centers': hist_centers, 'gauss': gauss}

def plot_thermodynamics(thermo, temperature, n_particles, steps, ax_conv, ax_hist, ax_cv):
    prod         = thermo['prod']
    n_prod       = thermo['n_prod']
    U_mean       = thermo['U_mean']
    U_sem        = thermo['U_sem']
    Cv_per_N     = thermo['Cv_per_N']
    cv_sem       = thermo['cv_sem']
    running_mean = thermo['running_mean']
    equil_steps  = steps - n_prod + 1

    x_prod = np.arange(equil_steps, equil_steps + n_prod)

    ax_conv.plot(x_prod, prod, color='#1f77b4', linewidth=0.6, alpha=0.4, label='U(t) production')
    ax_conv.plot(x_prod, running_mean, color='black', linewidth=2.0, label=r'Running $\langle U \rangle$')
    ax_conv.axhline(U_mean, color='#d62728', linestyle='--', linewidth=1.5, label=rf'$\langle U \rangle = {U_mean:.1f} \pm {U_sem:.1f}$')
    ax_conv.fill_between(x_prod, U_mean - U_sem, U_mean + U_sem, color='#d62728', alpha=0.10, label='±1 SEM (block)')
    ax_conv.set_title(r'Energy Convergence  $\langle U \rangle$', pad=6); ax_conv.set_xlabel('MC Steps'); ax_conv.set_ylabel('Total Energy U')
    ax_conv.legend(fontsize=8, loc='lower right'); ax_conv.grid(True)

    ax_hist.bar(thermo['hist_centers'], thermo['hist_counts'], width=(thermo['hist_centers'][1] - thermo['hist_centers'][0]), color='#1f77b4', alpha=0.65, edgecolor='black', linewidth=0.6)
    ax_hist.plot(thermo['hist_centers'], thermo['gauss'], color='#d62728', linewidth=2.0, label=rf'Gaussian fit ($\sigma$={np.sqrt(thermo["U_var"]):.2f})')
    ax_hist.axvline(U_mean, color='#ff7f0e', linewidth=1.5, linestyle='--')
    ax_hist.set_title(r'Energy Distribution $P(U)$ — NVT', pad=6); ax_hist.set_xlabel('U'); ax_hist.set_ylabel('Probability density')
    ax_hist.legend(fontsize=8); ax_hist.grid(True)

    block_ids = np.arange(1, thermo['n_blocks'] + 1)
    ax_cv.bar(block_ids, thermo['block_cv'], color='#9467bd', alpha=0.80, edgecolor='black', linewidth=0.8, label=r'$C_v/N$ per block')
    ax_cv.axhline(Cv_per_N, color='#d62728', linewidth=2.0, linestyle='--', label=rf'Global $C_v/N$ = {Cv_per_N:.4f}')
    ax_cv.fill_between([0.5, thermo['n_blocks'] + 0.5], Cv_per_N - cv_sem, Cv_per_N + cv_sem, color='#d62728', alpha=0.12)

    txt = (rf"$\langle U \rangle/N$ = {U_mean/n_particles:.3f} $\pm$ {U_sem/n_particles:.3f}" + "\n"
           rf"$C_v/N$ = {Cv_per_N:.3f} $\pm$ {cv_sem:.3f}" + "\n"
           rf"$T^*$ = {temperature:.1f},   $N$ = {n_particles}")
    ax_cv.text(0.97, 0.97, txt, transform=ax_cv.transAxes, fontsize=9, va='top', ha='right', bbox=dict(facecolor='white', edgecolor='black', alpha=0.95, boxstyle='round,pad=0.5'))
    ax_cv.set_title(r'Heat Capacity $C_v/N$', pad=6); ax_cv.set_xlabel('Block index'); ax_cv.set_xticks(block_ids); ax_cv.grid(True, axis='y')


# ===================================================================== #
# PART 6: MAIN SIMULATION + DASHBOARD
# ===================================================================== #

def run_wolf_cell_list_benchmark(temperature=2.0, steps=8000):
    np.random.seed(42)
    n_side      = 8
    n_particles = n_side**3        
    box_length  = 12.0
    sigma, epsilon = 1.0, 1.0
    r_cut   = 4.0
    alpha   = 2.5 / r_cut          
    max_disp = 0.2
    equil_steps = steps // 2

    x, y, z   = np.mgrid[0:n_side, 0:n_side, 0:n_side]
    positions  = np.vstack([x.ravel(), y.ravel(), z.ravel()]).T * (box_length / n_side)
    charges    = np.ones(n_particles)
    charges[(x + y + z).ravel() % 2 == 1] = -1.0

    positions_init = positions.copy()
    cl = CellList(box_length, r_cut)
    cl.build(positions)

    total_energy = compute_wolf_absolute_energy(positions, charges, box_length, r_cut, alpha, sigma, epsilon)
    print(f"Wolf-MC | N={n_particles} | Cells={cl.n_cells_1d}^3 | αRc={alpha*r_cut:.2f} | E0={total_energy:.2f}")

    energy_history   = [total_energy]
    acc_rate_history = []
    local_acc        = 0
    rate             = 0.0          
    start_t          = time.time()

    for step in range(1, steps + 1):
        i     = np.random.randint(n_particles)
        r_old = positions[i].copy()
        r_new = r_old + (np.random.rand(3) - 0.5) * max_disp
        r_new %= box_length

        delta_e = compute_wolf_delta_vectorized(i, r_old, r_new, positions, charges, cl, box_length, r_cut, alpha, sigma, epsilon)

        if delta_e < 0 or np.random.rand() < np.exp(-delta_e / temperature):
            positions[i] = r_new
            cl.update_particle(i, r_old, r_new)
            total_energy += delta_e
            local_acc    += 1

        energy_history.append(total_energy)

        if step % 200 == 0:
            rate = local_acc / 200.0
            acc_rate_history.append((step, rate * 100))
            if rate > 0.55: max_disp *= 1.05
            elif rate < 0.45: max_disp *= 0.95
            max_disp  = np.clip(max_disp, 0.01, box_length / 4)
            local_acc = 0

        if step % 1000 == 0:
            exact_e      = compute_wolf_absolute_energy(positions, charges, box_length, r_cut, alpha, sigma, epsilon)
            cl.build(positions)          
            total_energy         = exact_e
            energy_history[-1]   = total_energy

    thermo = compute_thermodynamics(energy_history, n_particles, temperature, n_blocks=10)
    r_rdf, g_pm, g_pp, g_mm = compute_rdf(positions, charges, box_length, n_bins=60)

    fig = plt.figure(figsize=(16, 16), facecolor='white')
    fig.suptitle(rf"Wolf ($C^0$) Potential MC  |  $N$={n_particles}  |  $T^*$={temperature}  |  $\alpha R_c$={alpha*r_cut:.1f}  |  {steps} steps", fontsize=13, fontweight='bold', y=0.99)
    gs = gridspec.GridSpec(4, 4, figure=fig, hspace=0.50, wspace=0.35, left=0.06, right=0.97, top=0.96, bottom=0.04)

    ax3d_i = fig.add_subplot(gs[0, 0], projection='3d')
    ax3d_i.scatter(positions_init[charges>0, 0], positions_init[charges>0, 1], positions_init[charges>0, 2], c='#d62728', s=10, alpha=0.8)
    ax3d_i.scatter(positions_init[charges<0, 0], positions_init[charges<0, 1], positions_init[charges<0, 2], c='#1f77b4', s=10, alpha=0.8)
    ax3d_i.set_title('Initial Configuration', pad=4); ax3d_i.set_xticklabels([]); ax3d_i.set_yticklabels([]); ax3d_i.set_zticklabels([])

    ax3d_f = fig.add_subplot(gs[0, 1], projection='3d')
    ax3d_f.scatter(positions[charges>0, 0], positions[charges>0, 1], positions[charges>0, 2], c='#d62728', s=10, alpha=0.8)
    ax3d_f.scatter(positions[charges<0, 0], positions[charges<0, 1], positions[charges<0, 2], c='#1f77b4', s=10, alpha=0.8)
    ax3d_f.set_title('Final Configuration', pad=4); ax3d_f.set_xticklabels([]); ax3d_f.set_yticklabels([]); ax3d_f.set_zticklabels([])

    ax_cl = fig.add_subplot(gs[0, 2])
    plot_cell_list_diagram(positions, charges, cl, box_length, r_cut, ax_cl, highlight_particle=42)
    ax_pot = fig.add_subplot(gs[0, 3])
    plot_wolf_potential(alpha, r_cut, ax_pot)

    ax_e = fig.add_subplot(gs[1, :2])
    steps_arr = np.arange(0, steps + 1)
    ax_e.plot(steps_arr, energy_history, color='#1f77b4', linewidth=0.8, alpha=0.6)
    window = max(steps // 50, 10)
    rolled = np.convolve(energy_history, np.ones(window)/window, mode='valid')
    ax_e.plot(np.arange(window - 1, steps + 1), rolled, color='black', linewidth=2.0, label=f'Rolling mean ({window} steps)')
    ax_e.axvline(equil_steps, color='#ff7f0e', linewidth=1.5, linestyle='--', label='Equilibration end')
    ax_e.set_title('Absolute Energy Convergence', pad=6); ax_e.set_xlabel('MC Steps'); ax_e.set_ylabel('Total Energy U'); ax_e.legend(fontsize=9); ax_e.grid(True)

    ax_acc = fig.add_subplot(gs[1, 2:])
    steps_acc, rates_plot = zip(*acc_rate_history)
    ax_acc.plot(steps_acc, rates_plot, color='#8c564b', linewidth=2.0, marker='o', markersize=4)
    ax_acc.axhline(50, color='#ff7f0e', linestyle='--', linewidth=1.5, label='Target 50%')
    ax_acc.fill_between(steps_acc, 45, 55, alpha=0.10, color='#ff7f0e')
    ax_acc.axvline(equil_steps, color='gray', linestyle=':', linewidth=1.0)
    ax_acc.set_title('Local Acceptance Rate (per 200 steps)', pad=6); ax_acc.set_xlabel('MC Steps'); ax_acc.set_ylabel('Acceptance (%)'); ax_acc.set_ylim(0, 100); ax_acc.legend(fontsize=9); ax_acc.grid(True)

    ax_rdf1 = fig.add_subplot(gs[2, :2])
    ax_rdf1.plot(r_rdf, g_pm, color='#1f77b4', linewidth=2.0, label=r'$g_{+-}(r)$  (cation-anion)')
    ax_rdf1.axhline(1.0, color='black', linestyle=':', alpha=0.6, linewidth=1.0)
    ax_rdf1.set_title(r'Radial Distribution Function $g_{+-}(r)$', pad=6); ax_rdf1.set_xlabel(r'$r / \sigma$'); ax_rdf1.set_ylabel(r'$g(r)$'); ax_rdf1.legend(fontsize=9); ax_rdf1.grid(True)

    ax_rdf2 = fig.add_subplot(gs[2, 2:])
    ax_rdf2.plot(r_rdf, g_pp, color='#d62728', linewidth=2.0, label=r'$g_{++}(r)$  (cation-cation)')
    ax_rdf2.plot(r_rdf, g_mm, color='#2ca02c', linewidth=2.0, linestyle='--', label=r'$g_{--}(r)$  (anion-anion)')
    ax_rdf2.axhline(1.0, color='black', linestyle=':', alpha=0.6, linewidth=1.0)
    ax_rdf2.set_title(r'Like-charge RDF $g_{++}$ and $g_{--}$', pad=6); ax_rdf2.set_xlabel(r'$r / \sigma$'); ax_rdf2.set_ylabel(r'$g(r)$'); ax_rdf2.legend(fontsize=9); ax_rdf2.grid(True)

    ax_conv = fig.add_subplot(gs[3, :2]); ax_hist = fig.add_subplot(gs[3, 2]); ax_cv   = fig.add_subplot(gs[3, 3])
    plot_thermodynamics(thermo, temperature, n_particles, steps, ax_conv, ax_hist, ax_cv)

    plt.show()

if __name__ == "__main__":
    run_wolf_cell_list_benchmark(temperature=2.0, steps=8000)

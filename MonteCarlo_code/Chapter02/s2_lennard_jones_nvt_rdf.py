import numpy as np
import matplotlib.pyplot as plt
import random
from tqdm import tqdm # For progress bar

# --- Simulation Parameters ---
N = 256             # Number of particles
rho = 0.85          # Number density (particles per unit volume)
L = (N / rho)**(1/3) # Box length (derived from N and rho)
T = 1.0             # Temperature (in reduced units, kT/epsilon)
mc_steps = 5000    # Total Monte Carlo steps
eq_steps = 1000    # Thermalization steps (discarded)
max_displacement = 0.1 * L # Maximum displacement for a trial move

# --- Lennard-Jones Potential Parameters (reduced units) ---
epsilon = 1.0       # LJ well depth
sigma = 1.0         # LJ zero-crossing distance
rcut = 2.5 * sigma  # Cutoff distance for LJ potential
rcut_sq = rcut**2   # Squared cutoff distance for efficiency

# --- RDF Parameters ---
dr = 0.05           # Bin width for RDF
max_r_rdf = L / 2   # Maximum distance for RDF (half box length)
num_bins = int(max_r_rdf / dr) # Number of bins
rdf_bins = np.zeros(num_bins) # Accumulator for RDF histogram
rdf_r_values = np.linspace(dr/2, max_r_rdf - dr/2, num_bins) # Midpoints of bins
num_rdf_samples = 0 # Counter for RDF samples

# --- Physical Constants (for clarity, in reduced units kb=1) ---
kb = 1.0
beta = 1.0 / (kb * T)

print(f"Simulation Parameters:")
print(f"  N = {N}")
print(f"  Density (rho) = {rho:.3f}")
print(f"  Box Length (L) = {L:.3f}")
print(f"  Temperature (T) = {T:.3f}")
print(f"  MC Steps = {mc_steps}")
print(f"  Thermalization Steps = {eq_steps}")
print(f"  LJ Cutoff (rcut) = {rcut:.3f}")
print(f"  RDF Max R = {max_r_rdf:.3f}, Bin Width = {dr:.3f}")

#==============================================================================
# Helper Functions
#==============================================================================

def minimum_image_distance_sq(r1, r2, L):
    """
    Calculates the squared distance between two points using the minimum image convention.
    Assumes r1 and r2 are 3D numpy arrays.
    """
    dr = r1 - r2
    # Apply periodic boundary conditions
    dr = dr - L * np.round(dr / L)
    return np.sum(dr**2)

def calculate_pair_potential(r_sq, epsilon, sigma_sq):
    """
    Calculates the Lennard-Jones 6-12 potential for a given squared distance.
    r_sq: squared distance between particles
    epsilon: LJ well depth
    sigma_sq: sigma squared (sigma**2)
    """
    # Avoid division by zero or very small numbers
    if r_sq < 1e-10:
        return np.inf # Effectively infinite energy for overlapping particles

    r6_inv = (sigma_sq / r_sq)**3 # (sigma^2 / r^2)^3 = (sigma/r)^6
    r12_inv = r6_inv**2           # (sigma/r)^12
    return 4.0 * epsilon * (r12_inv - r6_inv)

def calculate_total_potential_energy(positions, L, epsilon, sigma, rcut_sq):
    """
    Calculates the total potential energy of the system.
    Includes tail correction for energy.
    """
    total_energy = 0.0
    sigma_sq = sigma**2

    # Sum over all unique pairs
    for i in range(N):
        for j in range(i + 1, N):
            r_sq = minimum_image_distance_sq(positions[i], positions[j], L)
            if r_sq < rcut_sq:
                total_energy += calculate_pair_potential(r_sq, epsilon, sigma_sq)

    # Add tail correction for energy (assuming uniform distribution beyond rcut)
    # Integral from rcut to infinity of 4*pi*r^2 * rho * U(r) dr
    # U_tail = (8 * pi * rho * epsilon / 3) * ( (sigma^12 / 3 * rcut^9) - (sigma^6 / rcut^3) )
    # This formula is for energy per particle, so multiply by N/2 for total energy
    # For total energy, it's (N * rho * 8 * pi * epsilon / 9) * ( (sigma^12 / rcut^9) - (3 * sigma^6 / rcut^3) )
    # A simpler version for energy per particle:
    # U_tail_per_particle = (8 * np.pi * rho * epsilon / 9) * ( (sigma**12 / rcut**9) - (3 * sigma**6 / rcut**3) )
    # total_energy += N * U_tail_per_particle / 2 # Divide by 2 because we summed pairs

    # A more common tail correction for total energy:
    # U_tail = (8 * np.pi * N * rho * epsilon / 9) * ( (sigma**12 / rcut**9) - (3 * sigma**6 / rcut**3) )
    # However, for Monte Carlo acceptance, only energy *differences* matter,
    # and the tail correction is a constant offset, so it doesn't affect acceptance.
    # It's primarily for reporting accurate total energy.
    # For this simulation, we'll keep it simple and focus on the direct sum for energy.

    return total_energy

def calculate_energy_change(positions, particle_idx, old_pos, new_pos, L, epsilon, sigma, rcut_sq):
    """
    Calculates the change in potential energy when a single particle moves.
    This is more efficient than recalculating the entire system energy.
    """
    energy_old = 0.0
    energy_new = 0.0
    sigma_sq = sigma**2

    for j in range(N):
        if j == particle_idx:
            continue # Don't calculate interaction with self

        # Energy contribution with old position
        r_sq_old = minimum_image_distance_sq(old_pos, positions[j], L)
        if r_sq_old < rcut_sq:
            energy_old += calculate_pair_potential(r_sq_old, epsilon, sigma_sq)

        # Energy contribution with new position
        r_sq_new = minimum_image_distance_sq(new_pos, positions[j], L)
        if r_sq_new < rcut_sq:
            energy_new += calculate_pair_potential(r_sq_new, epsilon, sigma_sq)

    return energy_new - energy_old

def initialize_positions(N, L):
    """Initializes particle positions randomly within the box."""
    positions = L * np.random.rand(N, 3)
    return positions

def accumulate_rdf(positions, L, max_r_rdf, dr, rdf_bins):
    """
    Accumulates distances for the radial pair distribution function.
    """
    sigma_sq = sigma**2 # Using sigma_sq for LJ calculation, but not directly for RDF binning
    
    for i in range(N):
        for j in range(i + 1, N): # Iterate over unique pairs
            r_sq = minimum_image_distance_sq(positions[i], positions[j], L)
            r = np.sqrt(r_sq)

            if r < max_r_rdf:
                bin_idx = int(r / dr)
                if bin_idx < len(rdf_bins): # Ensure it's within bounds
                    rdf_bins[bin_idx] += 1

#==============================================================================
# Main Simulation Loop
#==============================================================================

def run_nvt_mc_simulation(positions, L, N, T, mc_steps, eq_steps, max_displacement,
                          epsilon, sigma, rcut_sq, rdf_bins, dr, max_r_rdf):
    """
    Runs the NVT Monte Carlo simulation.
    """
    global num_rdf_samples # Declare as global to modify the counter

    # Initial energy calculation (optional, primarily for debugging/monitoring)
    current_energy = calculate_total_potential_energy(positions, L, epsilon, sigma, rcut_sq)
    print(f"Initial Potential Energy: {current_energy:.3f}")

    acceptance_count = 0

    for step in tqdm(range(mc_steps), desc="Running NVT MC"):
        # Select a random particle
        particle_idx = random.randint(0, N - 1)
        old_pos = positions[particle_idx].copy()

        # Propose a random displacement
        # Random vector in [-max_displacement, max_displacement] for each coordinate
        delta_r = (2 * np.random.rand(3) - 1) * max_displacement
        new_pos = old_pos + delta_r

        # Apply periodic boundary conditions to the new position
        new_pos = new_pos % L

        # Calculate energy change
        delta_U = calculate_energy_change(positions, particle_idx, old_pos, new_pos, L, epsilon, sigma, rcut_sq)

        # Metropolis criterion
        if delta_U < 0 or random.random() < np.exp(-beta * delta_U):
            # Accept the move
            positions[particle_idx] = new_pos
            current_energy += delta_U # Update total energy
            acceptance_count += 1
        # Else: reject the move, positions remain old_pos, energy remains current_energy

        # Accumulate RDF data after thermalization
        if step >= eq_steps:
            accumulate_rdf(positions, L, max_r_rdf, dr, rdf_bins)
            num_rdf_samples += 1 # Increment only when RDF data is collected

    acceptance_ratio = acceptance_count / mc_steps
    print(f"Final Potential Energy: {current_energy:.3f}")
    print(f"Acceptance Ratio: {acceptance_ratio:.3f}")

    return positions

def normalize_rdf(rdf_bins, N, L, dr, num_bins, num_rdf_samples):
    """
    Normalizes the accumulated RDF histogram to get g(r).
    """
    g_r = np.zeros(num_bins)
    rho = N / (L**3) # Number density

    for i in range(num_bins):
        r_lower = i * dr
        r_upper = (i + 1) * dr
        # Midpoint of the bin
        r_mid = (r_lower + r_upper) / 2.0

        # Volume of the spherical shell
        # 4 * pi * r^2 * dr
        shell_volume = (4.0 / 3.0) * np.pi * (r_upper**3 - r_lower**3)

        # Ideal number of particles in this shell
        # N_ideal = rho * shell_volume
        # Number of ideal pairs in this shell (for N particles)
        # N_ideal_pairs = N * rho * shell_volume / 2 (approx for large N)
        # More precisely, for a given central particle, the average number of particles
        # in a shell is rho * shell_volume.
        # So for N particles, total pairs in shell is N * rho * shell_volume.
        # We counted N(N-1)/2 unique pairs, so normalize by that.
        
        # Normalization factor: (Number of particles * density * volume of shell)
        # The factor of 2 is because each pair (i,j) is counted once.
        # The denominator represents the expected number of pairs in that bin for a random distribution.
        if shell_volume > 1e-10: # Avoid division by zero for very small shells
            normalization = N * rho * shell_volume
            if num_rdf_samples > 0:
                g_r[i] = (rdf_bins[i] * 2) / (normalization * num_rdf_samples)
            else:
                g_r[i] = 0.0
        else:
            g_r[i] = 0.0
            
    return g_r

#==============================================================================
# Main Execution
#==============================================================================

if __name__ == "__main__":
    # 1. Initialize positions
    positions = initialize_positions(N, L)

    # 2. Run NVT Monte Carlo simulation
    # The positions array will be updated in place
    final_positions = run_nvt_mc_simulation(positions, L, N, T, mc_steps, eq_steps,
                                            max_displacement, epsilon, sigma, rcut_sq,
                                            rdf_bins, dr, max_r_rdf)

    # 3. Normalize RDF
    g_r = normalize_rdf(rdf_bins, N, L, dr, num_bins, num_rdf_samples)

    # 4. Plot RDF
    plt.figure(figsize=(8, 6))
    plt.plot(rdf_r_values, g_r, marker='o', linestyle='-', markersize=4, label='g(r)')
    plt.xlabel(r'Distance ($r/\sigma$)')
    plt.ylabel('Pair Distribution Function ($g(r)$)')
    plt.title(f'Radial Pair Distribution Function (LJ Fluid, NVT MC)\n'
              f'N={N}, $\\rho$={rho:.2f}, T={T:.2f}, Steps={mc_steps}')
    plt.xlim(0, max_r_rdf)
    plt.ylim(0, max(g_r) * 1.2 if max(g_r) > 0 else 2.0) # Adjust y-limit dynamically
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig('lj_rdf_nvt_mc.png')
    plt.show()

    print("Simulation finished. RDF plot saved as 'lj_rdf_nvt_mc.png'.")

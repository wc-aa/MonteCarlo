"""
Reactive NPT Monte Carlo (Rx-NPT) of the ammonia synthesis N2 + 3 H2 <-> 2 NH3 with single-site
Lennard-Jones molecules (engine of the Reference Laboratory of Section 11.4.11).

Units: length in Angstrom, energy in kelvin (beta U = U/T), pressure in bar.
State: positions and species (0 = N2, 1 = H2, 2 = NH3) of the molecules in a cubic periodic box of
volume V. Target distribution of the reaction ensemble at constant P (Section 11.4.10):
    pi ∝ prod_i (q_i / Lambda_i^3)^{N_i} V^{N_i} / N_i!  exp[-beta U - beta P V],
with q_i/Lambda_i^3 (Angstrom^-3, including the atomization energy) from the JANAF-based table of the
Brick-CFCMC documentation (Hens et al. 2020, Table S11). Moves:
  displacement of one molecule;
  reaction (forward or reverse with probability 1/2): the reactants are chosen at random and deleted,
    the products are inserted at uniformly random positions, accepted with
    min{1, V^{Delta nu xi} prod_i (q_i/Lambda_i^3)^{nu_i xi} prod_i N_i!/(N_i + nu_i xi)! e^{-beta dU}};
  volume: random walk in ln V with coordinate scaling, accepted with
    min{1, exp[-beta dU - beta P dV + (N + 1) ln(V'/V)]}.
Lennard-Jones parameters from Poling, Prausnitz, and O'Connell (2001), Lorentz-Berthelot mixing,
cutoff 12 Angstrom with analytic tail corrections (energy). interactions=False gives the ideal gas,
whose distribution of the extent of reaction is known exactly (ideal_exact).
"""
import math
import numpy as np

KB = 1.380649e-23
NU = np.array([-1, -3, 2])                       # N2, H2, NH3
SPECIES = ("N2", "H2", "NH3")
# q/Lambda^3 in Angstrom^-3 (JANAF column of Table S11, Hens et al. 2020)
LN_Q = {673.0: np.log([7.04e77, 1.36e35, 5.26e94]), 773.0: np.log([3.52e68, 8.79e30, 2.06e83])}
SIGMA = np.array([3.798, 2.827, 2.900])          # Angstrom   (Poling et al. 2001)
EPS = np.array([71.4, 59.7, 558.3])              # K
RCUT = 12.0


def beta_p(P_bar, T):
    """beta P in Angstrom^-3."""
    return P_bar * 1e5 / (KB * T) * 1e-30


def ideal_exact(T, P_bar, n0=(40, 120, 0)):
    """Exact distribution of the extent of reaction of the ideal gas at constant P (finite N):
    P(xi) ∝ prod_i (q_i/Lambda_i^3)^{N_i}/N_i! * N_tot! / (beta P)^(N_tot + 1)."""
    lq = LN_Q[T]
    bp = beta_p(P_bar, T)
    xs = np.arange(0, n0[0] + 1)
    lw = []
    for x in xs:
        n = np.array(n0) + NU * x
        if n.min() < 0:
            lw.append(-np.inf)
            continue
        nt = n.sum()
        lw.append(float(n @ lq) - sum(math.lgamma(k + 1) for k in n) + math.lgamma(nt + 1) - (nt + 1) * math.log(bp))
    lw = np.array(lw)
    p = np.exp(lw - lw.max())
    p /= p.sum()
    x_nh3 = np.array([2 * x / (n0[0] + n0[1] + n0[2] - 2 * x) for x in xs])
    return xs, p, float(p @ x_nh3)


def ideal_mass_action(T, P_bar, n0=(1.0, 3.0, 0.0)):
    """Macroscopic ideal-gas equilibrium: K_c = prod (q_i/Lambda^3)^nu_i = rho_NH3^2/(rho_N2 rho_H2^3)."""
    lq = LN_Q[T]
    lkc = float(NU @ lq)
    bp = beta_p(P_bar, T)
    lo, hi = 0.0, 1.0 - 1e-12                     # fraction of N2 converted
    for _ in range(200):
        a = 0.5 * (lo + hi)
        n = np.array(n0) + NU * a
        x = n / n.sum()
        g = 2 * math.log(x[2]) - math.log(x[0]) - 3 * math.log(x[1]) - 2 * math.log(bp)   # ln of rho ratio
        lo, hi = (a, hi) if g < lkc else (lo, a)
    n = np.array(n0) + NU * a
    return n[2] / n.sum()


class RxNPT:
    def __init__(self, T, P_bar, n0=(40, 120, 0), interactions=True, seed=0):
        self.T, self.bp = T, beta_p(P_bar, T)
        self.lq = LN_Q[T]
        self.inter = interactions
        self.rng = np.random.default_rng(seed)
        nt = sum(n0)
        self.V = nt / self.bp                    # ideal-gas volume as a start
        self.L = self.V ** (1 / 3)
        self.types = np.repeat(np.arange(3), n0)
        self.pos = self.rng.random((nt, 3)) * self.L
        self.sig = 0.5 * (SIGMA[:, None] + SIGMA[None, :])
        self.eps = np.sqrt(EPS[:, None] * EPS[None, :])
        self.U = self.total_energy() if interactions else 0.0
        self.acc = {"disp": [0, 0], "react": [0, 0], "vol": [0, 0]}
        self.dmax, self.dlnv = 1.0, 0.05

    # --- energies -------------------------------------------------------------------------------
    def pair(self, r2, ti, tj):
        s2 = self.sig[ti, tj] ** 2 / r2
        s6 = s2 * s2 * s2
        return np.where(r2 < RCUT * RCUT, 4.0 * self.eps[ti, tj] * (s6 * s6 - s6), 0.0)

    def counts(self, types=None):
        return np.bincount(self.types if types is None else types, minlength=3)

    def tail(self, n, V):
        """Analytic tail correction of the energy for a uniform fluid beyond RCUT."""
        sr3 = (self.sig / RCUT) ** 3
        u = (8 * np.pi / 3) * self.eps * self.sig ** 3 * (sr3 ** 3 / 3 - sr3)
        return float(n @ u @ n) / V

    def energy_of(self, p, t, pos, types, L):
        """Energy of a molecule at p of type t with the molecules (pos, types)."""
        if len(pos) == 0:
            return 0.0
        d = pos - p
        d -= L * np.round(d / L)
        r2 = np.einsum("ij,ij->i", d, d)
        r2 = np.maximum(r2, 1e-12)
        return float(self.pair(r2, t, types).sum())

    def total_energy(self, pos=None, L=None):
        pos = self.pos if pos is None else pos
        L = self.L if L is None else L
        d = pos[:, None, :] - pos[None, :, :]
        d -= L * np.round(d / L)
        r2 = np.einsum("ijk,ijk->ij", d, d)
        iu = np.triu_indices(len(pos), 1)
        e = float(self.pair(r2[iu], self.types[iu[0]], self.types[iu[1]]).sum())
        return e + self.tail(self.counts(), L ** 3)

    # --- moves ----------------------------------------------------------------------------------
    def displace(self):
        n = len(self.types)
        i = self.rng.integers(n)
        self.acc["disp"][1] += 1
        new = (self.pos[i] + (self.rng.random(3) - 0.5) * self.dmax) % self.L
        if self.inter:
            others = np.arange(n) != i
            du = self.energy_of(new, self.types[i], self.pos[others], self.types[others], self.L) - \
                self.energy_of(self.pos[i], self.types[i], self.pos[others], self.types[others], self.L)
            if du > 0 and math.log(1.0 - self.rng.random()) >= -du / self.T:
                return
            self.U += du
        self.pos[i] = new
        self.acc["disp"][0] += 1

    def react(self):
        xi = 1 if self.rng.random() < 0.5 else -1
        n = self.counts()
        self.acc["react"][1] += 1
        nn = n + NU * xi
        if nn.min() < 0:
            return
        # choose the molecules to delete (reactants of the chosen direction)
        dele = []
        for s in range(3):
            k = -NU[s] * xi
            if k > 0:
                idx = np.flatnonzero(self.types == s)
                dele.extend(self.rng.choice(idx, size=k, replace=False).tolist())
        ins_types = np.concatenate([np.full(NU[s] * xi, s) for s in range(3) if NU[s] * xi > 0])
        ins_pos = self.rng.random((len(ins_types), 3)) * self.L
        keep = np.ones(len(self.types), bool)
        keep[dele] = False
        du = 0.0
        if self.inter:
            # energy removed: the deleted molecules with everything, minus their mutual pairs counted twice
            for a, i in enumerate(dele):
                du -= self.energy_of(self.pos[i], self.types[i], self.pos[keep], self.types[keep], self.L)
                for j in dele[a + 1:]:
                    du -= self.energy_of(self.pos[i], self.types[i], self.pos[[j]], self.types[[j]], self.L)
            # energy added: the inserted molecules with the kept ones and with each other
            for a in range(len(ins_types)):
                du += self.energy_of(ins_pos[a], ins_types[a], self.pos[keep], self.types[keep], self.L)
                for b in range(a + 1, len(ins_types)):
                    du += self.energy_of(ins_pos[a], ins_types[a], ins_pos[[b]], ins_types[[b]], self.L)
            du += self.tail(nn, self.V) - self.tail(n, self.V)
        lr = xi * (float(NU @ self.lq) + NU.sum() * math.log(self.V)) \
            + sum(math.lgamma(n[s] + 1) - math.lgamma(nn[s] + 1) for s in range(3)) - du / self.T
        if lr >= 0 or math.log(1.0 - self.rng.random()) < lr:
            self.pos = np.vstack([self.pos[keep], ins_pos])
            self.types = np.concatenate([self.types[keep], ins_types])
            self.U += du
            self.acc["react"][0] += 1

    def volume(self):
        self.acc["vol"][1] += 1
        lnv = math.log(self.V) + (self.rng.random() - 0.5) * 2 * self.dlnv
        Vn = math.exp(lnv)
        Ln = Vn ** (1 / 3)
        posn = self.pos * (Ln / self.L)
        Un = self.total_energy(posn, Ln) if self.inter else 0.0
        n = len(self.types)
        lr = -(Un - self.U) / self.T - self.bp * (Vn - self.V) + (n + 1) * math.log(Vn / self.V)
        if lr >= 0 or math.log(1.0 - self.rng.random()) < lr:
            self.V, self.L, self.pos, self.U = Vn, Ln, posn, Un
            self.acc["vol"][0] += 1

    def cycle(self, p_react=0.3):
        n = len(self.types)
        for _ in range(n):
            if self.rng.random() < p_react:
                self.react()
            else:
                self.displace()
        self.volume()

    def tune(self):
        for key, attr, lo, hi in (("disp", "dmax", 0.1, 0.5 * self.L), ("vol", "dlnv", 1e-3, 0.5)):
            a, t = self.acc[key]
            if t > 50:
                f = 1.1 if a / t > 0.4 else 0.9
                setattr(self, attr, min(max(getattr(self, attr) * f, lo), hi))
            self.acc[key] = [0, 0]


def run(T, P_bar, interactions, n_eq, n_prod, seed, n_blocks=5):
    """Mean NH3 mole fraction (block mean and standard error), mean density, and acceptances."""
    s = RxNPT(T, P_bar, interactions=interactions, seed=seed)
    for c in range(n_eq):
        s.cycle()
        if c % 20 == 19:
            s.tune()
    for k in s.acc:
        s.acc[k] = [0, 0]
    xs, rho = [], []
    for c in range(n_prod):
        s.cycle()
        n = s.counts()
        xs.append(n[2] / n.sum())
        rho.append(n.sum() / s.V)
        if interactions and c % 200 == 199:                       # drift check of the running energy
            assert abs(s.total_energy() - s.U) < 1e-6 * max(1.0, abs(s.U)), "energy drift"
    b = np.array_split(np.array(xs), n_blocks)
    m = np.array([q.mean() for q in b])
    acc = {k: v[0] / max(v[1], 1) for k, v in s.acc.items()}
    return m.mean(), m.std(ddof=1) / math.sqrt(n_blocks), float(np.mean(rho)), acc

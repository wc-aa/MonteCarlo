"""
Reactive Gibbs ensemble Monte Carlo of the isomerization A <-> B in a Lennard-Jones mixture
(engine of the Reference Laboratory of Section 11.4.9).

Reduced units (sigma = 1, epsilon_A = 1, k_B = 1). Two boxes I and II with total volume and total
number of molecules fixed; A and B have the same size, B is more attractive (epsilon_B), and the
reference free-energy difference of the isomerization is beta Delta g° (ideal-gas constant
K = exp(-beta Delta g°)). Cutoff 2.5 with analytic tail corrections. Moves (Section 11.4.8):
  displacement of a molecule in a randomly chosen box;
  identity change A <-> B of a randomly chosen molecule of a randomly chosen box, accepted with
    min{1, exp[-beta (±Delta g° + dU)]} (labeled particles, no combinatorial factor, Section 11.1);
  transfer of a randomly chosen molecule of a randomly chosen donor box to a random position in the
    other box, accepted with min{1, N_d V_r / [(N_r + 1) V_d] exp(-beta dU)};
  volume exchange by a random walk in ln(V_I/V_II), accepted with
    min{1, exp[-beta dU + (N_I + 1) ln(V_I'/V_I) + (N_II + 1) ln(V_II'/V_II)]}.
Test of chemical equilibrium in each box (Equation 11.52): with Widom-type identity tests, the excess
chemical-potential difference beta(mu_B^ex - mu_A^ex) = -ln <exp(-beta dU_{A->B})>_A must satisfy
ln(rho_B/rho_A) + beta Delta g° + beta(mu_B^ex - mu_A^ex) = 0.
"""
import math
import numpy as np

RC = 2.5


class Box:
    def __init__(self, pos, types, L):
        self.pos, self.types, self.L = pos, types, L

    @property
    def V(self):
        return self.L ** 3

    @property
    def N(self):
        return len(self.types)


class RxGibbs:
    def __init__(self, N, rho0, T, eps_B, bdg, interactions=True, seed=0):
        self.T, self.bdg, self.inter = T, bdg, interactions
        self.eps = np.array([[1.0, math.sqrt(eps_B)], [math.sqrt(eps_B), eps_B]])
        self.rng = np.random.default_rng(seed)
        L = (N / 2 / rho0) ** (1 / 3)
        self.box = []
        for _ in range(2):
            n = N // 2
            g = int(math.ceil(n ** (1 / 3)))
            grid = np.array([(i, j, k) for i in range(g) for j in range(g) for k in range(g)][:n], float)
            self.box.append(Box((grid + 0.5) * L / g, np.zeros(n, int), L))
        self.U = [self.total_energy(b) for b in self.box]
        self.acc = {k: [0, 0] for k in ("disp", "ident", "transfer", "vol")}
        self.dmax, self.dlnv = 0.3, 0.02
        self.widom = [[0.0, 0], [0.0, 0]]

    # energies ------------------------------------------------------------------------------------
    def tail(self, types, V):
        if not self.inter:
            return 0.0
        n = np.bincount(types, minlength=2).astype(float)
        u = (8 * np.pi / 3) * self.eps * ((1 / RC) ** 9 / 3 - (1 / RC) ** 3)
        return float(n @ u @ n) / V

    def e_one(self, p, t, pos, types, L):
        if not self.inter or len(types) == 0:
            return 0.0
        d = pos - p
        d -= L * np.round(d / L)
        r2 = np.maximum(np.einsum("ij,ij->i", d, d), 1e-12)
        m = r2 < RC * RC
        s6 = 1.0 / r2[m] ** 3
        return float((4.0 * self.eps[t, types[m]] * (s6 * s6 - s6)).sum())

    def total_energy(self, b, pos=None, L=None):
        if not self.inter:
            return 0.0
        pos = b.pos if pos is None else pos
        L = b.L if L is None else L
        if len(pos) < 2:
            return self.tail(b.types, L ** 3)
        d = pos[:, None, :] - pos[None, :, :]
        d -= L * np.round(d / L)
        r2 = np.einsum("ijk,ijk->ij", d, d)
        iu = np.triu_indices(len(pos), 1)
        r2 = r2[iu]
        m = r2 < RC * RC
        s6 = 1.0 / r2[m] ** 3
        e = float((4.0 * self.eps[b.types[iu[0]][m], b.types[iu[1]][m]] * (s6 * s6 - s6)).sum())
        return e + self.tail(b.types, L ** 3)

    def accept(self, lr):
        return lr >= 0.0 or math.log(1.0 - self.rng.random()) < lr

    # moves -----------------------------------------------------------------------------------------
    def displace(self):
        b = self.box[self.rng.integers(2)]
        if b.N == 0:
            return
        k = self.box.index(b)
        i = self.rng.integers(b.N)
        self.acc["disp"][1] += 1
        new = (b.pos[i] + (self.rng.random(3) - 0.5) * self.dmax) % b.L
        o = np.arange(b.N) != i
        du = self.e_one(new, b.types[i], b.pos[o], b.types[o], b.L) - self.e_one(b.pos[i], b.types[i], b.pos[o], b.types[o], b.L)
        if self.accept(-du / self.T):
            b.pos[i] = new
            self.U[k] += du
            self.acc["disp"][0] += 1

    def identity(self):
        k = self.rng.integers(2)
        b = self.box[k]
        if b.N == 0:
            return
        i = self.rng.integers(b.N)
        t = b.types[i]
        o = np.arange(b.N) != i
        e_old = self.e_one(b.pos[i], t, b.pos[o], b.types[o], b.L)
        e_new = self.e_one(b.pos[i], 1 - t, b.pos[o], b.types[o], b.L)
        nt = b.types.copy()
        nt[i] = 1 - t
        du = e_new - e_old + self.tail(nt, b.V) - self.tail(b.types, b.V)
        if t == 0:                                  # Widom identity test A -> B
            self.widom[k][0] += math.exp(-du / self.T)
            self.widom[k][1] += 1
        self.acc["ident"][1] += 1
        lr = -((self.bdg if t == 0 else -self.bdg) + du / self.T)
        if self.accept(lr):
            b.types = nt
            self.U[k] += du
            self.acc["ident"][0] += 1

    def transfer(self):
        kd = self.rng.integers(2)
        d, r = self.box[kd], self.box[1 - kd]
        if d.N == 0:
            return
        self.acc["transfer"][1] += 1
        i = self.rng.integers(d.N)
        t = d.types[i]
        o = np.arange(d.N) != i
        p = self.rng.random(3) * r.L
        du_d = -self.e_one(d.pos[i], t, d.pos[o], d.types[o], d.L) + self.tail(d.types[o], d.V) - self.tail(d.types, d.V)
        rt = np.append(r.types, t)
        du_r = self.e_one(p, t, r.pos, r.types, r.L) + self.tail(rt, r.V) - self.tail(r.types, r.V)
        lr = math.log(d.N * r.V / ((r.N + 1) * d.V)) - (du_d + du_r) / self.T
        if self.accept(lr):
            r.pos = np.vstack([r.pos, p])
            r.types = rt
            d.pos, d.types = d.pos[o], d.types[o]
            self.U[kd] += du_d
            self.U[1 - kd] += du_r
            self.acc["transfer"][0] += 1

    def volume(self):
        self.acc["vol"][1] += 1
        b1, b2 = self.box
        vt = b1.V + b2.V
        lnr = math.log(b1.V / b2.V) + (self.rng.random() - 0.5) * 2 * self.dlnv
        v1 = vt * math.exp(lnr) / (1 + math.exp(lnr))
        v2 = vt - v1
        L1, L2 = v1 ** (1 / 3), v2 ** (1 / 3)
        p1, p2 = b1.pos * (L1 / b1.L), b2.pos * (L2 / b2.L)
        u1, u2 = self.total_energy(b1, p1, L1), self.total_energy(b2, p2, L2)
        lr = -(u1 + u2 - self.U[0] - self.U[1]) / self.T + (b1.N + 1) * math.log(v1 / b1.V) + (b2.N + 1) * math.log(v2 / b2.V)
        if self.accept(lr):
            b1.pos, b1.L, b2.pos, b2.L = p1, L1, p2, L2
            self.U = [u1, u2]
            self.acc["vol"][0] += 1

    def cycle(self):
        n = self.box[0].N + self.box[1].N
        for _ in range(n):
            r = self.rng.random()
            if r < 0.70:
                self.displace()
            elif r < 0.85:
                self.identity()
            else:
                self.transfer()
        self.volume()

    def tune(self):
        for key, attr, lo, hi in (("disp", "dmax", 0.05, 1.0), ("vol", "dlnv", 1e-3, 0.5)):
            a, t = self.acc[key]
            if t > 20:
                setattr(self, attr, min(max(getattr(self, attr) * (1.1 if a / t > 0.4 else 0.9), lo), hi))
            self.acc[key] = [0, 0]


def run(N, rho0, T, eps_B, bdg, interactions, n_eq, n_prod, seed, n_blocks=5):
    """Returns, for the low- and high-density box (ordered by density): mean density, mole fraction of B
    (block mean and standard error), and the chemical-equilibrium residual of Equation (11.52)."""
    s = RxGibbs(N, rho0, T, eps_B, bdg, interactions, seed)
    for c in range(n_eq):
        s.cycle()
        if c % 10 == 9:
            s.tune()
    for k in s.acc:
        s.acc[k] = [0, 0]
    s.widom = [[0.0, 0], [0.0, 0]]
    rec = []
    for c in range(n_prod):
        s.cycle()
        row = []
        for b in s.box:
            nb = int((b.types == 1).sum())
            row += [b.N / b.V, nb / max(b.N, 1), (b.N - nb) / b.V, nb / b.V]
        rec.append(row)
        if interactions and c % 100 == 99:
            for k, b in enumerate(s.box):
                assert abs(s.total_energy(b) - s.U[k]) < 1e-6 * max(1, abs(s.U[k])), "energy drift"
    rec = np.array(rec)
    order = np.argsort(rec[:, [0, 4]].mean(axis=0))          # (vapor, liquid)
    out = []
    for k in order:
        cols = rec[:, 4 * k:4 * k + 4]
        bl = np.array([q.mean(axis=0) for q in np.array_split(cols, n_blocks)])
        m, e = bl.mean(axis=0), bl.std(axis=0, ddof=1) / math.sqrt(n_blocks)
        w = s.widom[k]
        dmu = -math.log(w[0] / w[1]) if w[1] else float("nan")       # beta(mu_B^ex - mu_A^ex)
        resid = math.log(m[3] / m[2]) + bdg + dmu
        out.append(dict(rho=m[0], rho_err=e[0], yB=m[1], yB_err=e[1], dmu=dmu, residual=resid))
    acc = {k: v[0] / max(v[1], 1) for k, v in s.acc.items()}
    return out, acc

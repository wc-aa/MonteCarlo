"""
Direct reaction moves and a fractional (expanded-ensemble) reaction path for A + B <-> C + D in a
dense Lennard-Jones liquid (engine of the Reference Laboratory of Section 11.4.6).

Reduced units, NVT, periodic cubic box, cutoff 2.5 sigma_ij with analytic tail corrections. The
reaction stands for an esterification in which the products have different sizes from the
reactants (C larger, D smaller), so that changing the identity of a molecule in place in a dense
liquid usually creates an overlap. Ideal constant K (Delta nu = 0).

Direct move (Section 11.2): choose a random A and a random B and turn them into C and D in place
(forward), or the reverse; accept with min{1, K^xi N_A N_B / ((N_C+1)(N_D+1)) e^{-beta dU}} (forward,
reverse analogous).

Fractional path (Rx/CFC idea of Section 11.4.2): one designated pair (a, b) is transformed
gradually. Level k = 0..n_lev sets lambda = k/n_lev, and the diameters of a and b are interpolated,
sigma_a = (1-lambda) sigma_A + lambda sigma_C, sigma_b = (1-lambda) sigma_B + lambda sigma_D. At
k = 0 the pair is a full A and B; at k = n_lev a full C and D. The molecules are labeled, so the
weight of a labeled configuration is K^xi exp(-beta U) without factorials (Section 11.1.6), and
    pi(x, pair, k) ∝ exp[(1-lambda) ln w0 + lambda ln w1 - beta U(x; lambda) + W(k)],
    w0 = K^xi0 / (N_A N_B), w1 = K^(xi0 + 1) / (N_C N_D),
where the counts in w0 refer to the composition with the pair counted as A and B and those in w1 to
the composition with the pair counted as C and D. Moves: displacement; level step k -> k +/- 1; a switch move, attempted with probability 1/2 at every level so
that the level steps keep symmetric proposal probabilities and rejected unless k is an end level: at k = 0, re-designation as a
uniformly chosen C-D pair at k = n_lev (and the converse at k = n_lev), accepted with
min{1, exp[W(k') - W(k)]} because the counting factors of the weight and of the proposal cancel.
Summed over the designations, the extended weight at k = 0 and at k = n_lev is the physical weight
of the configuration, so compositions are recorded only at the end levels. The bias W(k) is built by
Wang-Landau during equilibration and frozen in production.
"""
import math
import numpy as np

SIG = np.array([1.0, 1.0, 1.5, 0.8])            # A, B, C, D
RC = 2.5
NU = np.array([-1, -1, 1, 1])


class RxCFC:
    def __init__(self, n0=(20, 20, 12, 12), rho=0.7, T=1.5, lnK=2.0, n_lev=6, interactions=True, seed=0):
        self.rng = np.random.default_rng(seed)
        self.T, self.lnK, self.nl, self.inter = T, lnK, n_lev, interactions
        N = sum(n0)
        self.L = (N / rho) ** (1 / 3)
        g = int(math.ceil(N ** (1 / 3)))
        grid = np.array([(i, j, k) for i in range(g) for j in range(g) for k in range(g)][:N], float)
        self.pos = (grid + 0.5) * self.L / g
        self.types = np.repeat(np.arange(4), n0)
        self.rng.shuffle(self.types)
        self.sig = SIG[self.types].astype(float)     # current diameters (interpolated for the pair)
        self.pair, self.k = None, 0                  # designated pair (a, b) and level (fractional path)
        self.W = np.zeros(n_lev + 1)
        self.n_energy = 0                            # number of one-molecule energy evaluations
        self.acc = {k: [0, 0] for k in ("disp", "direct", "level", "switch")}

    # energies --------------------------------------------------------------------------------
    def e_one(self, i, p=None, s=None, exclude=()):
        """Energy of molecule i (position p, diameter s) with all the others except `exclude`."""
        self.n_energy += 1
        if not self.inter:
            return 0.0
        p = self.pos[i] if p is None else p
        s = self.sig[i] if s is None else s
        d = self.pos - p
        d -= self.L * np.round(d / self.L)
        r2 = np.einsum("ij,ij->i", d, d)
        m = np.ones(len(r2), bool)
        m[i] = False
        for j in exclude:
            m[j] = False
        sij = 0.5 * (s + self.sig[m])
        x = sij * sij / np.maximum(r2[m], 1e-12)
        cut = x > 1.0 / (RC * RC)
        x6 = x[cut] ** 3
        return float((4.0 * (x6 * x6 - x6)).sum())

    def e_pair(self, i, j, si, sj):
        self.n_energy += 1
        if not self.inter:
            return 0.0
        d = self.pos[i] - self.pos[j]
        d -= self.L * np.round(d / self.L)
        x = (0.5 * (si + sj)) ** 2 / max(d @ d, 1e-12)
        if x < 1.0 / (RC * RC):
            return 0.0
        return 4.0 * (x ** 6 - x ** 3)

    def tail(self, sig):
        """Tail correction for the current set of diameters (all epsilon = 1)."""
        if not self.inter:
            return 0.0
        V = self.L ** 3
        s = np.add.outer(sig, sig) * 0.5
        s3 = s ** 3
        u = (8 * np.pi / 3) * s3 * ((1 / RC) ** 9 / 3 - (1 / RC) ** 3)
        return float(u.sum() - np.trace(u)) / (2 * V) if len(sig) < 60 else self._tail_counts(sig, V)

    def _tail_counts(self, sig, V):
        vals, cnt = np.unique(np.round(sig, 10), return_counts=True)
        s = 0.5 * np.add.outer(vals, vals)
        u = (8 * np.pi / 3) * s ** 3 * ((1 / RC) ** 9 / 3 - (1 / RC) ** 3)
        return float(cnt @ u @ cnt) / (2 * V)

    def counts(self):
        return np.bincount(self.types, minlength=4)

    def accept(self, lr):
        return lr >= 0.0 or math.log(1.0 - self.rng.random()) < lr

    # moves -----------------------------------------------------------------------------------
    def displace(self, dmax=0.25):
        i = self.rng.integers(len(self.types))
        self.acc["disp"][1] += 1
        new = (self.pos[i] + (self.rng.random(3) - 0.5) * dmax) % self.L
        du = self.e_one(i, p=new) - self.e_one(i)
        if self.accept(-du / self.T):
            self.pos[i] = new
            self.acc["disp"][0] += 1

    def direct(self):
        """Direct reaction move in place (no fractional pair in this mode)."""
        xi = 1 if self.rng.random() < 0.5 else -1
        n = self.counts()
        r, p = ((0, 1), (2, 3)) if xi == 1 else ((2, 3), (0, 1))
        self.acc["direct"][1] += 1
        if n[r[0]] == 0 or n[r[1]] == 0:
            return
        i = self.rng.choice(np.flatnonzero(self.types == r[0]))
        j = self.rng.choice(np.flatnonzero(self.types == r[1]))
        si, sj = SIG[p[0]], SIG[p[1]]
        old = self.e_one(i, exclude=(j,)) + self.e_one(j, exclude=(i,)) + self.e_pair(i, j, self.sig[i], self.sig[j])
        new = self.e_one(i, s=si, exclude=(j,)) + self.e_one(j, s=sj, exclude=(i,)) + self.e_pair(i, j, si, sj)
        nsig = self.sig.copy()
        nsig[i], nsig[j] = si, sj
        du = new - old + self.tail(nsig) - self.tail(self.sig)
        lr = xi * self.lnK + math.log(n[r[0]] * n[r[1]] / ((n[p[0]] + 1) * (n[p[1]] + 1))) - du / self.T
        if self.accept(lr):
            self.types[i], self.types[j] = p
            self.sig = nsig
            self.acc["direct"][0] += 1
            return True
        return False

    # fractional path --------------------------------------------------------------------------
    def designate_initial(self):
        a = self.rng.choice(np.flatnonzero(self.types == 0))
        b = self.rng.choice(np.flatnonzero(self.types == 1))
        self.pair, self.k = (a, b), 0

    def c0_counts(self):
        """Counts with the designated pair counted as A and B."""
        n = self.counts().copy()
        a, b = self.pair
        n[self.types[a]] -= 1
        n[self.types[b]] -= 1
        n[0] += 1
        n[1] += 1
        return n

    def dlnw(self):
        """ln w1 - ln w0 for the current pair (see the module docstring)."""
        n = self.c0_counts()
        return self.lnK + math.log(n[0] * n[1]) - math.log((n[2] + 1) * (n[3] + 1))

    def pair_sig(self, k):
        lam = k / self.nl
        return (1 - lam) * SIG[0] + lam * SIG[2], (1 - lam) * SIG[1] + lam * SIG[3]

    def level(self):
        a, b = self.pair
        k2 = self.k + (1 if self.rng.random() < 0.5 else -1)
        self.acc["level"][1] += 1
        if not 0 <= k2 <= self.nl:
            return
        sa, sb = self.pair_sig(k2)
        old = self.e_one(a, exclude=(b,)) + self.e_one(b, exclude=(a,)) + self.e_pair(a, b, self.sig[a], self.sig[b])
        new = self.e_one(a, s=sa, exclude=(b,)) + self.e_one(b, s=sb, exclude=(a,)) + self.e_pair(a, b, sa, sb)
        nsig = self.sig.copy()
        nsig[a], nsig[b] = sa, sb
        du = new - old + self.tail(nsig) - self.tail(self.sig)
        lr = (k2 - self.k) / self.nl * self.dlnw() - du / self.T + self.W[k2] - self.W[self.k]
        if self.accept(lr):
            self.sig = nsig
            self.k = k2
            if k2 == self.nl:
                self.types[a], self.types[b] = 2, 3
            elif k2 == 0:
                self.types[a], self.types[b] = 0, 1
            self.acc["level"][0] += 1

    def switch(self):
        """At an end level, designate a pair of the other side and jump to the other end level."""
        self.acc["switch"][1] += 1
        if self.k == 0:
            cand = (np.flatnonzero(self.types == 2), np.flatnonzero(self.types == 3), self.nl)
        elif self.k == self.nl:
            cand = (np.flatnonzero(self.types == 0), np.flatnonzero(self.types == 1), 0)
        else:
            return
        if len(cand[0]) == 0 or len(cand[1]) == 0:
            return
        if self.accept(self.W[cand[2]] - self.W[self.k]):
            self.pair = (self.rng.choice(cand[0]), self.rng.choice(cand[1]))
            self.k = cand[2]
            self.acc["switch"][0] += 1


def run(mode, n0, rho, T, lnK, n_eq, n_prod, seed, interactions=True, p_react=0.6, n_lev=6):
    """mode 'direct' or 'cfc'. Returns the histogram of N_C at physical states, the mean N_C with a
    block error, the number of composition changes, and the energy evaluations per molecule move."""
    s = RxCFC(n0, rho, T, lnK, n_lev, interactions, seed)
    N = len(s.types)
    if mode == "cfc":
        s.designate_initial()
        f = 1.0
    hist = np.zeros(N + 1)
    khist = np.zeros(n_lev + 1)
    series, changes, last_nc = [], 0, None
    for c in range(n_eq + n_prod):
        for _ in range(N):
            if s.rng.random() < p_react:
                if mode == "direct":
                    s.direct()
                else:
                    if s.rng.random() < 0.5:     # switch attempted with probability 1/2 at every level
                        s.switch()                  # (rejected away from the end levels), so that the level
                                                    # steps have the same proposal probability everywhere
                    else:
                        s.level()
                    if c < n_eq:                                  # Wang-Landau bias during equilibration
                        s.W[s.k] -= f
            else:
                s.displace()
            if c >= n_eq:
                khist[s.k] += 1
            if c >= n_eq and (mode == "direct" or s.k in (0, s.nl)):
                nc = int((s.types == 2).sum())
                hist[nc] += 1
                if last_nc is not None and nc != last_nc:
                    changes += 1
                last_nc = nc
        if mode == "cfc" and c < n_eq and c % max(1, n_eq // 8) == n_eq // 8 - 1:
            f *= 0.5
        if c >= n_eq:
            series.append(int((s.types == 2).sum()) if (mode == "direct" or s.k in (0, s.nl)) else np.nan)
        if c == n_eq - 1:
            s.n_energy = 0
            for key in s.acc:
                s.acc[key] = [0, 0]
    ser = np.array(series, float)
    ser = ser[~np.isnan(ser)]
    blocks = np.array([b.mean() for b in np.array_split(ser, 5)])
    acc = {k: v[0] / max(v[1], 1) for k, v in s.acc.items()}
    return dict(hist=hist / hist.sum(), mean=blocks.mean(), err=blocks.std(ddof=1) / math.sqrt(5), changes=changes,
                energy_per_cycle=s.n_energy / n_prod, acc=acc, W=s.W.copy(), khist=khist / khist.sum())


def exact_ideal(n0, lnK):
    """Exact distribution of N_C for the ideal mixture (Delta nu = 0)."""
    n0 = np.array(n0)
    xs = np.arange(-min(n0[2], n0[3]), min(n0[0], n0[1]) + 1)
    lw = np.array([x * lnK - sum(math.lgamma(v + 1) for v in n0 + NU * x) for x in xs])
    p = np.exp(lw - lw.max())
    p /= p.sum()
    return n0[2] + xs, p

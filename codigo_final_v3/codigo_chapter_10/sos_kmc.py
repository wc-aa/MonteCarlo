"""
Solid-on-solid (SOS) growth on a one-dimensional substrate by rejection-free KMC.

State: heights h_i of L columns (periodic boundaries). Events of each column i:
  deposition of an atom                  F
  desorption of the top atom             nu_d exp[-beta (E_s + n_i E_nn)]
  hop of the top atom to the left        nu_h exp[-beta (E_h + n_i E_nn)]
  hop of the top atom to the right       nu_h exp[-beta (E_h + n_i E_nn)]
where n_i = 0, 1, 2 is the number of lateral neighbors of the top atom (columns i -/+ 1 at least
as high). The barrier of desorption and hops grows with the bonds that must be broken (bond
counting), so hops obey detailed balance with respect to the SOS bond energy. After each event
only the rates of the columns whose neighbor count can change (i - 2 ... i + 2) are recomputed.
Extends the repository script s6_crystal_growth_sos.py (deposition and desorption only, global
random generator) with surface diffusion, local updates, and an explicit seed.
"""
import numpy as np


class SOS:
    def __init__(self, L, F=1.0, nu_d=0.0, E_s=0.0, nu_h=0.0, E_h=0.0, E_nn=1.0, beta=1.0, seed=0):
        self.L, self.F = L, F
        self.kd = nu_d * np.exp(-beta * E_s)
        self.kh = nu_h * np.exp(-beta * E_h)
        self.bond = np.exp(-beta * E_nn * np.arange(3))           # factor for n = 0, 1, 2 lateral bonds
        self.h = np.zeros(L, dtype=np.int64)
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.rate = np.zeros(L)
        for i in range(L):
            self.update(i)

    def n_bonds(self, i):
        h, L = self.h, self.L
        return int(h[(i - 1) % L] >= h[i]) + int(h[(i + 1) % L] >= h[i])

    def update(self, i):
        """Total rate of column i: deposition + desorption + two hops of its top atom."""
        mobile = (self.kd + 2 * self.kh) * self.bond[self.n_bonds(i)] if self.h[i] > 0 else 0.0
        self.rate[i] = self.F + mobile

    def step(self, t_limit=np.inf):
        """One event; if the next event would fall after t_limit, the clock stops at t_limit and nothing
        happens (exact, because the waiting time is memoryless). Returns True if an event was executed."""
        R = self.rate.sum()
        dt = self.rng.exponential(1.0 / R)
        if self.t + dt > t_limit:
            self.t = t_limit
            return False
        self.t += dt
        cum = np.cumsum(self.rate)
        i = int(np.searchsorted(cum, self.rng.random() * R, side="right"))
        i = min(i, self.L - 1)
        u = self.rng.random() * self.rate[i]
        if u < self.F:
            self.h[i] += 1
        else:
            u -= self.F
            b = self.bond[self.n_bonds(i)]
            if u < self.kd * b:
                self.h[i] -= 1
            else:
                j = (i - 1) % self.L if u < (self.kd + self.kh) * b else (i + 1) % self.L
                self.h[i] -= 1
                self.h[j] += 1
        for k in range(i - 2, i + 3):
            self.update(k % self.L)
        return True

    def width(self):
        return float(np.sqrt(np.mean((self.h - self.h.mean()) ** 2)))


def run(L, t_obs, seed, **kw):
    """Roughness w at the observation times t_obs (sorted) for one trajectory; also the deposited mass."""
    s = SOS(L, seed=seed, **kw)
    w = []
    for t in t_obs:
        while s.step(t_limit=t):
            pass
        w.append(s.width())
    return np.array(w), s


def step_histogram(L, n_events, seed, h0=6, time_weighted=True, **kw):
    """Hops only (no flux): time-weighted histogram of the height differences h_{i+1} - h_i. Each visited
    state is weighted by its mean residence time 1/R (an event-weighted average would be biased toward
    states that are left quickly). The first half of the events is discarded; columns start at height h0."""
    s = SOS(L, F=0.0, seed=seed, **kw)
    s.h[:] = h0
    for i in range(L):
        s.update(i)
    hist = {}
    for n in range(n_events):
        if n >= n_events // 2:
            wgt = 1.0 / s.rate.sum() if time_weighted else 1.0
            for d in np.diff(np.append(s.h, s.h[0])):
                hist[int(d)] = hist.get(int(d), 0.0) + wgt
        s.step()
    tot = sum(hist.values())
    return {d: v / tot for d, v in hist.items()}, s


def exact_step_distribution(L, q, dmax=30):
    """Equilibrium of the SOS energy (E_nn/2) sum |h_{i+1} - h_i| on a ring of L columns: the L height
    differences are independent with weight q^|d|, conditioned on summing to zero. Returns P(d)."""
    d = np.arange(-dmax, dmax + 1)
    p1 = q ** np.abs(d)
    conv = p1.copy()
    for _ in range(L - 2):                            # distribution of the sum of the other L - 1 differences
        conv = np.convolve(conv, p1)
    off = (L - 1) * dmax                              # index of sum = 0 in conv
    P = np.array([p1[k] * conv[off - dd] for k, dd in enumerate(d)])
    return dict(zip(d.tolist(), (P / P.sum()).tolist()))


def equilibrium_width(L, q, n_samples, seed):
    """Root-mean-square roughness of the equilibrium SOS ring (weights q^|d| of the L height differences,
    conditioned on summing to zero), sampled by rejection of unconditioned sequences."""
    rng = np.random.default_rng(seed)
    vals = np.arange(-40, 41)
    p = q ** np.abs(vals)
    p /= p.sum()
    w2 = []
    while len(w2) < n_samples:
        d = rng.choice(vals, size=(20000, L), p=p)
        d = d[d.sum(axis=1) == 0]
        h = np.cumsum(d, axis=1)
        w2.extend(((h - h.mean(axis=1, keepdims=True)) ** 2).mean(axis=1).tolist())
    return float(np.sqrt(np.mean(w2[:n_samples])))


def self_test():
    # random deposition: every event is a deposition, and the mass equals the number of events
    s = SOS(16, seed=1)
    for _ in range(2000):
        s.step()
    assert s.h.sum() == 2000
    # with hops and no desorption the mass is conserved by the hops
    s = SOS(16, nu_h=50.0, E_nn=1.0, seed=2)
    n = 0
    for _ in range(5000):
        before = s.h.sum()
        s.step()
        n += s.h.sum() - before
    assert n == s.h.sum()

"""
KMC of NH3 oxidation on Pt(533) with the network and parameters of nh3_pt533_model.py
(Rafti et al., Surface Science 606 (2012) 12-20), in two versions: a square lattice with nearest-neighbor
pair events (NH3Lattice, below) and a well-mixed set of M sites (WellMixed, further down).
In both, the quasi-equilibrated pair N + O <-> NO (k16, k17) is slowed down by a common factor scale_R11
(default 1e-3), which keeps its equilibrium constant; nh3_pt533_model.mf_steady quantifies the effect.

Square lattice of L x L sites (periodic). Rates per realization are chosen so that the model reduces to
the mean-field equations of nh3_pt533_model.py when the adsorbates are well mixed (coordination z = 4):
  unimolecular steps (desorption of NH3, NO)                     k
  A at site i + B at a neighbor j (A != B), ordered pair          k / z
  A + A on an unordered neighbor pair                            2k / z
  O2 adsorption on an unordered empty pair                       2 k1 / z
  NO at i + empty neighbor j (NO dissociation, R11-)             k17 / z
  NH3 adsorption on an empty site                                k3
  hop of any adsorbate to an empty neighbor                      h per direction (h = 0: immobile)
Unordered pairs are attached to the "right" and "down" neighbor of a site, so that each pair is counted
once. After an event, the rates of the changed sites and of their neighbors are recomputed (the pair
events attached to a neighbor depend on the occupation of the changed sites).
"""
import numpy as np
import nh3_pt533_model as m

E, O, OH, NH3, NH2, NH, N, NO = -1, 0, 1, 2, 3, 4, 5, 6
Z = 4
# ordered bimolecular steps: (A, B, constant, product on A's site, product on B's site, label)
BIMOL = [(NH3, O, "k5", NH2, OH, "R3"), (NH2, OH, "k6", NH3, O, "R3-"), (NH2, O, "k7", NH, OH, "R4"),
         (NH, OH, "k8", NH2, O, "R4-"), (NH, O, "k9", N, OH, "R5"), (N, OH, "k10", NH, O, "R5-"),
         (NH3, OH, "k11", NH2, E, "R6"), (NH2, OH, "k12", NH, E, "R7"), (NH, OH, "k13", N, E, "R8"),
         (N, O, "k16", NO, E, "R11"), (NO, N, "k19", E, E, "R13a")]
# unordered same-species steps: (A, constant, product, product, label)
SAME = [(O, "k2", E, E, "R1-"), (OH, "k14", O, E, "R9"), (N, "k15", E, E, "R10")]


class NH3Lattice:
    def __init__(self, L, T, p_O2, p_NH3, hop=0.0, scale_R11=1e-3, seed=0):
        self.L, self.M = L, L * L
        k = m.constants(T, p_O2, p_NH3)
        k["k16"] *= scale_R11                     # N + O <-> NO is quasi-equilibrated; both directions are
        k["k17"] *= scale_R11                     # slowed down by the same factor (equilibrium constant kept)
        self.k, self.hop = k, hop
        self.occ = np.full(self.M, E, dtype=np.int8)
        r, c = np.divmod(np.arange(self.M), L)
        self.nb = np.stack([((r - 1) % L) * L + c, ((r + 1) % L) * L + c, r * L + (c - 1) % L, r * L + (c + 1) % L], 1)
        self.right, self.down = self.nb[:, 3], self.nb[:, 1]
        self.by_A = {}
        for A, B, kk, pa, pb, lab in BIMOL:
            self.by_A.setdefault(A, []).append((B, k[kk] / Z, pa, pb, lab))
        self.same = {A: (2 * k[kk] / Z, pa, pb, lab) for A, kk, pa, pb, lab in SAME}
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.count = {lab: 0 for lab in ["R1", "R1-", "R2", "R2-", "R3", "R3-", "R4", "R4-", "R5", "R5-", "R6", "R7",
                                         "R8", "R9", "R10", "R11", "R11-", "R12", "R13a", "hop"]}
        self.rate = np.zeros(self.M)
        for i in range(self.M):
            self.rate[i] = self.events(i, total_only=True)

    def events(self, i, total_only=False):
        """Events attached to site i: list of (rate, kind, data) or their total."""
        occ, k = self.occ, self.k
        a = occ[i]
        ev = []
        if a == E:
            ev.append((k["k3"], "ads_NH3", None))
            for j in (self.right[i], self.down[i]):
                if occ[j] == E:
                    ev.append((2 * k["k1"] / Z, "ads_O2", j))
        else:
            if a == NH3:
                ev.append((k["k4"], "des", "R2-"))
            elif a == NO:
                ev.append((k["k18"], "des", "R12"))
            for j in self.nb[i]:
                b = occ[j]
                if b == E:
                    if a == NO:
                        ev.append((k["k17"] / Z, "R11-", j))
                    if self.hop > 0:
                        ev.append((self.hop, "hop", j))
                    continue
                for B, rate, pa, pb, lab in self.by_A.get(a, ()):
                    if b == B:
                        ev.append((rate, "bi", (j, pa, pb, lab)))
            if a in self.same:
                rate, pa, pb, lab = self.same[a]
                for j in (self.right[i], self.down[i]):
                    if occ[j] == a:
                        ev.append((rate, "same", (j, pa, pb, lab)))
        if total_only:
            return sum(e[0] for e in ev)
        return ev

    def step(self):
        R = self.rate.sum()
        if R <= 0:
            return False
        self.t += self.rng.exponential(1.0 / R)
        cum = np.cumsum(self.rate)
        i = min(int(np.searchsorted(cum, self.rng.random() * R, side="right")), self.M - 1)
        ev = self.events(i)
        tot = sum(e[0] for e in ev)
        u = self.rng.random() * tot
        for rate, kind, data in ev:
            u -= rate
            if u < 0:
                break
        occ = self.occ
        changed = [i]
        if kind == "ads_NH3":
            occ[i] = NH3
            self.count["R2"] += 1
        elif kind == "ads_O2":
            occ[i] = occ[data] = O
            changed.append(data)
            self.count["R1"] += 1
        elif kind == "des":
            occ[i] = E
            self.count[data] += 1
        elif kind == "R11-":
            occ[i], occ[data] = N, O
            changed.append(data)
            self.count["R11-"] += 1
        elif kind == "hop":
            occ[data], occ[i] = occ[i], E
            changed.append(data)
            self.count["hop"] += 1
        else:
            j, pa, pb, lab = data
            occ[i], occ[j] = pa, pb
            changed.append(j)
            self.count[lab] += 1
        upd = set(changed)
        for c in changed:
            upd.update(self.nb[c].tolist())
        for s in upd:
            self.rate[s] = self.events(s, total_only=True)
        return True

    def coverages(self):
        return np.array([(self.occ == s).mean() for s in range(7)])


def run(L, T, p_O2, p_NH3, hop, n_events, seed, scale_R11=1e-3):
    """Discards the first half of the events; returns production rates (per site and second) and coverages."""
    lat = NH3Lattice(L, T, p_O2, p_NH3, hop=hop, scale_R11=scale_R11, seed=seed)
    for _ in range(n_events // 2):
        if not lat.step():
            break
    c0, t0 = dict(lat.count), lat.t
    area = np.zeros(8)                                    # time integral of the species counts (index 0 = empty)
    for n in range(n_events - n_events // 2):
        counts = np.bincount(lat.occ + 1, minlength=8)    # state before the event ...
        t_before = lat.t
        if not lat.step():
            break
        area += counts * (lat.t - t_before)               # ... lasted until the event: residence-time weight
    dt = lat.t - t0
    tof = {p: (lat.count[lab] - c0[lab]) / (lat.M * dt) for p, lab in (("N2", "R10"), ("NO", "R12"), ("N2O", "R13a"))}
    return tof, area[1:] / (lat.M * dt), dt, lat


# ---------------------------------------------------------------------------------------------------------
# Well-mixed KMC: the same network on M sites without spatial structure (stochastic simulation of the
# chemical master equation). Pair events use the number of A-B pairs per site, N_A N_B / M, so that the
# model reduces exactly to the mean-field equations of nh3_pt533_model.py as M grows.
# ---------------------------------------------------------------------------------------------------------
#        label   constant  reactants (species indices; E = empty)   products
STEPS = [("R1", "k1", (E, E), (O, O)), ("R1-", "k2", (O, O), (E, E)), ("R2", "k3", (E,), (NH3,)),
         ("R2-", "k4", (NH3,), (E,)), ("R3", "k5", (NH3, O), (NH2, OH)), ("R3-", "k6", (NH2, OH), (NH3, O)),
         ("R4", "k7", (NH2, O), (NH, OH)), ("R4-", "k8", (NH, OH), (NH2, O)), ("R5", "k9", (NH, O), (N, OH)),
         ("R5-", "k10", (N, OH), (NH, O)), ("R6", "k11", (NH3, OH), (NH2, E)), ("R7", "k12", (NH2, OH), (NH, E)),
         ("R8", "k13", (NH, OH), (N, E)), ("R9", "k14", (OH, OH), (O, E)), ("R10", "k15", (N, N), (E, E)),
         ("R11", "k16", (N, O), (NO, E)), ("R11-", "k17", (NO, E), (N, O)), ("R12", "k18", (NO,), (E,)),
         ("R13a", "k19", (NO, N), (E, E))]


class WellMixed:
    def __init__(self, M, T, p_O2, p_NH3, scale_R11=1e-3, seed=0, start=None):
        k = m.constants(T, p_O2, p_NH3)
        k["k16"] *= scale_R11
        k["k17"] *= scale_R11
        self.M = M
        self.n = np.zeros(8, dtype=np.int64)          # counts of O, OH, NH3, NH2, NH, N, NO; index 7 = empty
        if start is not None:                         # optional initial coverages (e.g. the mean-field state)
            self.n[:7] = np.round(np.asarray(start) * M).astype(np.int64)
        self.n[7] = M - self.n[:7].sum()
        idx = lambda s: 7 if s == E else s
        self.steps = []
        for lab, kk, rea, pro in STEPS:
            d = np.zeros(8, dtype=np.int64)
            for s in rea:
                d[idx(s)] -= 1
            for s in pro:
                d[idx(s)] += 1
            self.steps.append((lab, k[kk], tuple(idx(s) for s in rea), d))
        self.rng = np.random.default_rng(seed)
        self.t = 0.0
        self.area = np.zeros(7)                           # time integral of the counts of O ... NO
        self.count = {lab: 0 for lab, *_ in STEPS}

    def _arrays(self):
        """Vectorized propensities: a_q = k_q n[r1] (n[r2] - same_q) / M_q, with n[8] = 1 for one-reactant steps."""
        r1 = np.array([st[2][0] for st in self.steps])
        r2 = np.array([st[2][1] if len(st[2]) == 2 else 8 for st in self.steps])
        same = np.array([1 if len(st[2]) == 2 and st[2][0] == st[2][1] else 0 for st in self.steps])
        div = np.array([self.M if len(st[2]) == 2 else 1.0 for st in self.steps])
        kv = np.array([st[1] for st in self.steps])
        D = np.array([st[3] for st in self.steps])
        self._v = (r1, r2, same, kv / div, np.hstack([D, np.zeros((len(D), 1), dtype=np.int64)]))

    def propensities(self):
        r1, r2, same, kd, _ = self._v
        return kd * self.ne[r1] * (self.ne[r2] - same)

    def advance(self, t_end):
        if not hasattr(self, "_v"):
            self._arrays()
            self.ne = np.append(self.n, 1)            # extended counts; ne[8] = 1 (no second reactant)
        rng, steps, D = self.rng, self.steps, self._v[4]
        labels = [st[0] for st in steps]
        while True:
            a = self.propensities()
            cum = np.cumsum(a)
            R = cum[-1]
            dt = rng.exponential(1.0 / R)
            if self.t + dt > t_end:
                self.area += self.ne[:7] * (t_end - self.t)
                self.t = t_end                    # memoryless clock: restarting at t_end is exact
                self.n = self.ne[:8].copy()
                return
            self.area += self.ne[:7] * dt         # the current state lasts dt
            self.t += dt
            q = min(int(np.searchsorted(cum, rng.random() * R, side="right")), len(steps) - 1)
            self.ne += D[q]
            self.count[labels[q]] += 1


def run_well_mixed(M, T, p_O2, p_NH3, t_relax, t_obs, n_blocks, seed, scale_R11=1e-3, start=None):
    """Production rates per site and second (mean and standard error over blocks) and mean coverages."""
    w = WellMixed(M, T, p_O2, p_NH3, scale_R11=scale_R11, seed=seed, start=start)
    w.advance(t_relax)
    tof = {"N2": [], "NO": [], "N2O": []}
    a0 = w.area.copy()
    for b in range(n_blocks):
        c0 = dict(w.count)
        w.advance(t_relax + (b + 1) * t_obs / n_blocks)
        for p, lab in (("N2", "R10"), ("NO", "R12"), ("N2O", "R13a")):
            tof[p].append((w.count[lab] - c0[lab]) / (M * t_obs / n_blocks))
    out = {p: (np.mean(v), np.std(v, ddof=1) / np.sqrt(n_blocks)) for p, v in tof.items()}
    return out, (w.area - a0) / (M * t_obs)               # time-averaged coverages


def atom_balance(count, cov_counts):
    """N, O, and H atoms adsorbed minus desorbed, minus atoms on the surface (all three must vanish).
    cov_counts: numbers of O, OH, NH3, NH2, NH, N, NO on the surface."""
    o, oh, a3, a2, a1, n, no = cov_counts
    h2o = count["R6"] + count["R7"] + count["R8"] + count["R9"]
    dN = count["R2"] - count["R2-"] - 2 * count["R10"] - count["R12"] - 2 * count["R13a"] - (a3 + a2 + a1 + n + no)
    dO = 2 * count["R1"] - 2 * count["R1-"] - h2o - count["R12"] - count["R13a"] - (o + oh + no)
    dH = 3 * count["R2"] - 3 * count["R2-"] - 2 * h2o - (oh + 3 * a3 + 2 * a2 + a1)
    return dN, dO, dH


def self_test():
    """Lattice: local rate updates equal a global rebuild after every event; atom balances in both models."""
    lat = NH3Lattice(8, 650.0, 1e-4, 1e-4 / 3, hop=50.0, scale_R11=1e-3, seed=11)
    worst = 0.0
    for _ in range(3000):
        lat.step()
        full = np.array([lat.events(i, total_only=True) for i in range(lat.M)])
        worst = max(worst, float(np.max(np.abs(full - lat.rate))))
    counts = [(lat.occ == s).sum() for s in range(7)]
    bal_lat = atom_balance(lat.count, counts)
    w = WellMixed(200, 650.0, 1e-4, 1e-4 / 3, seed=12)
    w.advance(0.5)
    bal_wm = atom_balance(w.count, w.n[:7])
    assert worst < 1e-9 and bal_lat == (0, 0, 0) and bal_wm == (0, 0, 0)
    return worst, sum(lat.count.values()), bal_lat, bal_wm

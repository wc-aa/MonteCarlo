"""Dynamic catalog of adsorption, desorption, and diffusion on a square lattice (engine of the
Reference Laboratory of Section 10.6.6).

Lattice gas with grand-canonical energy H = -(E_b + mu) N - E_nn * (number of occupied
nearest-neighbor pairs). Elementary events and rates (units of 1/time):
  adsorption on an empty site        k_a = nu0 exp(beta mu)
  desorption of a particle with n    k_d = nu0 exp[-beta (E_b + n E_nn)]
  occupied neighbors
  hop i -> j to an empty neighbor    k_h = nu_h exp(-beta E_h) min(1, exp(-beta dH)),
                                     dH = -E_nn (n_j - n_i), with n_j counted without i
Adsorption/desorption and the hops each satisfy detailed balance with respect to H, so
the stationary state is the equilibrium lattice gas. (A hop rate that ignores dH, as in
the repository script s4_ads_des_diff_kmc.py, breaks detailed balance when E_nn != 0.)

After each event only the rates of the sites in the dependency neighborhood are updated
(the changed sites and their neighbors, plus the second shell for hops, because the hop
rate of a neighbor depends on the occupation around its target). The two invariants of
Section 10.6.1 are checked: the local update coincides with a global rebuild, and the
particle number equals adsorptions minus desorptions.
"""

import numpy as np


class Lattice:
    def __init__(self, L, mu, E_b, E_nn, beta=1.0, nu0=1.0e2, nu_h=1.0e3, E_h=0.3, hops=True):
        self.L, self.M = L, L * L
        self.mu, self.E_b, self.E_nn, self.beta = mu, E_b, E_nn, beta
        self.nu0, self.nu_h, self.E_h, self.hops = nu0, nu_h, E_h, hops
        self.occ = np.zeros(self.M, dtype=np.int8)
        r, c = np.divmod(np.arange(self.M), L)
        self.nb = np.stack([((r - 1) % L) * L + c, ((r + 1) % L) * L + c,
                            r * L + (c - 1) % L, r * L + (c + 1) % L], axis=1)
        self.k_ads = np.zeros(self.M); self.k_des = np.zeros(self.M)
        self.k_hop = np.zeros((self.M, 4))
        self.counts = dict(ads=0, des=0, hop=0)
        self.rebuild()

    def n_occ(self, i, exclude=-1):
        return sum(int(self.occ[j]) for j in self.nb[i] if j != exclude)

    def site_rates(self, i):
        """Rates of the events that start at site i (adsorption, desorption, 4 hops)."""
        b = self.beta
        if self.occ[i] == 0:
            return self.nu0 * np.exp(b * self.mu), 0.0, np.zeros(4)
        n_i = self.n_occ(i)
        k_d = self.nu0 * np.exp(-b * (self.E_b + n_i * self.E_nn))
        hop = np.zeros(4)
        if self.hops:
            for d, j in enumerate(self.nb[i]):
                if self.occ[j] == 0:
                    dH = -self.E_nn * (self.n_occ(j, exclude=i) - n_i)
                    hop[d] = self.nu_h * np.exp(-b * self.E_h) * min(1.0, np.exp(-b * dH))
        return 0.0, k_d, hop

    def rebuild(self):
        for i in range(self.M):
            self.k_ads[i], self.k_des[i], self.k_hop[i] = self.site_rates(i)

    def refresh(self, sites):
        for i in sites:
            self.k_ads[i], self.k_des[i], self.k_hop[i] = self.site_rates(i)

    def step(self, rng):
        """One rejection-free KMC event. Returns the time increment."""
        ra, rd, rh = self.k_ads.sum(), self.k_des.sum(), self.k_hop.sum()
        R = ra + rd + rh
        u = rng.random() * R
        if u < ra:
            i = int(np.searchsorted(np.cumsum(self.k_ads), u, side="right"))
            self.occ[i] = 1; self.counts["ads"] += 1
            changed = [i]
        elif u < ra + rd:
            i = int(np.searchsorted(np.cumsum(self.k_des), u - ra, side="right"))
            self.occ[i] = 0; self.counts["des"] += 1
            changed = [i]
        else:
            flat = self.k_hop.ravel()
            k = int(np.searchsorted(np.cumsum(flat), u - ra - rd, side="right"))
            i, d = divmod(k, 4)
            j = self.nb[i, d]
            self.occ[i], self.occ[j] = 0, 1; self.counts["hop"] += 1
            changed = [i, j]
        shell1 = set(changed) | {int(n) for s in changed for n in self.nb[s]}
        shell2 = shell1 | {int(n) for s in shell1 for n in self.nb[s]}
        self.refresh(shell2)              # dependency neighborhood (two shells)
        return -np.log(1.0 - rng.random()) / R          # 1 - u lies in (0, 1]: never log(0)


def run(lat, n_events, seed, check_every=0):
    """Runs n_events; returns times and coverages (every 50 events, for plots), the time-weighted mean
    coverage of the second half of the events, and the largest local/global mismatch. The coverage of
    each visited state is weighted by its residence time dt: an average per event would over-represent
    the states with a large total rate (Section 10.10.1)."""
    rng = np.random.default_rng(seed)
    t, ts, th, worst = 0.0, [], [], 0.0
    area = span = 0.0
    for e in range(n_events):
        before = lat.occ.mean()
        dt = lat.step(rng)
        t += dt
        if e >= n_events // 2:
            area += before * dt                      # the state 'before' lasted dt
            span += dt
        if e % 50 == 0:
            ts.append(t); th.append(lat.occ.mean())
        if check_every and e % check_every == 0:
            local = (lat.k_ads.copy(), lat.k_des.copy(), lat.k_hop.copy())
            lat.rebuild()
            worst = max(worst, max(np.abs(a - b).max() for a, b in zip(local, (lat.k_ads, lat.k_des, lat.k_hop))))
        assert lat.occ.sum() == lat.counts["ads"] - lat.counts["des"], "particle balance violated"
    return np.array(ts), np.array(th), area / span, worst


def main():
    # Invariants on a small lattice with lateral interactions and hops
    lat = Lattice(L=8, mu=-1.0, E_b=1.0, E_nn=0.25)
    _, _, _, worst = run(lat, 3000, seed=1, check_every=1)
    print(f"local vs global rebuild, largest rate difference: {worst:.1e}")
    print(f"particles = {lat.occ.sum()}, adsorptions - desorptions = {lat.counts['ads'] - lat.counts['des']}")
    # Langmuir limit: without lateral interactions theta = K/(1+K), K = exp[beta (mu + E_b)]
    m = [run(Lattice(L=12, mu=-1.0, E_b=1.0, E_nn=0.0), 80000, seed=s)[2] for s in (2, 3, 4, 5)]
    print(f"E_nn = 0: theta = {np.mean(m):.4f} +/- {np.std(m, ddof=1) / 2:.4f} (Langmuir 0.5; four seeds)")


if __name__ == "__main__":
    main()

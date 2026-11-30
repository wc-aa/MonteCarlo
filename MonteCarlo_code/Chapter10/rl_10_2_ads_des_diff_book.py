"""
Reference Laboratory of Section 10.6.6 (book run): adsorption, desorption, and diffusion with a
locally updated catalog (engine dynamic_catalog.py). First the two invariants of the catalog
(local update = global rebuild after every event; particle balance), then three checks on a
20 x 20 lattice:
  (a) E_nn = 0: stationary coverage against the Langmuir value K/(1 + K);
  (b) E_nn = 0.25 with and without hops: the hops satisfy detailed balance, so they
      must not change the stationary (equilibrium) coverage, only the kinetics;
  (c) the original hop rule of s4_ads_des_diff_kmc.py (hop rate independent of the
      lateral energy) for comparison, which does change it.
Four seeds per case; coverage averaged over the second half of each run with each state weighted by its
residence time, error from the spread of the seeds. Writes rl_10_2_coverage.csv, rl_10_2_traces.csv, and
figures/rl_10_2_ads_des_diff.png/.svg.
"""
import csv, sys
import numpy as np
import mcbook_style as S
import matplotlib.pyplot as plt
sys.path.insert(0, ".")
import dynamic_catalog as tb

L, N_EV, SEEDS = 20, 400_000, (11, 12, 13, 14)
P = dict(mu=-1.0, E_b=1.0, beta=1.0, nu0=1.0e2, nu_h=1.0e3, E_h=0.3)


class OriginalHops(tb.Lattice):
    """Hop rate of the repository script: nu_h exp(-beta E_h) per empty neighbor, ignoring dH."""
    def site_rates(self, i):
        a, d, hop = super().site_rates(i)
        if self.occ[i] == 1 and self.hops:
            hop = np.array([self.nu_h * np.exp(-self.beta * self.E_h) if self.occ[j] == 0 else 0.0 for j in self.nb[i]])
        return a, d, hop


def case(cls, E_nn, hops):
    vals, trace = [], None
    for s in SEEDS:
        lat = cls(L=L, E_nn=E_nn, hops=hops, **P)
        ts, th, mean_t, _ = tb.run(lat, N_EV if hops else N_EV // 10, seed=s)
        vals.append(mean_t)                              # time-weighted mean over the second half of the events
        if trace is None:
            trace = (ts, th)
    v = np.array(vals)
    return v.mean(), v.std(ddof=1) / np.sqrt(len(v)), trace


def main():
    lat = tb.Lattice(L=8, mu=-1.0, E_b=1.0, E_nn=0.25)
    _, _, _, worst = tb.run(lat, 3000, seed=1, check_every=1)
    print(f"Invariants (L = 8, E_nn = 0.25, 3000 events checked one by one): largest difference between local "
          f"update and global rebuild {worst:.1e}; particles {lat.occ.sum()} = adsorptions - desorptions "
          f"{lat.counts['ads'] - lat.counts['des']}")
    K = np.exp(P["beta"] * (P["mu"] + P["E_b"]))
    rows, traces = [], []
    for label, cls, E_nn, hops in (("Langmuir check, hops", tb.Lattice, 0.0, True),
                                   ("E_nn = 0.25, hops (detailed balance)", tb.Lattice, 0.25, True),
                                   ("E_nn = 0.25, no hops", tb.Lattice, 0.25, False),
                                   ("E_nn = 0.25, original hop rule", OriginalHops, 0.25, True)):
        m, e, tr = case(cls, E_nn, hops)
        rows.append((label, E_nn, int(hops), m, e))
        traces.append((label, tr))
        print(f"{label:40s} theta = {m:.4f} +/- {e:.4f}", flush=True)
    print(f"Langmuir value: {K / (1 + K):.4f}")
    with open("rl_10_2_coverage.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "E_nn", "hops", "theta", "err"])
        w.writerows(rows)
    with open("rl_10_2_traces.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["case", "t", "theta"])
        for label, (ts, th) in traces[:3]:
            for k in range(0, len(ts), max(1, len(ts) // 2000)):
                w.writerow([label, ts[k], th[k]])
    plot()


def plot():
    K = np.exp(P["beta"] * (P["mu"] + P["E_b"]))
    rows = [(r[0], float(r[3]), float(r[4])) for r in list(csv.reader(open("rl_10_2_coverage.csv")))[1:]]
    tr = list(csv.reader(open("rl_10_2_traces.csv")))[1:]
    S.apply()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    names = {"Langmuir check, hops": r"$E_{nn} = 0$, hops", "E_nn = 0.25, hops (detailed balance)":
             r"$E_{nn} = 0.25$, hops (detailed balance)", "E_nn = 0.25, no hops": r"$E_{nn} = 0.25$, no hops"}
    for (label, nice), c in zip(names.items(), (S.BLUE, S.VERMILION, S.GREY)):
        t = np.array([float(x[1]) for x in tr if x[0] == label])
        th = np.array([float(x[2]) for x in tr if x[0] == label])
        a1.plot(t, th, color=c, lw=1.0, label=nice)
    a1.axhline(K / (1 + K), color=S.BLACK, ls=":", lw=1.4)
    a1.set_xlabel("time (model units)")
    a1.set_ylabel(r"coverage $\theta$")
    a1.set_title("(a)")
    a1.legend(loc="lower right", fontsize=10)
    x = np.arange(4)
    a2.errorbar(x, [r[1] for r in rows], yerr=[r[2] for r in rows], fmt="o", color=S.VERMILION, mec="black", mew=0.5,
                ms=8, capsize=4)
    a2.set_xticks(x)
    a2.set_xticklabels([r"$E_{nn} = 0$", r"$E_{nn} = 0.25$" + "\nhops", r"$E_{nn} = 0.25$" + "\nno hops",
                        r"$E_{nn} = 0.25$" + "\noriginal hops"], fontsize=11)
    a2.axhline(K / (1 + K), color=S.BLACK, ls=":", lw=1.4)
    a2.set_ylabel(r"stationary $\theta$")
    a2.set_title("(b)")
    fig.tight_layout()
    S.save(fig, "rl_10_2_ads_des_diff")


if __name__ == "__main__":
    plot() if sys.argv[1:] == ["plot"] else main()

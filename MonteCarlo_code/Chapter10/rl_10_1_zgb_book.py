"""
Reference Laboratory of Section 10.6.3 (book run): kinetic phase diagram of the ZGB model in
continuous time. Same rules as run_zgb_bkl() of s5_zgb_catalysis.py (CO adsorption with
rate y_CO per empty site, O2 adsorption with rate (1 - y_CO)/2 per empty nearest-neighbor
pair, instantaneous CO + O reaction with a random reactive neighbor), written with
vectorized lattice scans so that L = 32 runs are affordable, and with three additions:
  1. absorbing (poisoned) states are detected and reported, instead of averaging the
     transient that precedes them;
  2. the CO2 production rate and the coverages (each state weighted by its residence time) are
     measured in the second half of the simulated time only;
  3. one seed per y_CO, recorded in the output.
Writes rl_10_1_zgb.csv and figures/rl_10_1_zgb.png/.svg (python rl_10_1_zgb_book.py plot redraws it from the CSV file).
"""
import csv
import numpy as np
import mcbook_style as S
import matplotlib.pyplot as plt

L = 32
N_EVENTS = 1_000_000
Y = np.round(np.arange(0.30, 0.6001, 0.01), 2)
EMPTY, O, CO = 0, 1, 2


def nbrs(i):
    r, c = divmod(i, L)
    return (((r - 1) % L) * L + c, ((r + 1) % L) * L + c, r * L + (c - 1) % L, r * L + (c + 1) % L)


NB = [nbrs(i) for i in range(L * L)]
RIGHT = np.array([nbrs(i)[3] for i in range(L * L)]); DOWN = np.array([nbrs(i)[1] for i in range(L * L)])


def react(lat, site, partner, rng):
    cand = [n for n in NB[site] if lat[n] == partner]
    if cand:
        lat[cand[rng.integers(len(cand))]] = EMPTY; lat[site] = EMPTY
        return 1
    return 0


def run(y, seed):
    rng = np.random.default_rng(seed)
    lat = np.zeros(L * L, dtype=np.int8)
    t, nrx = 0.0, 0
    ts, rx, cov = [], [], []
    t_ev, dt_ev, cov_ev = np.empty(N_EVENTS), np.empty(N_EVENTS), np.empty((N_EVENTS, 2))
    absorbed = False
    for ev in range(N_EVENTS):
        e = lat == EMPTY
        sites = np.flatnonzero(e)
        pr = np.flatnonzero(e & e[RIGHT]); pd = np.flatnonzero(e & e[DOWN])
        r_co = y * len(sites); r_o2 = 0.5 * (1 - y) * (len(pr) + len(pd)); R = r_co + r_o2
        if R == 0.0:
            absorbed = True
            break
        dt = -np.log(1.0 - rng.random()) / R          # 1 - u lies in (0, 1]: never log(0)
        t_ev[ev], dt_ev[ev] = t, dt                       # the current state lasts dt from time t
        cov_ev[ev] = ((lat == CO).mean(), (lat == O).mean())
        t += dt
        if rng.random() * R < r_co:
            s = sites[rng.integers(len(sites))]
            lat[s] = CO
            nrx += react(lat, s, O, rng)
        else:
            k = rng.integers(len(pr) + len(pd))
            s1 = pr[k] if k < len(pr) else pd[k - len(pr)]
            s2 = RIGHT[s1] if k < len(pr) else DOWN[s1]
            lat[s1] = O; lat[s2] = O
            nrx += react(lat, s1, CO, rng)
            if lat[s2] == O:
                nrx += react(lat, s2, CO, rng)
        if ev % 20 == 0:
            ts.append(t); rx.append(nrx); cov.append(((lat == CO).mean(), (lat == O).mean()))
    ts.append(t); rx.append(nrx); cov.append(((lat == CO).mean(), (lat == O).mean()))
    ts, rx, cov = np.array(ts), np.array(rx), np.array(cov)
    if absorbed:
        return dict(absorbed=1, t_end=t, theta_CO=cov[-1, 0], theta_O=cov[-1, 1], rate=0.0)
    h = np.searchsorted(ts, ts[-1] / 2)
    rate = (rx[-1] - rx[h]) / (L * L * (ts[-1] - ts[h]))
    sel = t_ev >= t / 2                                   # second half of the simulated time
    w = dt_ev[sel]                                        # each state weighted by its residence time
    th = (cov_ev[sel] * w[:, None]).sum(axis=0) / w.sum()
    return dict(absorbed=0, t_end=t, theta_CO=th[0], theta_O=th[1], rate=rate)


def main():
    rows = []
    for k, y in enumerate(Y):
        r = run(float(y), 2026 + k)
        rows.append(dict(y_CO=y, seed=2026 + k, **r))
        print(f"y_CO = {y:.2f}: {'POISONED' if r['absorbed'] else 'reactive'}  CO = {r['theta_CO']:.3f}, O = {r['theta_O']:.3f}, R_CO2 = {r['rate']:.4f}, t_end = {r['t_end']:.1f}", flush=True)
    with open("rl_10_1_zgb.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    plot(rows)


def plot(rows):
    a = {k: np.array([r[k] for r in rows], dtype=float) for k in rows[0]}
    ab = a["absorbed"] == 1
    re = ~ab
    S.apply()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2))
    ax1.plot(a["y_CO"][re], a["theta_CO"][re], "o-", color=S.VERMILION, mec="black", mew=0.5, ms=6, lw=1.6,
             label=r"$\theta_{\mathrm{CO}}$")
    ax1.plot(a["y_CO"][re], a["theta_O"][re], "s-", color=S.BLUE, mec="black", mew=0.5, ms=6, lw=1.6,
             label=r"$\theta_{\mathrm{O}}$")
    ax1.plot(a["y_CO"][ab], a["theta_CO"][ab], "o", mfc="white", mec=S.VERMILION, mew=1.4, ms=6)
    ax1.plot(a["y_CO"][ab], a["theta_O"][ab], "s", mfc="white", mec=S.BLUE, mew=1.4, ms=6, label="poisoned (final state)")
    for x in (0.389, 0.525):
        ax1.axvline(x, color=S.GREY, ls=":", lw=1.4)
        ax2.axvline(x, color=S.GREY, ls=":", lw=1.4)
    ax1.set_xlabel(r"$y_{\mathrm{CO}}$")
    ax1.set_ylabel("coverage")
    ax1.set_title("(a)")
    ax1.legend(loc="center left")
    ax2.plot(a["y_CO"], a["rate"], "o-", color=S.BLACK, mfc=S.GREEN, mec="black", mew=0.5, ms=6, lw=1.6)
    ax2.set_xlabel(r"$y_{\mathrm{CO}}$")
    ax2.set_ylabel(r"CO$_2$ per site and unit time")
    ax2.set_title("(b)")
    fig.tight_layout()
    S.save(fig, "rl_10_1_zgb")

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "plot":
        rows = list(csv.DictReader(open("rl_10_1_zgb.csv")))
        plot([{k: float(v) for k, v in r.items()} for r in rows])
    else:
        main()

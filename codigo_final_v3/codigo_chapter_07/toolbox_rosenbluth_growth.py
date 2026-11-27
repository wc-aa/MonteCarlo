"""
Toolbox — Chain growth on the square lattice: simple sampling versus Rosenbluth weights
========================================================================================
Chapter 7, Monte Carlo Simulations Applied to the Study of Polymers.

Self-avoiding walks (SAWs) of n steps on the square lattice are generated in two ways:
  * simple sampling: each step goes to one of the 3 non-reversing neighbors with equal
    probability; the walk is discarded as soon as it hits an occupied site. All SAWs are
    produced with the same probability, and the success probability is exactly
    c_n / (4 3^(n-1)), where c_n is the number of n-step SAWs;
  * Rosenbluth growth: each step goes to one of the m_i free neighbors; the walk carries the
    weight W = prod_i m_i (W = 0 if it gets trapped). Then <W> = c_n exactly and
    <A> = sum W A / sum W is unbiased.
Both are compared with exact enumeration for n <= N_ENUM. For long chains the script measures
the effective sample size of the Rosenbluth weights, (sum W)^2 / (M sum W^2), whose decay
with n is the weight-degeneracy problem that motivates PERM.
Usage:  python toolbox_rosenbluth_growth.py
"""
import numpy as np
from common_plot import plt, save, log_ticks

DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))
N_ENUM = 12


def enumerate_saws(n_max):
    """Exact number of n-step SAWs, c_n, and sum of R^2 over them, for n = 1..n_max."""
    c = np.zeros(n_max + 1, dtype=np.int64); sR2 = np.zeros(n_max + 1, dtype=np.int64)
    visited = {(0, 0)}

    def grow(x, y, n):
        for dx, dy in DIRS:
            p = (x + dx, y + dy)
            if p in visited:
                continue
            c[n + 1] += 1; sR2[n + 1] += p[0] ** 2 + p[1] ** 2
            if n + 1 < n_max:
                visited.add(p); grow(p[0], p[1], n + 1); visited.remove(p)
    grow(0, 0, 0)
    return c, sR2


def simple_sampling(n, n_ok, rng):
    """Returns (R^2 of n_ok successful walks, number of attempts)."""
    R2, attempts = [], 0
    while len(R2) < n_ok:
        attempts += 1
        x = y = 0; visited = {(0, 0)}; last = None; ok = True
        for _ in range(n):
            opts = [d for d in DIRS if last is None or d != (-last[0], -last[1])]
            d = opts[rng.integers(len(opts))]
            x, y = x + d[0], y + d[1]
            if (x, y) in visited:
                ok = False; break
            visited.add((x, y)); last = d
        if ok:
            R2.append(x * x + y * y)
    return np.array(R2), attempts


def rosenbluth(n, M, rng):
    """M Rosenbluth walks of n steps: arrays of log W (-inf if trapped) and R^2."""
    logW = np.zeros(M); R2 = np.zeros(M)
    for m in range(M):
        x = y = 0; visited = {(0, 0)}; lw = 0.0
        for _ in range(n):
            free = [(x + dx, y + dy) for dx, dy in DIRS if (x + dx, y + dy) not in visited]
            if not free:
                lw = -np.inf; break
            lw += np.log(len(free))
            x, y = free[rng.integers(len(free))]; visited.add((x, y))
        logW[m] = lw; R2[m] = x * x + y * y
    return logW, R2


def weighted(logW, A):
    ok = np.isfinite(logW)
    w = np.exp(logW[ok] - logW[ok].max())
    return np.sum(w * A[ok]) / np.sum(w), np.sum(w) ** 2 / (len(logW) * np.sum(w * w))


def weighted_err(logW, A, nb=20):
    """Standard error of the weighted average from nb interleaved batches."""
    b = [weighted(logW[i::nb], A[i::nb])[0] for i in range(nb)]
    return np.std(b, ddof=1) / np.sqrt(nb)


def main(seed=2026):
    rng = np.random.default_rng(seed)
    c, sR2 = enumerate_saws(N_ENUM)
    print(f"Exact enumeration up to n = {N_ENUM} steps: c_12 = {c[12]}, <R^2>_12 = {sR2[12]/c[12]:.4f}")
    print(f"\n{'n':>3} {'c_n exact':>10} {'c_n Rosenbluth':>18} {'<R2> exact':>11} {'<R2> simple':>14} {'<R2> Rosenbluth':>19} {'success sim':>12} {'success exact':>13}")
    ns_small = [4, 6, 8, 10, 12]
    tab = []
    for n in ns_small:
        R2s, att = simple_sampling(n, 100000, rng)
        logW, R2r = rosenbluth(n, 100000, rng)
        W = np.where(np.isfinite(logW), np.exp(logW), 0.0)
        cn, cn_e = W.mean(), W.std(ddof=1) / np.sqrt(len(W))
        r2w, _ = weighted(logW, R2r); r2e = weighted_err(logW, R2r)
        ex = sR2[n] / c[n]; ps = c[n] / (4 * 3 ** (n - 1))
        tab.append((n, ex, R2s.mean(), R2s.std(ddof=1) / np.sqrt(len(R2s)), r2w, len(R2s) / att, ps, r2e))
        print(f"{n:>3} {c[n]:>10d} {cn:>10.0f} +- {cn_e:<6.0f} {ex:>11.3f} {R2s.mean():>8.3f} +- {R2s.std(ddof=1)/np.sqrt(len(R2s)):<5.3f}"
              f" {r2w:>9.3f} +- {r2e:<6.3f} {len(R2s)/att:>9.4f} {ps:>13.4f}")
    # attrition of simple sampling for longer walks
    ns_att = [5, 10, 15, 20, 25, 30, 35, 40]
    succ = []
    for n in ns_att:
        _, att = simple_sampling(n, 300 if n <= 30 else 100, rng)
        succ.append((300 if n <= 30 else 100) / att)
    # Rosenbluth for long chains
    ns_long = [10, 25, 50, 100, 200]
    R2l, ess = [], []
    print(f"\n{'n':>4} {'<R^2> Rosenbluth':>17} {'effective sample fraction':>26}")
    for n in ns_long:
        logW, R2r = rosenbluth(n, 4000, rng)
        r2w, f = weighted(logW, R2r)
        R2l.append(r2w); ess.append(f)
        print(f"{n:>4} {r2w:>17.2f} {f:>26.4f}")
    print("\nWeight degeneracy: <R^2> for n = 100 from four independent batches of 1000 walks")
    batches = [weighted(*rosenbluth(100, 1000, rng)) for _ in range(4)]
    print("   " + "   ".join(f"{b[0]:7.1f} (eff. fraction {b[1]:.4f})" for b in batches))

    fig, ax = plt.subplots(1, 3, figsize=(9.8, 3.3))
    tab = np.array(tab)
    ax[0].semilogy(ns_att, succ, "o", ms=4, label="simple sampling")
    nn = np.arange(1, N_ENUM + 1)
    ax[0].semilogy(nn, c[1:] / (4 * 3.0 ** (nn - 1)), "k-", lw=1, label=r"exact $c_n/(4\cdot 3^{n-1})$")
    ax[0].set_xlabel("number of steps $n$"); ax[0].set_ylabel("success probability")
    ax[0].legend(frameon=False); ax[0].set_title("(a) attrition", loc="left")
    ax[1].plot(nn[3:], sR2[4:] / c[4:], "k-", lw=1, label="exact enumeration")
    ax[1].errorbar(tab[:, 0] - 0.12, tab[:, 2], tab[:, 3], fmt="o", ms=4, capsize=2, label="simple sampling")
    ax[1].errorbar(tab[:, 0] + 0.12, tab[:, 4], tab[:, 7], fmt="s", ms=4, capsize=2, label="Rosenbluth (weighted)")
    ax[1].set_xlabel("number of steps $n$"); ax[1].set_ylabel(r"$\langle R^2\rangle$")
    ax[1].legend(frameon=False); ax[1].set_title("(b) unbiased averages", loc="left")
    ax[2].loglog(ns_long, ess, "o-", ms=4)
    ax[2].set_xlabel("number of steps $n$"); ax[2].set_ylabel("effective sample fraction")
    ax[2].set_title("(c) weight degeneracy", loc="left"); log_ticks(ax[2], ns_long)
    fig.tight_layout(); save(fig, "toolbox_rosenbluth_growth")


if __name__ == "__main__":
    main()

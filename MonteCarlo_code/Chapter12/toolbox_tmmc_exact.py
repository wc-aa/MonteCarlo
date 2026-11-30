"""
Toolbox of Section 12.6.9: GC-TMMC reconstruction against exact enumeration.

Attractive lattice gas on a 4 x 4 periodic square lattice (J = 1, k_B T = 0.45 J, below
T_c = 0.5673 J, mu = -2J). Its 2^16 = 65 536 configurations are enumerated to obtain the exact
ln Pi(N). A single-site flip chain of 1.2 million attempts:
  uses the validation bias eta(N) = -ln Pi_exact(N) only in the acceptance of the trajectory (12.87);
  updates the collection matrix with the unbiased acceptance a0, Equations (12.81)-(12.82);
  reconstructs ln Pi_TMMC(N) through (12.83)-(12.85);
  reweights it and locates the coexistence chemical potential by equal basin weights (12.92),
    with the basins split at N = 8; the exact value is -2J by particle-hole symmetry.
A second reconstruction accumulates the biased acceptance in the matrix instead of a0, the error
warned against in Section 12.6.4. Draws Figure 12.13 (figures/fig_12_tmmc).
Usage: python toolbox_tmmc_exact.py
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


def neighbors(index, length):
    x, y = divmod(index, length)
    return ((x*length + (y+1)%length), (((x+1)%length)*length + y))


def exact_ln_pi(length, beta, mu, coupling):
    sites = length*length
    weights = np.zeros(sites+1, dtype=float)
    for bits in range(1 << sites):
        n = bits.bit_count()
        pairs = 0
        for i in range(sites):
            if (bits >> i) & 1:
                pairs += sum((bits >> j) & 1 for j in neighbors(i,length))
        energy = -coupling*pairs
        weights[n] += np.exp(-beta*(energy-mu*n))
    pi = weights/weights.sum()
    return np.log(pi)


def delta_energy(lattice, i, length, coupling):
    x,y=divmod(i,length)
    nn=(x*length+(y+1)%length, x*length+(y-1)%length,
        ((x+1)%length)*length+y, ((x-1)%length)*length+y)
    occupied=sum(lattice[j] for j in nn)
    return -coupling*occupied if lattice[i]==0 else coupling*occupied


def run_tmmc(length, beta, mu, coupling, bias, attempts=1_200_000, seed=12, wrong=False):
    rng=np.random.default_rng(seed); sites=length*length
    lattice=np.zeros(sites,dtype=np.int8); n=0
    c=np.zeros((sites+1,sites+1),dtype=float); visits=np.zeros(sites+1,dtype=int)
    for _ in range(attempts):
        i=int(rng.integers(sites)); dn=1 if lattice[i]==0 else -1
        de=delta_energy(lattice,i,length,coupling); nnew=n+dn
        r0=np.exp(-beta*(de-mu*dn)); a0=min(1.0,r0)
        ab=min(1.0,r0*np.exp(bias[nnew]-bias[n]))
        a=ab if wrong else a0                     # wrong=True: biased acceptance in C (Section 12.6.4)
        c[n,nnew]+=a; c[n,n]+=1.0-a
        if rng.random()<ab:
            lattice[i]=1-lattice[i]; n=nnew
        visits[n]+=1
    return c,visits


def reconstruct(c):
    rows=c.sum(axis=1); t=np.divide(c,rows[:,None],out=np.zeros_like(c),where=rows[:,None]>0)
    lnpi=np.zeros(len(rows),dtype=float)
    for n in range(len(rows)-1):
        if t[n,n+1]<=0 or t[n+1,n]<=0:
            raise RuntimeError(f"Neighboring transition without statistics at {n}")
        lnpi[n+1]=lnpi[n]+np.log(t[n,n+1]/t[n+1,n])
    lnpi-=np.logaddexp.reduce(lnpi)
    return lnpi


def reweight(lnpi,beta,delta_mu):
    n=np.arange(len(lnpi)); out=lnpi+beta*delta_mu*n
    return out-np.logaddexp.reduce(out)


def basin_difference(lnpi,split):
    pi=np.exp(lnpi); return pi[:split+1].sum()-pi[split+1:].sum()


def coexistence_mu(lnpi,beta,mu0,split):
    lo,hi=mu0-0.8,mu0+0.8
    for _ in range(70):
        mid=0.5*(lo+hi)
        d=basin_difference(reweight(lnpi,beta,mid-mu0),split)
        if d>0: lo=mid
        else: hi=mid
    return 0.5*(lo+hi)


def main():
    length, coupling, temperature, mu = 4, 1.0, 0.45, -2.0
    beta = 1.0 / temperature
    exact = exact_ln_pi(length, beta, mu, coupling)
    bias = -exact
    c, visits = run_tmmc(length, beta, mu, coupling, bias)
    estimate = reconstruct(c)
    err = np.max(np.abs((exact - exact.max()) - (estimate - estimate.max())))
    print(f"Exact enumeration of 2^16 = {2 ** 16} configurations; ln Pi spans {exact.max() - exact.min():.2f} units")
    print(f"Visits per macrostate: min {visits.min()}, max {visits.max()} (flat within a factor {visits.max() / visits.min():.2f})")
    print(f"Largest error of the reconstructed ln Pi(N): {err:.4f}")
    mu_coex = coexistence_mu(estimate, beta, mu, split=8)
    print(f"Coexistence chemical potential by equal weights: {mu_coex:.5f} (exact -2)")
    pi = np.exp(estimate)
    print(f"Basin weights at mu = -2: N <= 8: {pi[:9].sum():.4f}, N > 8: {pi[9:].sum():.4f}")
    barrier = np.log(np.exp(exact).max() / np.exp(exact[8]))
    print(f"Barrier between the basins, beta Delta F = ln[Pi(peak)/Pi(8)] = {barrier:.3f} (exact)")
    cw, _ = run_tmmc(length, beta, mu, coupling, bias, wrong=True)
    est_w = reconstruct(cw)
    print(f"Biased acceptance accumulated in C: largest error of ln Pi(N) = "
          f"{np.max(np.abs((exact - exact.max()) - (est_w - est_w.max()))):.3f}; spread of its ln Pi = "
          f"{est_w.max() - est_w.min():.3f}")
    assert err < 0.10 and abs(mu_coex + 2.0) < 0.01

    S.apply()
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    n = np.arange(len(exact))
    a.plot(n, -(exact - exact.max()), color=S.BLACK, lw=1.8, label="exact enumeration")
    a.plot(n, -(estimate - estimate.max()), "o", color=S.BLUE, mec="black", mew=0.5, label=r"TMMC, $a_0$ in $C$")
    a.plot(n, -(est_w - est_w.max()), "s", mfc="none", mec=S.VERMILION, mew=1.6, label=r"TMMC, $a_b$ in $C$")
    a.set_xlabel(r"macrostate $N$"); a.set_ylabel(r"$\beta F(N) = -\ln \Pi(N)$ + const")
    a.set_title(r"(a) landscape at $\mu = -2J$, $k_BT = 0.45J$")
    a.legend(loc="upper center", fontsize=10)
    b.bar(n, visits / visits.sum(), color=S.SKY, edgecolor=S.BLUE, lw=0.8)
    b.axhline(1 / len(n), color=S.BLACK, ls="--", lw=1.4)
    b.set_xlabel(r"macrostate $N$"); b.set_ylabel("fraction of visits")
    b.set_title("(b) biased trajectory")
    fig.tight_layout()
    S.save(fig, "fig_12_tmmc")


if __name__ == "__main__":
    main()

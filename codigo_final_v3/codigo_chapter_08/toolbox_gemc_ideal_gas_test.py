"""Toolbox (Chapter 8): testing a GEMC engine on the ideal gas.

With the interactions switched off, the Gibbs-ensemble distribution of Equation (8.16) can be integrated
exactly: for N particles in a total volume V, the occupation N1 is uniform on 0..N and the volume fraction
V1/V is uniform on (0, 1). The script runs the transfer and volume moves of Section 8.2 with the routines of
gemc_toolbox.py, checks the invariants after every move, and compares three engines: the correct one, one
whose transfer omits the factor N1/(N2 + 1), and one that proposes in log(V1/V2) but uses the exponents of the
linear proposal.
"""
import math
import random
from statistics import fmean
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S
from gemc_toolbox import (TwoBoxState, accept_log_ratio, block_statistics, transfer_log_ratio,
                          volume_log_ratio_linear, volume_log_ratio_logit, volumes_from_logit)

N, V = 20, 100.0
MOVES = 4_000_000
DX = 0.8                                     # maximum step in x = log(V1/V2)


def run(engine, seed):
    rng = random.Random(seed)
    s = TwoBoxState(n1=N // 2, n2=N - N // 2, v1=V / 2, v2=V / 2)
    n1_series, v1_series = [], []
    for move in range(MOVES):
        if rng.random() < 0.5:                                   # transfer, donor chosen with probability 1/2
            if rng.random() < 0.5:
                src, dst = ('n1', 'v1'), ('n2', 'v2')
            else:
                src, dst = ('n2', 'v2'), ('n1', 'v1')
            ns, nd = getattr(s, src[0]), getattr(s, dst[0])
            vs, vd = getattr(s, src[1]), getattr(s, dst[1])
            if engine == 'no occupancy factor':
                log_r = -math.inf if ns == 0 else math.log(vd / vs)
            else:
                log_r = transfer_log_ratio(beta=1.0, delta_u=0.0, n_source=ns, n_destination=nd,
                                           v_source=vs, v_destination=vd)
            if accept_log_ratio(log_r, rng):
                d = {src[0]: ns - 1, dst[0]: nd + 1}
                s = TwoBoxState(**{**s.__dict__, **d})
        else:                                                    # volume move, symmetric in x = log(V1/V2)
            x_new = math.log(s.v1 / s.v2) + rng.uniform(-DX, DX)
            v1, v2 = volumes_from_logit(x_new, V)
            ratio = volume_log_ratio_linear if engine == 'wrong Jacobian' else volume_log_ratio_logit
            log_r = ratio(beta=1.0, delta_u=0.0, n1=s.n1, n2=s.n2, old_v1=s.v1, old_v2=s.v2, new_v1=v1, new_v2=v2)
            if accept_log_ratio(log_r, rng):
                s = TwoBoxState(n1=s.n1, n2=s.n2, v1=v1, v2=V - v1)
        s.validate(N, V, atol=1e-9)                              # invariants after every move
        if move % 50 == 0:
            n1_series.append(s.n1); v1_series.append(s.v1 / V)
    return np.array(n1_series), np.array(v1_series)


# reverse-move identities: log R(forward) + log R(reverse) = 0
f = transfer_log_ratio(beta=0.8, delta_u=1.7, n_source=25, n_destination=15, v_source=40.0, v_destination=60.0)
r = transfer_log_ratio(beta=0.8, delta_u=-1.7, n_source=16, n_destination=24, v_source=60.0, v_destination=40.0)
fv = volume_log_ratio_logit(beta=0.8, delta_u=2.3, n1=24, n2=16, old_v1=40.0, old_v2=60.0, new_v1=45.0, new_v2=55.0)
rv = volume_log_ratio_logit(beta=0.8, delta_u=-2.3, n1=24, n2=16, old_v1=45.0, old_v2=55.0, new_v1=40.0, new_v2=60.0)
print(f"transfer: log R forward + log R reverse = {f + r:.1e}")
print(f"volume (log V1/V2): log R forward + log R reverse = {fv + rv:.1e}")

S.apply()
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
k = np.arange(N + 1)
results = {}
for engine, color, seed in (('correct', S.BLUE, 1), ('no occupancy factor', S.VERMILION, 2), ('wrong Jacobian', S.GREEN, 3)):
    n1, v1 = run(engine, seed)
    results[engine] = (n1, v1)
    if engine != 'wrong Jacobian':
        h = np.bincount(n1, minlength=N + 1) / len(n1)
        nz = h > 0
        ax1.plot(k[nz], h[nz], 'o-', color=color, ms=5, lw=1.8, label=engine)
    if engine != 'no occupancy factor':
        ax2.hist(v1, bins=25, range=(0, 1), density=True, histtype='step', lw=2.2, color=color, label=engine)
ax1.axhline(1 / (N + 1), color=S.BLACK, ls='--', lw=1.4, label=r'exact, $1/(N+1)$')
pw = np.array([math.factorial(int(n)) * math.factorial(N - int(n)) for n in k], float)
ax1.plot(k, pw / pw.sum(), ':', color=S.VERMILION, lw=1.6, label=r'$\propto N_1!\,N_2!$')
ax1.set_yscale('log'); ax1.set_xlabel(r'$N_1$'); ax1.set_ylabel('probability')
ax1.set_title('(a) Occupation of box 1'); ax1.legend(fontsize=10, loc='center', bbox_to_anchor=(0.5, 0.56))
ax1.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
ax2.axhline(1.0, color=S.BLACK, ls='--', lw=1.4, label='exact, uniform')
ax2.set_yscale('log'); ax2.set_ylim(1e-3, 60)
ax2.set_xlabel(r'$V_1/V$'); ax2.set_ylabel('probability density')
ax2.set_title('(b) Volume fraction of box 1'); ax2.legend(fontsize=10, loc='upper center')
fig.tight_layout()
S.save(fig, 'toolbox_gemc_ideal_gas_test')

n1, v1 = results['correct']
print(f"correct engine: <N1> = {n1.mean():.3f} (exact {N / 2}), <V1/V> = {v1.mean():.4f} (exact 0.5)")
print(f"   max |P(N1) - 1/(N+1)| = {np.abs(np.bincount(n1, minlength=N + 1) / len(n1) - 1 / (N + 1)).max():.4f}")
print("   block analysis of <N1>:  block size   error")
for b in (1, 10, 100, 500, 2000, 4000):
    m, e, nb = block_statistics(list(map(float, n1)), b)
    print(f"                            {b:9d}   {e:.3f}  ({nb} blocks)")
bad = results['no occupancy factor'][0]
print(f"no occupancy factor: P(N1 = 0 or N) = {np.mean((bad == 0) | (bad == N)):.3f} (exact {2 / (N + 1):.3f})")
bad = results['wrong Jacobian'][1]
print(f"wrong Jacobian: P(V1/V < 0.02 or V1/V > 0.98) = {np.mean((bad < 0.02) | (bad > 0.98)):.3f} (exact 0.040)")

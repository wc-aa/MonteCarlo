"""Toolbox of Section 10.4.5: testing a KMC engine.

Gathers the tests listed in Section 10.4.4 for a direct (rejection-free) engine and a
null-event engine on controlled catalogs: exponential waiting times, channel frequencies,
invariance of the state sequence under a common rescaling of the rates, the two-state
solution of the master equation, detection of an absorbing state, and agreement of the
null-event scheme with the direct method. Draws Figures 10.3 and 10.5.
"""
import math
import random
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


def direct_step(rates, rng):
    """One rejection-free step: returns (index of the event, waiting time); (None, inf) if absorbing."""
    total = sum(rates)
    if total <= 0.0:
        return None, math.inf
    dt = -math.log(1.0 - rng.random()) / total          # 1 - u lies in (0, 1]
    target = rng.random() * total
    cumulative = 0.0
    for index, rate in enumerate(rates):
        cumulative += rate
        if target < cumulative:
            return index, dt
    return len(rates) - 1, dt


def null_attempt(rates, rng):
    """One attempt of the null-event scheme with bound k_max = max(rates): (event or None, dt, accepted)."""
    if not rates or max(rates) <= 0.0:
        return None, math.inf, False
    bound = max(rates)
    index = rng.randrange(len(rates))
    accepted = rng.random() < rates[index] / bound
    dt = -math.log(1.0 - rng.random()) / (len(rates) * bound)
    return (index if accepted else None), dt, accepted


def two_state_at(t_obs, k_ab, k_ba, rng):
    """State (0 = A, 1 = B) at time t_obs of one trajectory started in A."""
    state, t = 0, 0.0
    while True:
        _, dt = direct_step([k_ab if state == 0 else k_ba], rng)
        if t + dt > t_obs:
            return state
        t += dt
        state = 1 - state


def exact_p_b(t, k_ab, k_ba):
    return k_ab / (k_ab + k_ba) * (1.0 - math.exp(-(k_ab + k_ba) * t))


RATES = [0.02, 0.05, 0.20, 0.70, 2.00]


def main():
    rng = random.Random(20261017)
    R = sum(RATES)
    n = 100_000
    counts, waits = [0] * len(RATES), []
    for _ in range(n):
        e, dt = direct_step(RATES, rng)
        counts[e] += 1
        waits.append(dt)
    print(f"Catalog k = {RATES}, R = {R:.2f}; {n} direct steps")
    print("frequencies observed   ", [round(c / n, 4) for c in counts])
    print("frequencies k_i/R      ", [round(k / R, 4) for k in RATES])
    print(f"mean wait observed / 1/R: {np.mean(waits):.4f} / {1 / R:.4f}")
    print(f"survival at t = 1/R observed / exp(-1): {np.mean(np.array(waits) > 1 / R):.4f} / {math.exp(-1):.4f}")

    # rescaling all the rates by c leaves the sequence of events unchanged and divides the times by c
    r1, r2 = random.Random(7), random.Random(7)
    seq1 = [direct_step(RATES, r1) for _ in range(1000)]
    seq2 = [direct_step([10 * k for k in RATES], r2) for _ in range(1000)]
    same = all(a[0] == b[0] for a, b in zip(seq1, seq2))
    tr = sum(a[1] for a in seq1) / sum(b[1] for b in seq2)
    print(f"rates x 10: identical event sequence: {same}; ratio of elapsed times: {tr:.6f}")

    # two-state master equation
    k_ab, k_ba = 1.2, 0.4
    times = [0.25, 0.5, 1.0, 2.0, 4.0]
    print("two states (k_AB = 1.2, k_BA = 0.4), 20000 trajectories per time:")
    worst = 0.0
    for i, t in enumerate(times):
        r = random.Random(1000 + i)
        p = sum(two_state_at(t, k_ab, k_ba, r) for _ in range(20_000)) / 20_000
        worst = max(worst, abs(p - exact_p_b(t, k_ab, k_ba)))
        print(f"  t = {t:4.2f}: P_B observed {p:.4f}, exact {exact_p_b(t, k_ab, k_ba):.4f}")
    print(f"  largest deviation {worst:.4f} (one standard error is about {math.sqrt(0.25 / 20_000):.4f})")

    # absorbing state
    e, dt = direct_step([0.0, 0.0], rng)
    print(f"empty catalog: event {e}, waiting time {dt} (absorbing state detected)")

    # null events
    attempts, accepted, elapsed = 200_000, 0, 0.0
    ncount = [0] * len(RATES)
    for _ in range(attempts):
        e, dt, ok = null_attempt(RATES, rng)
        elapsed += dt
        if ok:
            accepted += 1
            ncount[e] += 1
    print(f"null events: acceptance {accepted / attempts:.4f} (theory R/(M k_max) = {R / (len(RATES) * max(RATES)):.4f}); "
          f"accepted events per unit time {accepted / elapsed:.4f} (R = {R:.2f})")
    print("null events: frequencies", [round(c / accepted, 4) for c in ncount])
    plot(waits)


def plot(waits):
    S.apply()
    R = sum(RATES)
    # Figure 10.3: survival of exponential waits and two-state ensemble
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 4.0))
    rate = 1.7
    rng = random.Random(321)
    w = np.array([direct_step([rate], rng)[1] for _ in range(30_000)])
    tt = np.linspace(0, 3, 31)
    a.plot(tt, np.exp(-rate * tt), "-", color=S.BLUE, label=r"$e^{-Rt}$")
    a.plot(tt, [(w > t).mean() for t in tt], "o", color=S.VERMILION, mec="black", mew=0.5, ms=6,
           label="30000 simulated waits")
    a.set_xlabel("time $t$")
    a.set_ylabel(r"survival $S(t)$")
    a.set_title(r"(a) $R = 1.7$")
    a.legend()
    k_ab, k_ba = 1.2, 0.4
    ts = np.linspace(0, 4, 21)
    emp = []
    for i, t in enumerate(ts):
        r = random.Random(2000 + i)
        emp.append(sum(two_state_at(t, k_ab, k_ba, r) for _ in range(5000)) / 5000)
    b.plot(ts, [exact_p_b(t, k_ab, k_ba) for t in ts], "-", color=S.BLUE, label="master equation")
    b.plot(ts, emp, "o", color=S.VERMILION, mec="black", mew=0.5, ms=6, label="5000 trajectories")
    for seed in range(5, 100):                       # first seed whose trajectory has at least four jumps
        traj_t, traj_s, state, t, r = [0.0], [0], 0, 0.0, random.Random(seed)
        while True:
            _, dt = direct_step([k_ab if state == 0 else k_ba], r)
            if t + dt > 4:
                break
            t += dt
            state = 1 - state
            traj_t.append(t)
            traj_s.append(state)
        traj_t.append(4.0)
        traj_s.append(state)
        if len(traj_t) >= 6:
            break
    b.step(traj_t, traj_s, where="post", color=S.GREY, lw=1.2, label="one trajectory")
    b.set_xlabel("time $t$")
    b.set_ylabel(r"$P_B(t)$")
    b.set_title(r"(b) $k_{AB} = 1.2$, $k_{BA} = 0.4$")
    b.legend(loc="center right")
    fig.tight_layout()
    S.save(fig, "fig_10_jump_process")
    # Figure 10.5: channel selection and exponential clock
    fig, (a, b) = plt.subplots(1, 2, figsize=(11.0, 3.8), gridspec_kw=dict(width_ratios=[1.3, 1]))
    left = 0.0
    cols = ["#CFE3F2", "#9CC6E6", "#56B4E9", "#2E86C1", "#0072B2"]
    for k, (r_, c) in enumerate(zip(RATES, cols)):
        a.barh(0, r_, left=left, color=c, ec="white", height=0.5)
        if r_ > 0.15:
            a.text(left + r_ / 2, 0.0, r"$k_%d$" % (k + 1), ha="center", va="center", color="white" if k > 2 else "black",
                   fontsize=14)
        left += r_
    u = 1.37
    a.axvline(u, color=S.VERMILION, lw=2.2)
    a.text(u + 0.04, -0.2, r"$u_e R$", color="white", ha="left", fontsize=14)
    a.set_xlim(0, R)
    a.set_yticks([])
    a.grid(False)
    a.set_xlabel(r"cumulative rate, interval $[0, R)$")
    a.set_title("(a)")
    h, e = np.histogram(waits, bins=50, range=(0, 2.5), density=True)
    c = 0.5 * (e[1:] + e[:-1])
    b.semilogy(c, R * np.exp(-R * c), "-", color=S.BLUE, label=r"$R\,e^{-Rt}$")
    b.semilogy(c, h, "o", ms=5, color=S.VERMILION, mec="black", mew=0.4, label="simulated waits")
    b.set_xlabel(r"waiting time $t$")
    b.set_ylabel("probability density")
    b.set_title("(b)")
    b.legend()
    fig.tight_layout()
    S.save(fig, "fig_10_selection_clock")


if __name__ == "__main__":
    main()

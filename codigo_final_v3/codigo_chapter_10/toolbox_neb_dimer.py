"""Toolbox of Section 10.8.3: NEB and dimer searches on the Mueller-Brown surface, and the rates
they feed into a KMC catalog.

The Mueller-Brown potential (two-dimensional, in its own energy units) has three minima and two
saddle points. A climbing-image NEB between two known minima finds the saddle that connects them;
dimer searches started near a single minimum, without a product, find the saddles that surround
it. Harmonic transition state theory (Vineyard) turns each saddle into a rate,
    k = (prod_i nu_i^min / prod_j nu_j^saddle) exp(-beta dE),   nu = sqrt(lambda)/(2 pi), unit mass,
where the products run over the positive Hessian eigenvalues. Draws Figure 10.11.
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S

A = np.array([-200.0, -100.0, -170.0, 15.0])
a = np.array([-1.0, -1.0, -6.5, 0.7])
b = np.array([0.0, 0.0, 11.0, 0.6])
c = np.array([-10.0, -10.0, -6.5, 0.7])
x0 = np.array([1.0, 0.0, -0.5, -1.0])
y0 = np.array([0.0, 0.5, 1.5, 1.0])


def energy(p):
    dx, dy = p[0] - x0, p[1] - y0
    return float(np.sum(A * np.exp(a * dx * dx + b * dx * dy + c * dy * dy)))


def gradient(p):
    dx, dy = p[0] - x0, p[1] - y0
    e = A * np.exp(a * dx * dx + b * dx * dy + c * dy * dy)
    return np.array([np.sum(e * (2 * a * dx + b * dy)), np.sum(e * (b * dx + 2 * c * dy))])


def hessian(p, h=1e-5):
    H = np.zeros((2, 2))
    for i in range(2):
        d = np.zeros(2)
        d[i] = h
        H[:, i] = (gradient(p + d) - gradient(p - d)) / (2 * h)
    return 0.5 * (H + H.T)


def minimize(p, step=1e-4, tol=1e-8, n=200_000):
    p = np.array(p, float)
    for _ in range(n):
        g = gradient(p)
        if np.linalg.norm(g) < tol:
            break
        p -= step * g
    return p


def newton_stationary(p, n=50):
    """Polishes a stationary point (minimum or saddle) with Newton steps."""
    p = np.array(p, float)
    for _ in range(n):
        p -= np.linalg.solve(hessian(p), gradient(p))
    return p


# ------------------------------------------------------------------ climbing-image NEB
def neb(pa, pb, n_images=15, k_spring=100.0, step=1e-4, n_iter=40_000, climb_after=20_000, max_move=0.002, smooth_until=10_000):
    path = np.linspace(pa, pb, n_images)
    climb = None
    for it in range(n_iter):
        E = np.array([energy(p) for p in path])
        if it == climb_after:
            climb = int(np.argmax(E[1:-1])) + 1
        new = path.copy()
        for i in range(1, n_images - 1):
            # energy-weighted tangent (Henkelman and Jonsson 2000)
            tp, tm = path[i + 1] - path[i], path[i] - path[i - 1]
            if E[i + 1] > E[i] > E[i - 1]:
                t = tp
            elif E[i + 1] < E[i] < E[i - 1]:
                t = tm
            else:
                dmax = max(abs(E[i + 1] - E[i]), abs(E[i - 1] - E[i]))
                dmin = min(abs(E[i + 1] - E[i]), abs(E[i - 1] - E[i]))
                t = tp * dmax + tm * dmin if E[i + 1] > E[i - 1] else tp * dmin + tm * dmax
            t = t / np.linalg.norm(t)                            # new array: tp and tm keep their lengths
            g = gradient(path[i])
            if i == climb:
                f = -g + 2 * np.dot(g, t) * t                     # climbing image: invert the parallel force
            else:
                f_perp = -g + np.dot(g, t) * t
                if it < smooth_until:                             # start as a plain elastic band, which keeps the chain smooth
                    f_spring = k_spring * (path[i + 1] - 2 * path[i] + path[i - 1])
                else:                                            # then nudge: only the parallel spring force remains
                    f_spring = k_spring * (np.linalg.norm(tp) - np.linalg.norm(tm)) * t
                f = f_perp + f_spring
            d = step * f
            nd = np.linalg.norm(d)
            new[i] = path[i] + (d if nd < max_move else d * max_move / nd)   # cap the displacement per iteration
        path = new
    return path, climb


# ------------------------------------------------------------------ dimer method
def dimer(p, direction, dR=1e-3, n_iter=20000, step=2e-4, n_rot=10):
    p = np.array(p, float)
    N = np.array(direction, float) / np.linalg.norm(direction)
    traj = [p.copy()]
    for _ in range(n_iter):
        for _ in range(n_rot):                                    # rotate N towards the lowest-curvature mode
            g1, g2 = gradient(p + dR * N), gradient(p - dR * N)
            f_rot = -(g1 - g2) + np.dot(g1 - g2, N) * N            # rotational force on the dimer
            if np.linalg.norm(f_rot) < 1e-6:
                break
            Th = f_rot / np.linalg.norm(f_rot)
            C = np.dot(g1 - g2, N) / (2 * dR)
            CT = np.dot(gradient(p + dR * Th) - gradient(p - dR * Th), Th) / (2 * dR)
            Cmix = np.dot(gradient(p + dR * Th) - gradient(p - dR * Th), N) / (2 * dR)
            phi = 0.5 * np.arctan2(2 * Cmix, C - CT)                # exact minimizer of the 2D quadratic model
            N1 = np.cos(phi) * N + np.sin(phi) * Th
            N2 = np.cos(phi + np.pi / 2) * N + np.sin(phi + np.pi / 2) * Th
            C1 = np.dot(gradient(p + dR * N1) - gradient(p - dR * N1), N1) / (2 * dR)
            C2 = np.dot(gradient(p + dR * N2) - gradient(p - dR * N2), N2) / (2 * dR)
            N = N1 if C1 < C2 else N2
        g = gradient(p)
        C = np.dot(gradient(p + dR * N) - gradient(p - dR * N), N) / (2 * dR)
        f = -g
        f_eff = f - 2 * np.dot(f, N) * N if C < 0 else -np.dot(f, N) * N   # climb along N, minimize across
        p = p + step * f_eff
        traj.append(p.copy())
        if np.linalg.norm(g) < 1e-3 and C < 0:
            return p, np.array(traj), True
    return p, np.array(traj), False


def htst_rate(pmin, psad, kT):
    lmin = np.linalg.eigvalsh(hessian(pmin))
    lsad = np.linalg.eigvalsh(hessian(psad))
    assert np.all(lmin > 0) and lsad[0] < 0 < lsad[1]
    nu = np.prod(np.sqrt(lmin)) / (2 * np.pi * np.sqrt(lsad[1]))
    return nu * np.exp(-(energy(psad) - energy(pmin)) / kT), nu


def main():
    MA = newton_stationary(minimize([-0.6, 1.4]))
    MB = newton_stationary(minimize([0.6, 0.0]))
    MC = newton_stationary(minimize([-0.05, 0.47]))
    print("Minima (Newton-polished):")
    for name, m in (("A", MA), ("B", MB), ("C", MC)):
        print(f"  {name}: ({m[0]:7.4f}, {m[1]:7.4f})  E = {energy(m):9.3f}")
    path, ci = neb(MA, MC)
    s1 = newton_stationary(path[ci])
    print(f"CI-NEB A -> C, 15 images: climbing image at ({path[ci][0]:.4f}, {path[ci][1]:.4f}), "
          f"E = {energy(path[ci]):.3f}; Newton-polished saddle ({s1[0]:.4f}, {s1[1]:.4f}), E = {energy(s1):.3f}; "
          f"Hessian eigenvalues {np.round(np.linalg.eigvalsh(hessian(s1)), 1)}")
    rng = np.random.default_rng(10)
    found = []
    print("Dimer searches from C (start = C + random displacement of 0.05, random initial orientation):")
    runs = []
    for k in range(6):
        start = MC + 0.05 * rng.standard_normal(2)
        p, traj, ok = dimer(start, rng.standard_normal(2))
        runs.append(traj)
        lam = np.linalg.eigvalsh(hessian(p))
        print(f"  run {k + 1}: {'saddle' if ok else 'NOT CONVERGED, last point'} ({p[0]:7.4f}, {p[1]:7.4f}), "
              f"E = {energy(p):8.3f}, eigenvalues {np.round(lam, 1)}, {len(traj) - 1} steps")
        if ok:
            found.append(p)
    other = [f for f in found if np.linalg.norm(f - s1) > 1e-2]
    s2 = newton_stationary(other[0]) if other else None
    kT = 10.0
    print(f"Harmonic TST rates out of C at kT = {kT:.0f} (Mueller-Brown units, unit mass):")
    rates = []
    for name, s in (("C -> A via the saddle found by NEB", s1), ("C -> B via the second saddle", s2)):
        if s is None:
            continue
        k, nu = htst_rate(MC, s, kT)
        rates.append(k)
        print(f"  {name}: dE = {energy(s) - energy(MC):6.2f}, prefactor {nu:.3f}, k = {k:.4e}")
    if len(rates) == 2:
        print(f"  branching ratio into B: {rates[1] / sum(rates):.4f}")
    plot(path, ci, runs, MA, MB, MC, s1, s2)


def plot(path, ci, runs, MA, MB, MC, s1, s2):
    S.apply()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))
    X, Y = np.meshgrid(np.linspace(-1.5, 1.2, 300), np.linspace(-0.4, 2.0, 300))
    Z = np.vectorize(lambda x, y: energy((x, y)))(X, Y)
    cs = ax1.contourf(X, Y, np.minimum(Z, 50), levels=np.linspace(-150, 50, 21), cmap="Blues_r")
    ax1.contour(X, Y, np.minimum(Z, 50), levels=np.linspace(-150, 50, 21), colors="white", linewidths=0.4)
    for traj in runs:
        ax1.plot(traj[:, 0], traj[:, 1], "-", color=S.ORANGE, lw=1.6)
    ax1.plot(path[:, 0], path[:, 1], "o-", color=S.VERMILION, mec="black", mew=0.5, ms=5, lw=1.4, label="CI-NEB images")
    ax1.plot([], [], "-", color=S.ORANGE, lw=1.6, label="dimer trajectories")
    for m, lab in ((MA, "A"), (MB, "B"), (MC, "C")):
        ax1.plot(*m, "o", color="white", mec="black", ms=7)
        ax1.text(m[0] + 0.06, m[1] + 0.06, lab, fontsize=14, color="white", fontweight="bold")
    for s in (s1, s2):
        if s is not None:
            ax1.plot(*s, "X", color=S.VERMILION if s is s1 else S.ORANGE, mec="black", ms=11)
    ax1.set_xlabel("$x$")
    ax1.set_ylabel("$y$")
    ax1.grid(False)
    ax1.set_title("(a)")
    ax1.legend(loc="upper right", fontsize=10)
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    fine = np.linspace(0, 1, 400)
    pts = np.array([np.interp(fine * seg[-1], seg, path[:, k]) for k in range(2)]).T
    ax2.plot(fine * seg[-1], [energy(p) for p in pts], "-", color=S.BLUE, label="along the converged band")
    ax2.plot(seg, [energy(p) for p in path], "o", color=S.VERMILION, mec="black", mew=0.5, ms=6, label="images")
    ax2.plot(seg[ci], energy(path[ci]), "X", color=S.VERMILION, mec="black", ms=12, label="climbing image")
    ax2.set_xlabel("arc length along the path, A → C")
    ax2.set_ylabel("energy")
    ax2.set_title("(b)")
    ax2.legend(loc="lower right")
    fig.tight_layout()
    S.save(fig, "fig_10_neb_dimer")


if __name__ == "__main__":
    main()

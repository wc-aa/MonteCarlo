"""
Toolbox of Section 12.8.10: how much the samples are really worth.

An autoregressive series x_t = phi x_(t-1) + noise with phi = 0.94 and 240 000 records has a known
integrated autocorrelation time, tau_int = (1 + phi)/[2(1 - phi)] = 16.17 in the convention of
Equation (12.103). The script compares the naive standard error, which treats every record as
independent, with block averages for block sizes from 1 to 2048 and with the value predicted by
Equation (12.104), M_eff = M/(2 tau_int). Draws Figure 12.17 (figures/fig_12_blocks).
Usage: python toolbox_block_errors.py
"""
import numpy as np
import matplotlib.pyplot as plt
import mcbook_style as S


def ar1(phi, size, seed=1):
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=size)
    x = np.empty(size)
    x[0] = noise[0] / np.sqrt(1 - phi ** 2)
    for i in range(1, size):
        x[i] = phi * x[i - 1] + noise[i]
    return x


def block_sem(x, block):
    nb = len(x) // block
    means = x[:nb * block].reshape(nb, block).mean(axis=1)
    return means.std(ddof=1) / np.sqrt(nb), nb


def main():
    phi, size = 0.94, 240_000
    x = ar1(phi, size, seed=128)
    naive = x.std(ddof=1) / np.sqrt(size)
    tau = (1 + phi) / (2 * (1 - phi))
    theory = x.std(ddof=1) * np.sqrt(2 * tau / size)
    sizes = 2 ** np.arange(12)
    sems = np.array([block_sem(x, int(b))[0] for b in sizes])
    print(f"tau_int = {tau:.3f}; M = {size}; M_eff = M/(2 tau_int) = {size / (2 * tau):.0f}")
    print(f"Naive standard error: {naive:.5f}; Equation (12.104): {theory:.5f} (ratio {theory / naive:.2f})")
    print("block size  blocks   standard error")
    for b, s in zip(sizes, sems):
        print(f"{b:9d}  {size // b:7d}   {s:.5f}")
    plateau = np.median(sems[-4:])
    print(f"Plateau (median of the four largest blocks): {plateau:.5f}, {plateau / theory:.2f} times the prediction")

    S.apply()
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.semilogx(sizes, sems, "o-", color=S.BLUE, mec="black", mew=0.5, lw=2.0, label="block estimate", base=2)
    ax.axhline(theory, color=S.GREEN, ls="--", lw=1.8, label=r"$\sigma\sqrt{2\tau_{\mathrm{int}}/M}$, Eq. (12.104)")
    ax.axhline(naive, color=S.VERMILION, ls=":", lw=2.0, label="naive (independent records)")
    ax.set_xlabel("block size (records)")
    ax.set_ylabel("standard error of the mean")
    ax.set_ylim(0, 1.25 * max(sems.max(), theory))
    ax.legend(loc="center right")
    fig.tight_layout()
    S.save(fig, "fig_12_blocks")


if __name__ == "__main__":
    main()

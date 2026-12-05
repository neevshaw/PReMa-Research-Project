"""Monte Carlo computation of eigenfunction correlators and decay rates for the 1D Anderson model."""

import os
# Single-threaded BLAS (must be set before importing numpy); we parallelize over samples instead.
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import csv
import math
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.linalg import eigh_tridiagonal
from concurrent.futures import ProcessPoolExecutor
from numpy.random import default_rng, SeedSequence

OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")

K_SAMPLES = 6000               # Monte-Carlo samples per configuration (Table 1)
N_LIST = [10, 50, 100, 150, 200, 300, 500, 1000]              # Table 1/2, Fig 2
FIG_NS = [200, 1000]           # system sizes compared in Table 3 / Fig 3 / Fig 4
S2_MAIN = [("1/12", 1/12), ("1/4", 1/4)]                       # Table 2 / Fig 2
S2_SWEEP = [("1/12", 1/12), ("1/10", 1/10), ("1/8", 1/8),
            ("1/6", 1/6), ("1/4", 1/4)]                        # Table 3 / Fig 4
DISTS = ["Bernoulli", "Uniform"]
BASE_SEED = 20260718
N_WORKERS = max(1, min(20, (os.cpu_count() or 2) - 2))


def _draw_diag(dist, sigma, size, rng):
    """One realization of the on-site potential V_omega(-N..N)."""
    if dist == "Bernoulli":
        return rng.choice((-sigma, sigma), size=size)
    # Uniform on [-sqrt(3) sigma, sqrt(3) sigma]  (variance sigma^2)
    b = math.sqrt(3.0) * sigma
    return rng.uniform(-b, b, size=size)


def _block_worker(task):
    """Sum Q_{omega,N}(k), k = 1..N, over one block of samples."""
    key, dist, sigma, N, block_K, seed = task
    rng = default_rng(seed)
    size = 2 * N + 1
    center = N
    off = np.ones(size - 1, dtype=np.float64)
    acc = np.zeros(N, dtype=np.float64)          # acc[k-1] = sum_s Q(k)
    for _ in range(block_K):
        diag = _draw_diag(dist, sigma, size, rng)
        # columns of vecs are the orthonormal eigenfunctions psi_j
        _, vecs = eigh_tridiagonal(diag, off, check_finite=False)
        absv = np.abs(vecs)
        psi0 = absv[center, :]                    # |psi_j(0)|  over eigenfns j
        # Q(k) = sum_j |psi_j(0)| |psi_j(k)|,  positions k=1..N -> rows N+1..2N
        acc += absv[center + 1:, :] @ psi0
    return key, block_K, acc


def _split_counts(K, n):
    counts = [K // n] * n
    for i in range(K % n):
        counts[i] += 1
    return [c for c in counts if c > 0]


def build_tasks(configs, seed_seq):
    """Split each (key, dist, sigma, N, K) config into seeded sample blocks."""
    tasks = []
    for (key, dist, sigma, N, K) in configs:
        counts = _split_counts(K, N_WORKERS)
        child = seed_seq.spawn(len(counts))
        for c, s in zip(counts, child):
            tasks.append((key, dist, sigma, N, c, s))
    return tasks


def run_configs(configs, executor, seed_seq):
    """Run every configuration; return {key: q~_{N,K} array (len N)}."""
    tasks = build_tasks(configs, seed_seq)
    sums, tot = {}, {}
    for key, block_K, acc in executor.map(_block_worker, tasks, chunksize=1):
        if key not in sums:
            sums[key] = np.zeros_like(acc)
            tot[key] = 0
        sums[key] += acc
        tot[key] += block_K
    return {key: sums[key] / tot[key] for key in sums}


def local_decay_rate(q):
    """gamma_N(k) = -(1/k) log q~(k),  k = 1..N   (input q[k-1] = q~(k))."""
    k = np.arange(1, len(q) + 1)
    return -np.log(q) / k


def finite_volume_decay_rate(q):
    """gamma_N = min_{1<=k<=N} gamma_N(k); returns (gamma_N, k_star)."""
    g = local_decay_rate(q)
    kstar = int(np.argmin(g)) + 1
    return float(g[kstar - 1]), kstar


def error_bound(N, K, delta=0.05):
    """With probability >= 1 - delta,  max_k |q_N(k) - q~_{N,K}(k)| <= this."""
    return np.sqrt(np.log(2.0 * N / delta) / (2.0 * K))


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print(f"  wrote {os.path.relpath(path, OUTDIR)}")


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    t0 = time.perf_counter()
    print(f"cores={os.cpu_count()}  workers={N_WORKERS}  K={K_SAMPLES}")

    configs = []
    q = {}   # (dist, s2label, N) -> q~ array
    seen = set()

    def add(dist, s2label, s2val, N):
        key = (dist, s2label, N)
        if key not in seen:
            seen.add(key)
            configs.append((key, dist, math.sqrt(s2val), N, K_SAMPLES))

    for dist in DISTS:
        for s2label, s2val in S2_MAIN:            # Table 2 / Fig 2
            for N in N_LIST:
                add(dist, s2label, s2val, N)
        for s2label, s2val in S2_SWEEP:           # Table 3 / Fig 3 / Fig 4
            for N in FIG_NS:
                add(dist, s2label, s2val, N)

    ss_main = SeedSequence(BASE_SEED)

    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        print(f"solving {len(configs)} configurations ...")
        q = run_configs(configs, ex, ss_main)
        print(f"  correlators done  ({time.perf_counter()-t0:.1f}s)")

    gamma = {key: finite_volume_decay_rate(arr)[0] for key, arr in q.items()}
    kstar = {key: finite_volume_decay_rate(arr)[1] for key, arr in q.items()}

    # Table 1
    print("\n=== Table 1: sample sizes and errors ===")
    t1_rows = []
    for N in N_LIST:
        err = math.sqrt(math.log(N) / K_SAMPLES)
        t1_rows.append([N, K_SAMPLES, f"{err:.4f}"])
        print(f"  N={N:<4d} K={K_SAMPLES}  sqrt(logN/K)={err:.4f}")
    write_csv(os.path.join(OUTDIR, "table1_sample_sizes.csv"),
              ["N", "K", "sqrt(log N / K)"], t1_rows)

    # Table 2
    print("\n=== Table 2: finite-volume decay rate gamma_N ===")
    t2_rows = []
    for s2label, _ in S2_MAIN:
        for dist in DISTS:
            row = [dist, s2label]
            for N in N_LIST:
                row.append(f"{gamma[(dist, s2label, N)]:.4f}")
            t2_rows.append(row)
            print(f"  {dist:<10} sigma^2={s2label:<5} "
                  + "  ".join(f"N={N}:{gamma[(dist,s2label,N)]:.4f}"
                              for N in N_LIST))
    write_csv(os.path.join(OUTDIR, "table2_gamma_N.csv"),
              ["mu", "sigma^2"] + [f"N={N}" for N in N_LIST], t2_rows)

    # Table 3
    print("\n=== Table 3: finite-volume decay rate gamma_N vs variance ===")
    t3_rows = []
    for dist in DISTS:
        for N in FIG_NS:
            row = [dist, N]
            for s2label, _ in S2_SWEEP:
                row.append(f"{gamma[(dist, s2label, N)]:.4f}")
            t3_rows.append(row)
            print(f"  {dist:<10} N={N:<5} "
                  + "  ".join(f"{lab}:{gamma[(dist,lab,N)]:.4f}"
                              for lab, _ in S2_SWEEP))
    write_csv(os.path.join(OUTDIR, "table3_gamma_vs_variance.csv"),
              ["mu", "N"] + [f"sigma^2={lab}" for lab, _ in S2_SWEEP], t3_rows)

    # Figure 1
    delta = 0.05
    FIG1_N = 200
    K_grid = np.unique(np.round(np.logspace(1, 4, 200)).astype(int))  # 10..1e4
    K_table = [10, 50, 100, 500, 1000, 2000, 4000, 6000, 8000, 10000]
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    f1_rows = []
    ax.plot(K_grid, error_bound(FIG1_N, K_grid, delta), "-", color="C0",
            lw=1.8, label=f"N = {FIG1_N}")
    for K in K_table:
        f1_rows.append([FIG1_N, K, delta, f"{error_bound(FIG1_N, K, delta):.6e}"])
    ax.set_xlabel("number of Monte-Carlo samples $K$")
    ax.set_ylabel(r"$\sqrt{\log(2N/\delta)\,/\,2K}$")
    ax.set_title(rf"Figure 1. Monte-Carlo error bound (eq. 3.2), "
                 rf"$N = {FIG1_N}$, $\delta = {delta}$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(title=None)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "figure1_error_bound.png"), dpi=200)
    plt.close(fig)
    write_csv(os.path.join(OUTDIR, "figure1_error_bound.csv"),
              ["N", "K", "delta", "bound_sqrt(log(2N/delta)/2K)"], f1_rows)

    distcol = {"Bernoulli": "C0", "Uniform": "C1"}
    _series = [(d, N) for d in DISTS for N in FIG_NS]
    _pal = ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7"]
    ocol = {s: _pal[i % len(_pal)] for i, s in enumerate(_series)}

    # Figure 2
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    f2_rows = []
    fig2_Ns = [N for N in N_LIST if N <= 200]
    for ax, (s2label, _) in zip(axes, S2_MAIN):
        for dist in DISTS:
            ys = [gamma[(dist, s2label, N)] for N in fig2_Ns]
            ax.plot(fig2_Ns, ys, "o-", color=distcol[dist], ms=5, lw=1.0,
                    label=dist)
            for N, y in zip(fig2_Ns, ys):
                f2_rows.append([s2label, dist, N, f"{y:.6f}"])
        ax.set_title(rf"$\sigma^2 = {s2label}$")
        ax.set_xlabel("$N$")
        ax.grid(True, alpha=0.3)
        ax.legend()
    axes[0].set_ylabel(r"$\gamma_N$")
    fig.suptitle(r"Figure 2. Finite-volume decay rate $\gamma_N$")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "figure2_gamma_vs_N.png"), dpi=200)
    plt.close(fig)
    write_csv(os.path.join(OUTDIR, "figure2_gamma_vs_N.csv"),
              ["sigma^2", "mu", "N", "gamma_N"], f2_rows)

    # Figure 3
    f3_rows = []
    for dist in DISTS:
        for N in FIG_NS:
            for s2label, _ in S2_SWEEP:
                gg = local_decay_rate(q[(dist, s2label, N)])
                for k, gv in enumerate(gg, start=1):
                    f3_rows.append([N, s2label, dist, k, f"{gv:.6f}"])

    # One figure per N
    for N in FIG_NS:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
        for ax, (s2label, _) in zip(axes, S2_MAIN):
            for dist in DISTS:
                g = local_decay_rate(q[(dist, s2label, N)])
                kk = np.arange(1, len(g) + 1)
                ax.plot(kk, g, color=distcol[dist], lw=1.0, label=dist)
            ax.set_title(rf"$\sigma^2 = {s2label}$")
            ax.set_xlabel("$k$")
            ax.grid(True, alpha=0.3)
            ax.legend()
        axes[0].set_ylabel(rf"$\gamma_{{{N}}}(k)$")
        fig.suptitle(rf"Figure 3. Local decay rate $\gamma_{{{N}}}(k)$  ($N={N}$)")
        fig.tight_layout()
        fig.savefig(os.path.join(OUTDIR, f"figure3_local_decay_rate_N{N}.png"),
                    dpi=200)
        plt.close(fig)

    # Overlay of N=200 and N=1000
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, (s2label, _) in zip(axes, S2_MAIN):
        for dist in DISTS:
            for N in FIG_NS:
                g = local_decay_rate(q[(dist, s2label, N)])
                kk = np.arange(1, len(g) + 1)
                ax.plot(kk, g, color=ocol[(dist, N)], lw=1.0,
                        label=f"{dist}, N={N}")
        ax.set_title(rf"$\sigma^2 = {s2label}$")
        ax.set_xlabel("$k$")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel(r"$\gamma_N(k)$")
    fig.suptitle(r"Figure 3 (overlay). Local decay rate: $N=200$ vs $N=1000$")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "figure3_local_decay_rate_overlay.png"),
                dpi=200)
    plt.close(fig)

    # Zoomed to min(FIG_NS) <= k <= max(FIG_NS)
    klo, khi = min(FIG_NS), max(FIG_NS)
    Nbig = max(FIG_NS)

    def _ywin(curves):
        vals = [g for kk, gg in curves for k, g in zip(kk, gg) if klo <= k <= khi]
        lo, hi = min(vals), max(vals)
        pad = 0.06 * (hi - lo) if hi > lo else 0.1 * hi
        return lo - pad, hi + pad

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (s2label, _) in zip(axes, S2_MAIN):
        curves = []
        for dist in DISTS:
            g = local_decay_rate(q[(dist, s2label, Nbig)])
            kk = np.arange(1, len(g) + 1)
            ax.plot(kk, g, color=distcol[dist], lw=1.0, label=dist)
            curves.append((kk, g))
        ax.set_xlim(klo, khi)
        ax.set_ylim(*_ywin(curves))
        ax.set_title(rf"$\sigma^2 = {s2label}$")
        ax.set_xlabel("$k$")
        ax.grid(True, alpha=0.3)
        ax.legend()
    axes[0].set_ylabel(rf"$\gamma_{{{Nbig}}}(k)$")
    fig.suptitle(rf"Figure 3. Local decay rate $\gamma_{{{Nbig}}}(k)$ "
                 rf"($N={Nbig}$, ${klo}\leq k\leq{khi}$)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR,
                f"figure3_local_decay_rate_N{Nbig}_clip.png"), dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (s2label, _) in zip(axes, S2_MAIN):
        curves = []
        for dist in DISTS:
            for N in FIG_NS:
                g = local_decay_rate(q[(dist, s2label, N)])
                kk = np.arange(1, len(g) + 1)
                ax.plot(kk, g, color=ocol[(dist, N)], lw=1.0,
                        label=f"{dist}, N={N}")
                if N == Nbig:
                    curves.append((kk, g))
        ax.set_xlim(klo, khi)
        ax.set_ylim(*_ywin(curves))
        ax.set_title(rf"$\sigma^2 = {s2label}$")
        ax.set_xlabel("$k$")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_ylabel(r"$\gamma_N(k)$")
    fig.suptitle(rf"Figure 3 (overlay). $N={min(FIG_NS)}$ vs $N={Nbig}$ "
                 rf"(${klo}\leq k\leq{khi}$)")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR,
                "figure3_local_decay_rate_overlay_clip.png"), dpi=200)
    plt.close(fig)

    write_csv(os.path.join(OUTDIR, "figure3_local_decay_rate.csv"),
              ["N", "sigma^2", "mu", "k", "gamma_N(k)"], f3_rows)

    # Figure 4
    f4_rows = []
    for dist in DISTS:
        for N in FIG_NS:
            for lab, v in S2_SWEEP:
                f4_rows.append([N, dist, lab, f"{v:.6f}",
                                f"{gamma[(dist, lab, N)]:.6f}"])

    # One figure per N
    for N in FIG_NS:
        fig, ax = plt.subplots(figsize=(6.4, 4.8))
        for dist in DISTS:
            xs = [v for _, v in S2_SWEEP]
            ys = [gamma[(dist, lab, N)] for lab, _ in S2_SWEEP]
            ax.plot(xs, ys, "o-", ms=7, color=distcol[dist], label=dist)
        ax.set_xlabel(r"$\sigma^2$")
        ax.set_ylabel(rf"$\gamma_{{{N}}}$")
        ax.set_title(rf"Figure 4. Finite-volume decay rate vs variance ($N={N}$)")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(OUTDIR, f"figure4_gamma_vs_variance_N{N}.png"),
                    dpi=200)
        plt.close(fig)

    # Overlay of N=200 and N=1000
    fig, ax = plt.subplots(figsize=(6.8, 5.0))
    for dist in DISTS:
        for N in FIG_NS:
            xs = [v for _, v in S2_SWEEP]
            ys = [gamma[(dist, lab, N)] for lab, _ in S2_SWEEP]
            ax.plot(xs, ys, "o-", ms=7, color=ocol[(dist, N)],
                    label=f"{dist}, N={N}")
    ax.set_xlabel(r"$\sigma^2$")
    ax.set_ylabel(r"$\gamma_N$")
    ax.set_title(r"Figure 4 (overlay). Decay rate vs variance: $N=200$ vs $N=1000$")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTDIR, "figure4_gamma_vs_variance_overlay.png"),
                dpi=200)
    plt.close(fig)
    write_csv(os.path.join(OUTDIR, "figure4_gamma_vs_variance.csv"),
              ["N", "mu", "sigma^2_label", "sigma^2", "gamma_N"], f4_rows)

    # Raw correlators q_N(k)
    corr_rows = []
    for dist in DISTS:
        for N in FIG_NS:
            for s2label, _ in S2_SWEEP:
                arr = q[(dist, s2label, N)]
                for k, val in enumerate(arr, start=1):
                    corr_rows.append([N, dist, s2label, k, f"{val:.6e}"])
    write_csv(os.path.join(OUTDIR, "correlator_q.csv"),
              ["N", "mu", "sigma^2", "k", "q_N(k)"], corr_rows)

    print(f"\nAll outputs in: {OUTDIR}")
    print(f"total time: {time.perf_counter()-t0:.1f}s")


if __name__ == "__main__":
    main()

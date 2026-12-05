# PReMa Research Project: Anderson Model Numerics

Code and results for the paper:

> A. B. Chen, E. Mei, N. Shaw, Y. M. Tang, S. Vargas Loaiza, and X. Wang, "Finite-volume eigenfunction correlators for the one-dimensional Anderson model: a numerical study," *Advances in Nonlinear Analysis* 15(1) (2026), 20250198. [doi:10.1515/anona-2025-0198](https://doi.org/10.1515/anona-2025-0198)

The research was done through PReMa (Program for Research in Mathematics) at Texas A&M University, mentored by Wencai Liu. The paper is included here as `10.1515_anona-2025-0198.pdf` (open access, CC BY 4.0).

## What it computes

For the one-dimensional Anderson model on [-N, N] (a random tridiagonal matrix with i.i.d. potential on the diagonal), the script estimates the eigenfunction correlator

    Q(k) = sum_j |psi_j(0)| |psi_j(k)|

by averaging over K random samples, then computes the local decay rate gamma_N(k) = -(1/k) log Q(k) and the finite-volume decay rate gamma_N = min over k of gamma_N(k). It does this for Bernoulli and uniform potentials at several variances and system sizes.

## Running it

Requires Python 3 with `numpy`, `scipy`, and `matplotlib`.

```bash
python anderson_numerics.py
```

The sample count, system sizes, variances, and random seed are set at the top of the script. Samples are split across CPU cores, and the results are written to `outputs/`.

## Outputs

| File | In the paper |
|---|---|
| `table1_sample_sizes.csv` | Table 1: sample sizes and Monte Carlo error |
| `figure1_error_bound.*` | Figure 1: Monte Carlo error bound vs. K |
| `table2_gamma_N.csv` | Table 2: gamma_N for N up to 1000 |
| `figure2_gamma_vs_N.*` | Figure 2: gamma_N vs. N |
| `figure3_local_decay_rate*` | Figure 3: local decay rate gamma_N(k) vs. k |
| `table3_gamma_vs_variance.csv` | Table 3: gamma_N vs. variance for N = 200 and 1000 |
| `figure4_gamma_vs_variance*` | Figure 4: gamma_N vs. variance |
| `correlator_q.csv` | Raw correlator values Q(k) |

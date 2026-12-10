# PReMa Research Project: Anderson Model Numerics

Code and results for the paper:

> A. B. Chen, E. Mei, N. Shaw, Y. M. Tang, S. Vargas Loaiza, and X. Wang, "Finite-volume eigenfunction correlators for the one-dimensional Anderson model: a numerical study," *Advances in Nonlinear Analysis* 15(1) (2026), 20250198. <a href="https://doi.org/10.1515/anona-2025-0198" target="_blank">doi:10.1515/anona-2025-0198</a>

The research was done through PReMa (Program for Research in Mathematics) at Texas A&M University, mentored by Wencai Liu. The paper is included here as `10.1515_anona-2025-0198.pdf` (open access, CC BY 4.0).

## What it computes

For the one-dimensional Anderson model on [-N, N] (a random tridiagonal matrix with i.i.d. potential on the diagonal), the script estimates the eigenfunction correlator

    Q(k) = sum_j |psi_j(0)| |psi_j(k)|

by averaging over K random samples, then computes the local decay rate gamma_N(k) = -(1/k) log Q(k) and the finite-volume decay rate gamma_N = min over k of gamma_N(k). It does this for Bernoulli and uniform potentials at several variances and system sizes. These results make up Tables 1-3 and Figures 1-4 of the paper.

# PReMa Research Project: Anderson Model Numerics

Code and results for the paper:

> A. B. Chen, E. Mei, N. Shaw, Y. M. Tang, S. Vargas Loaiza, and X. Wang, "Finite-volume eigenfunction correlators for the one-dimensional Anderson model: a numerical study," *Advances in Nonlinear Analysis* 15(1) (2026), 20250198. <a href="https://doi.org/10.1515/anona-2025-0198" target="_blank">doi:10.1515/anona-2025-0198</a>

The research was done through PReMa (Program for Research in Mathematics) at Texas A&M University, mentored by Wencai Liu. The paper is included here as `10.1515_anona-2025-0198.pdf`.

## Background

For the one-dimensional discrete Anderson model, we numerically study the finite-volume eigenfunction correlator of the Dirichlet restriction to [-N, N], which dominates the site-to-site transition amplitude uniformly in time:

    Q(k) = sum_j |psi_j(0)| |psi_j(k)|

## Methods

- We approximate the expectation of Q(k) using Monte Carlo sampling, and prove a concentration estimate, uniform in k, for this approximation.
- For each sample, we generate an independent realization of the random potential and compute the correlator Q(k) for 1 <= k <= N.
- We compare centered Bernoulli and continuous uniform single-site laws at matched variance sigma^2.

## Key findings

- The Bernoulli and uniform distributions exhibit closely parallel dependence on the variance sigma^2, although their decay rates are not identical at matched variance.
- The estimated finite-volume decay rate decreases with N over the tested range, showing a significant finite-size effect.
- The estimated rate at N = 200 increases monotonically, and approximately linearly, with sigma^2 over the range considered.

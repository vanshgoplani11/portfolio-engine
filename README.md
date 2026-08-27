# pytest cache directory #

This directory contains data from the pytest's cache plugin,
which provides the `--lf` and `--ff` options, as well as the `cache` fixture.

**Do not** commit this to version control.

See [the docs](https://docs.pytest.org/en/stable/how-to/cache.html) for more information.

# Cross-Asset Portfolio Optimization & Risk Parity Engine

A production-grade quantitative portfolio management system implementing Hierarchical Risk Parity (HRP), Equal Risk Contribution (ERC) via Sequential Least Squares Programming (SLSQP), and risk contribution metrics.

## Key Modules

- **Hierarchical Risk Parity (HRP):** Solves the ill-conditioned covariance matrix problem via single-linkage clustering, quasi-diagonalization, and recursive bisection without matrix inversion.
- **Equal Risk Contribution (ERC):** Constrained non-linear optimization allocating capital such that each asset contributes equally to total portfolio volatility.
- **Risk Analytics & Decomposition:** Marginal Risk Contribution (MRC), Absolute Risk Contribution (ARC), and Diversification Ratio (DR) metrics.

## Core Mathematical Formulation

### Hierarchical Clustering Distance Metric
$$D(i, j) = \sqrt{\frac{1}{2}(1 - \rho_{i, j})}$$

### Equal Risk Contribution Objective
$$\min_{\mathbf{w}} \sum_{i=1}^{N} \left( w_i \frac{(\mathbf{\Sigma}\mathbf{w})_i}{\sigma_p} - \frac{\sigma_p}{N} \right)^2 \quad \text{s.t.} \quad \sum w_i = 1, \, w_i \ge 0$$

## Project Architecture

```text
portfolio-engine/
│
├── src/
│   ├── __init__.py
│   ├── hrp.py             # Hierarchical Risk Parity & Linkage Clustering
│   ├── optimization.py    # Equal Risk Contribution (ERC) via SLSQP
│   └── metrics.py         # Portfolio Risk Decomposition & Diversification Ratio
│
└── tests/
    ├── __init__.py
    ├── test_erc.py        # Equal risk contribution solver verification
    └── test_hrp.py        # Dendrogram structure & weight sum verification
# Monte Carlo Value-at-Risk via Covariance Eigen-Decomposition

A from-scratch implementation of Monte Carlo VaR for a multi-asset portfolio, built by simulating correlated return scenarios directly from a historical covariance matrix — no external Monte Carlo or risk libraries used for the core simulation step.

## What this does

Given historical daily returns for a set of stocks, this notebook:

1. Estimates the sample covariance matrix, $\Sigma$, from historical returns
2. Eigen-decomposes it: $\Sigma = E\Lambda E^\top$
3. Builds a linear transform $T = E\Lambda^{1/2}E^\top$ such that $TT^\top = \Sigma$
4. Applies $T$ to independent standard normal draws to generate thousands of jointly-correlated return scenarios: $y = Tz$
5. Reads Value-at-Risk directly off the simulated distribution as an empirical quantile
6. Validates the whole pipeline by checking that the simulated data's covariance matrix matches the original $\Sigma$

## Assets used

Amazon (AMZN), Visa (V), Merck (MRK), Chevron (CVX) — daily closing prices, ~5 years of history, pulled via `yfinance`.

## Why this approach

The standard closed-form VaR method (portfolio variance $= x^\top\Sigma x$, then apply a normal-distribution multiplier like $2.33\sigma$ for 99% VaR) only ever gives you a single number derived from an assumed distribution shape. Simulating the full distribution instead means:

- VaR at any confidence level is just a quantile — no distributional assumption needed at the read-out step
- The same machinery extends naturally to non-normal marginals (fat tails, skew) via a copula construction, by swapping out what happens *after* the correlated-normal step
- Tail behavior is directly inspectable, not just inferred from a single sigma multiple

## Requirements

```
pandas
numpy
yfinance
matplotlib
seaborn
```

Install with:

```bash
pip install -r requirements.txt
```

## Usage

Run the notebook top to bottom. It will:
- Download price data via `yfinance` (requires internet access)
- Compute returns and the covariance matrix
- Run the eigen-decomposition and simulate 10,000 correlated scenarios
- Plot simulated return distributions with 1% VaR marked for each asset
- Validate simulated vs. historical covariance

## Limitations

- Simulated marginals are normal by construction, since they're linear transforms of normal draws — this captures linear correlation but not fat tails or skew
- The covariance matrix is estimated with equal weighting across the full sample window, not time-varying or GARCH-conditioned
- This is a teaching/from-scratch implementation, not intended as production risk infrastructure

## Possible extensions

Replace the normal marginals with fat-tailed ones via a Gaussian copula: map each simulated normal column through $\Phi(\cdot)$ to get uniforms, then through the inverse CDF of a fitted marginal (Student-$t$, GARCH-implied, empirical) — while keeping the same $T$ to handle the dependence structure between assets.

## References

Based on the variance/covariance and Monte Carlo VaR methodology taught in MIT OpenCourseWare's *Value at Risk (VaR) Models* lecture (Kenneth Abbott, Morgan Stanley).
"# monte-carlo-var" 

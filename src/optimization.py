import numpy as np
import pandas as pd
from scipy.optimize import minimize


class EqualRiskContribution:
    """
    Equal Risk Contribution (ERC) / Risk Parity optimization engine.
    Solves for portfolio weights where each asset contributes identically
    to total portfolio variance using constrained non-linear optimization.
    """

    def __init__(self, cov_matrix: pd.DataFrame):
        self.cov = cov_matrix.values
        self.asset_names = cov_matrix.columns
        self.num_assets = len(cov_matrix)

    def _portfolio_variance(self, weights: np.ndarray) -> float:
        """Calculates total portfolio variance w^T * Sigma * w."""
        return float(weights @ self.cov @ weights)

    def _marginal_risk_contribution(self, weights: np.ndarray) -> np.ndarray:
        """Calculates marginal risk contribution vector (Sigma * w) / sqrt(w^T * Sigma * w)."""
        port_vol = np.sqrt(self._portfolio_variance(weights))
        if port_vol == 0:
            return np.zeros(self.num_assets)
        return (self.cov @ weights) / port_vol

    def _risk_budget_objective(self, weights: np.ndarray) -> float:
        """
        Objective function: sum of squared differences between relative risk
        contributions and equal risk targets (1/N).
        """
        port_vol = np.sqrt(self._portfolio_variance(weights))
        if port_vol == 0:
            return 0.0
        
        # Risk contribution for asset i: w_i * MRC_i
        risk_contributions = weights * self._marginal_risk_contribution(weights)
        
        # Target risk contribution per asset (1/N of total volatility)
        target_risk = port_vol / self.num_assets
        
        # Minimize sum of squared errors between actual and target risk contributions
        return float(np.sum((risk_contributions - target_risk) ** 2))

    def solve(self) -> pd.Series:
        """
        Solves the ERC optimization problem using SLSQP.
        Returns normalized weight vector summing to 1.0.
        """
        # Initial guess: equal weighting (1/N)
        w0 = np.ones(self.num_assets) / self.num_assets
        
        # Constraints: sum of weights = 1
        constraints = ({'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0})
        
        # Bounds: long-only (0 <= w_i <= 1)
        bounds = tuple((0.0, 1.0) for _ in range(self.num_assets))

        res = minimize(
            self._risk_budget_objective,
            w0,
            method='SLSQP',
            bounds=bounds,
            constraints=constraints,
            options={'ftol': 1e-12, 'maxiter': 1000}
        )

        if not res.success:
            raise RuntimeError(f"ERC Optimization failed: {res.message}")

        return pd.Series(res.x, index=self.asset_names)
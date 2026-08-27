import numpy as np
import pandas as pd
from src.optimization import EqualRiskContribution
from src.metrics import compute_risk_contributions, compute_diversification_ratio


def test_erc_equal_risk_contributions():
    """Verify ERC optimization achieves equal relative risk contributions across all assets."""
    np.random.seed(101)
    assets = ["EQ1", "EQ2", "BONDS", "GOLD"]
    
    data = np.random.randn(500, 4)
    data[:, 2] *= 0.3  # Lower volatility for bonds
    cov = pd.DataFrame(np.cov(data, rowvar=False), index=assets, columns=assets)

    erc = EqualRiskContribution(cov)
    weights = erc.solve()

    # Verify basic weight constraints
    assert np.isclose(weights.sum(), 1.0)
    assert (weights >= 0).all()

    # Calculate risk contributions
    df_risk = compute_risk_contributions(weights, cov)
    target_rrc = 1.0 / len(assets)

    # Relative risk contributions should be equal to 1/N = 0.25
    np.testing.assert_allclose(df_risk["rel_risk_contribution"].values, target_rrc, atol=1e-3)


def test_diversification_ratio():
    """Verify Diversification Ratio > 1.0 for uncorrelated assets."""
    assets = ["X", "Y"]
    cov = pd.DataFrame([[1.0, 0.0], [0.0, 1.0]], index=assets, columns=assets)
    weights = pd.Series([0.5, 0.5], index=assets)

    dr = compute_diversification_ratio(weights, cov)
    assert dr > 1.0
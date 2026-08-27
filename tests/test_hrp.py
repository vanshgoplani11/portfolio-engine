import numpy as np
import pandas as pd
from src.hrp import HierarchicalRiskParity


def test_hrp_weight_properties():
    """Verify HRP weights sum to 1.0 and non-negativity."""
    np.random.seed(42)
    assets = ["AAPL", "MSFT", "GOOGL", "AMZN", "JPM"]
    
    # Generate random positive-definite covariance matrix
    data = np.random.randn(252, 5)
    cov = pd.DataFrame(np.cov(data, rowvar=False), index=assets, columns=assets)

    hrp = HierarchicalRiskParity(cov)
    weights = hrp.compute_weights()

    # Assert sum to 1 and all weights >= 0
    assert np.isclose(weights.sum(), 1.0)
    assert (weights >= 0).all()


def test_hrp_decorrelation_allocation():
    """Verify HRP assigns higher weights to uncorrelated/uncoupled assets."""
    assets = ["A", "B", "C"]
    
    # A and B are perfectly correlated; C is uncorrelated with low variance
    cov_data = np.array([
        [1.0, 0.99, 0.0],
        [0.99, 1.0, 0.0],
        [0.0, 0.0, 0.5]
    ])
    cov = pd.DataFrame(cov_data, index=assets, columns=assets)

    hrp = HierarchicalRiskParity(cov)
    weights = hrp.compute_weights()

    # Asset C (independent cluster) should receive significantly more budget than A or B alone
    assert weights["C"] > weights["A"]
    assert weights["C"] > weights["B"]
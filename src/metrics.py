import numpy as np
import pandas as pd


def compute_risk_contributions(weights: pd.Series, cov_matrix: pd.DataFrame) -> pd.DataFrame:
    """
    Computes absolute and relative risk contributions for a given weight vector.
    """
    w = weights.values
    cov = cov_matrix.values
    
    port_var = w @ cov @ w
    port_vol = np.sqrt(port_var)
    
    # Marginal Risk Contribution: (Sigma * w) / port_vol
    mrc = (cov @ w) / port_vol
    
    # Absolute Risk Contribution: w_i * MRC_i
    arc = w * mrc
    
    # Relative Risk Contribution: ARC_i / port_vol
    rrc = arc / port_vol

    return pd.DataFrame({
        "weight": weights,
        "marginal_risk": mrc,
        "abs_risk_contribution": arc,
        "rel_risk_contribution": rrc
    }, index=cov_matrix.columns)


def compute_diversification_ratio(weights: pd.Series, cov_matrix: pd.DataFrame) -> float:
    """
    Calculates the Diversification Ratio (DR) of the portfolio.
    DR = Weighted sum of individual asset volatilities / Total Portfolio Volatility.
    Higher DR (>1.0) indicates stronger diversification benefits from decorrelation.
    """
    w = weights.values
    cov = cov_matrix.values
    
    asset_vols = np.sqrt(np.diag(cov))
    weighted_vol = np.sum(w * asset_vols)
    port_vol = np.sqrt(w @ cov @ w)
    
    if port_vol == 0:
        return 1.0
        
    return float(weighted_vol / port_vol)
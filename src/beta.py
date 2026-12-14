"""Beta from return series, and unlevering / relevering."""
from __future__ import annotations

import numpy as np


def returns(prices: list[float]) -> np.ndarray:
    """Simple returns of a chronological price series."""
    p = np.asarray(prices, dtype=float)
    return p[1:] / p[:-1] - 1


def beta_cov(asset: np.ndarray, market: np.ndarray) -> float:
    """Beta = covariance(asset, market) / variance(market), both with the same denominator."""
    cov = np.cov(asset, market, ddof=0)[0, 1]
    return cov / np.var(market, ddof=0)


def beta_slope(asset: np.ndarray, market: np.ndarray) -> float:
    """Beta as the slope of the regression of asset returns on market returns (same result)."""
    return float(np.polyfit(market, asset, 1)[0])


def relever(unlevered_beta: float, debt_to_equity: float, tax_rate: float) -> float:
    """Hamada: BL = BU x (1 + (1 - t) x D/E), with a zero debt beta."""
    return unlevered_beta * (1 + (1 - tax_rate) * debt_to_equity)


def unlever(levered_beta: float, debt_to_equity: float, tax_rate: float) -> float:
    return levered_beta / (1 + (1 - tax_rate) * debt_to_equity)

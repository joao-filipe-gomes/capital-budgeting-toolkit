"""Investment appraisal metrics on a cash-flow vector [CF0, CF1, ..., CFn] (CF0 at t = 0)."""
from __future__ import annotations

from scipy.optimize import brentq


def npv(rate: float, cashflows: list[float]) -> float:
    """Net present value; the first flow is at t = 0 and is not discounted."""
    return sum(cf / (1 + rate) ** t for t, cf in enumerate(cashflows))


def irr(cashflows: list[float], low: float = -0.99, high: float = 10.0) -> float:
    """Internal rate of return (root of the NPV). Raises if the flows have no sign change."""
    if min(cashflows) >= 0 or max(cashflows) <= 0:
        raise ValueError("IRR needs at least one negative and one positive flow")
    return brentq(lambda r: npv(r, cashflows), low, high)


def discounted_payback(rate: float, cashflows: list[float]) -> float | None:
    """Years to recover the investment with discounted flows, with a linear fraction inside the year.

    Returns None when the project never pays back inside its life. The fraction is
    |cumulative PV of the previous year| / PV of the year in which the sum turns positive.
    """
    cumulative = 0.0
    for t, cf in enumerate(cashflows):
        pv = cf / (1 + rate) ** t
        previous = cumulative
        cumulative += pv
        if t > 0 and cumulative >= 0 > previous:
            return (t - 1) + abs(previous) / pv
    return None


def simple_payback(cashflows: list[float]) -> float | None:
    """Same as discounted_payback with a zero rate."""
    return discounted_payback(0.0, cashflows)


def profitability_index(rate: float, cashflows: list[float], capex: list[float]) -> float:
    """PI = 1 + NPV / PV(all capex), so PI > 1 exactly when NPV > 0.

    ``capex`` lists the investment outlays by year (initial and replacements). Some course sheets
    divide the PV of the net flows of years 1..n by the PV of all capex instead; with replacement
    outlays that ratio can fall below 1 while the NPV is positive, so it is not used here.
    """
    pv_capex = sum(c / (1 + rate) ** t for t, c in enumerate(capex))
    return 1 + npv(rate, cashflows) / pv_capex


def npv_profile(cashflows: list[float], rates: list[float]) -> list[float]:
    """NPV at each rate (for plotting; it crosses zero at the IRR)."""
    return [npv(r, cashflows) for r in rates]

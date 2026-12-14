"""Debt schedules, all-in cost of a loan, WACC and APV."""
from __future__ import annotations

from metrics import irr, npv


def loan_flows(principal: float, rate: float, repayments: list[float], tax_rate: float) -> dict:
    """Debt service of a loan drawn at t = 0.

    ``repayments[t-1]`` is the principal repaid at the end of year t (len = maturity). Interest is
    paid yearly on the opening balance and is tax deductible. ``cashflows`` is from the borrower's
    side: +principal at t0, then minus (interest + principal - tax shield).
    """
    if abs(sum(repayments) - principal) > 1e-6 * max(1.0, principal):
        raise ValueError("Repayments must add up to the principal")
    balance, interest, shield, flows = principal, [], [], [principal]
    for repaid in repayments:
        i = balance * rate
        interest.append(i)
        shield.append(i * tax_rate)
        flows.append(-(i + repaid - i * tax_rate))
        balance -= repaid
    return {"interest": interest, "tax_shield": shield, "cashflows": flows}


def constant_principal(principal: float, years: int) -> list[float]:
    """Equal principal instalments."""
    return [principal / years] * years


def all_in_cost(principal: float, rate: float, repayments: list[float], tax_rate: float) -> float:
    """After-tax IRR of the loan flows: the real cost of this debt to the company."""
    return irr(loan_flows(principal, rate, repayments, tax_rate)["cashflows"])


def wacc_from_all_in(cost_of_equity: float, equity_weight: float, all_in_after_tax: float) -> float:
    """WACC when the cost of debt is already after tax: re x E/V + all-in x D/V."""
    return cost_of_equity * equity_weight + all_in_after_tax * (1 - equity_weight)


def apv(npv_unlevered: float, tax_shields: list[float], debt_rate: float) -> float:
    """Adjusted present value = project NPV at the unlevered cost of capital + PV of the interest
    tax shields discounted at the cost of debt (``tax_shields[t-1]`` is received at the end of year t).
    """
    return npv_unlevered + npv(debt_rate, [0.0] + list(tax_shields))

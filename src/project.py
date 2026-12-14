"""Project cash-flow model: depreciation with replacements, income statement, working capital.

Conventions (as in the course case this was built from):
* Year 0 holds the initial investment; years 1..N hold operations.
* Prices, costs and wages grow with a constant average inflation, year t at (1 + inflation)^t.
* An asset is replaced when fully depreciated if ``replace`` is True and the replacement would
  still be bought before the end of the project; the replacement cost is inflated.
* Straight-line depreciation at the legal annual rate. Residual value of the fixed assets at the end
  of the project = net book value. Working capital invested along the way is recovered in year N.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Asset:
    name: str
    cost: float
    dep_rate: float          # annual straight-line rate, e.g. 0.125 -> 8-year life
    replace: bool = True


@dataclass
class Inputs:
    assets: list[Asset]
    years: int
    units_year1: float
    unit_growth: list[float]            # growth for year 2, 3, ...; the last value repeats
    price: float
    unit_cogs: float
    fse: float                          # external services, base-year value
    other_costs: float
    staff: float
    inflation: float
    vat: float = 0.23
    ss_employer: float = 0.2375
    ss_employee: float = 0.11
    irs_withholding: float = 0.18
    tax_rate: float = 0.21
    # working capital, in months
    receivables_months: float = 2.0
    inventory_months: float = 0.5
    payables_months: float = 1.5
    vat_payable_months: float = 1.0
    social_payable_months: float = 1.0
    extra: dict = field(default_factory=dict)


def _life(rate: float) -> int:
    return round(1 / rate)


def depreciation_plan(assets: list[Asset], years: int, inflation: float) -> dict:
    """Capex by year (t = 0..N), depreciation by year (t = 1..N) and net book value by year."""
    capex = [0.0] * (years + 1)
    dep = [0.0] * (years + 1)
    for a in assets:
        life, t0 = _life(a.dep_rate), 0
        while t0 < years:
            cost = a.cost * (1 + inflation) ** t0
            capex[t0] += cost
            for t in range(t0 + 1, min(t0 + life, years) + 1):
                dep[t] += cost * a.dep_rate
            if not a.replace:
                break
            t0 += life
    nbv, book = 0.0, [0.0] * (years + 1)
    for t in range(years + 1):
        nbv += capex[t] - dep[t]
        book[t] = nbv
    return {"capex": capex, "depreciation": dep, "net_book_value": book}


def build(inp: Inputs) -> dict:
    n, i = inp.years, inp.inflation
    plan = depreciation_plan(inp.assets, n, i)
    units = [inp.units_year1]
    for t in range(2, n + 1):
        g = inp.unit_growth[min(t - 2, len(inp.unit_growth) - 1)]
        units.append(units[-1] * (1 + g))

    rows = {k: [] for k in ("sales", "cogs", "fse", "other", "staff", "ss", "ebitda", "ebit", "tax",
                            "noplat", "ocf", "inventory", "receivables", "payables", "wc", "d_wc")}
    prev_inv, prev_wc = 0.0, 0.0
    for t in range(1, n + 1):
        f = (1 + i) ** t
        sales, cogs = inp.price * units[t - 1] * f, inp.unit_cogs * units[t - 1] * f
        fse, other, staff = inp.fse * f, inp.other_costs * f, inp.staff * f
        ss = staff * inp.ss_employer
        ebitda = sales - cogs - fse - other - staff - ss
        dep = plan["depreciation"][t]
        ebit = ebitda - dep
        tax = ebit * inp.tax_rate
        noplat = ebit - tax
        inv = cogs * inp.inventory_months / 12
        purchases = cogs + inv - prev_inv
        recv = sales * (1 + inp.vat) * inp.receivables_months / 12
        pay = (purchases + fse) * (1 + inp.vat) * inp.payables_months / 12
        vat_due = (sales * inp.vat - (fse + other + purchases) * inp.vat) / 12 * inp.vat_payable_months
        social = (ss + staff * inp.ss_employee + staff * inp.irs_withholding) / 12 * inp.social_payable_months
        wc = inv + recv - pay - vat_due - social
        for k, v in zip(rows, (sales, cogs, fse, other, staff, ss, ebitda, ebit, tax, noplat, noplat + dep,
                               inv, recv, pay + vat_due + social, wc, wc - prev_wc)):
            rows[k].append(v)
        prev_inv, prev_wc = inv, wc

    cash = [-plan["capex"][0]]
    for t in range(1, n + 1):
        cf = rows["ocf"][t - 1] - plan["capex"][t] - rows["d_wc"][t - 1]
        if t == n:
            cf += plan["net_book_value"][n] + sum(rows["d_wc"])   # residual value + working capital recovered
        cash.append(cf)
    return {**rows, "units": units, "plan": plan, "cashflows": cash, "capex": plan["capex"]}

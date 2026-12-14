import dataclasses
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from beta import beta_cov, beta_slope, relever, returns, unlever
from financing import all_in_cost, apv, constant_principal, loan_flows, wacc_from_all_in
from metrics import discounted_payback, irr, npv, profitability_index, simple_payback
from project import Asset, Inputs, build, depreciation_plan
from sensitivity import one_way, scenarios, tornado, two_way


# --- metrics ---
def test_npv_by_hand():
    assert npv(0.10, [-100, 60, 60]) == pytest.approx(-100 + 60 / 1.1 + 60 / 1.21)


def test_irr_makes_npv_zero():
    cf = [-1000, 300, 400, 500, 200]
    assert npv(irr(cf), cf) == pytest.approx(0, abs=1e-6)


def test_irr_needs_a_sign_change():
    with pytest.raises(ValueError):
        irr([100, 50, 20])


def test_paybacks_by_hand():
    cf = [-100, 60, 60]
    assert simple_payback(cf) == pytest.approx(1 + 40 / 60)
    pv2 = 60 / 1.1 ** 2
    assert discounted_payback(0.10, cf) == pytest.approx(1 + (100 - 60 / 1.1) / pv2)
    assert discounted_payback(0.10, [-100, 10, 10]) is None


def test_pi_above_one_exactly_when_npv_positive():
    cf, capex = [-100, 60, 60], [100, 0, 0]
    assert profitability_index(0.10, cf, capex) == pytest.approx(1 + npv(0.10, cf) / 100)
    assert profitability_index(0.30, cf, capex) < 1 < profitability_index(0.05, cf, capex)


# --- beta ---
def test_cov_and_slope_betas_agree_and_recover_the_true_beta():
    rng = np.random.default_rng(1)
    m = rng.normal(0, 0.02, 2000)
    a = 1.3 * m + rng.normal(0, 0.005, 2000)
    assert beta_cov(a, m) == pytest.approx(beta_slope(a, m))
    assert beta_cov(a, m) == pytest.approx(1.3, abs=0.05)


def test_returns_and_relever_round_trip():
    assert list(returns([100, 110, 99])) == pytest.approx([0.10, -0.10])
    assert unlever(relever(0.9, 0.5, 0.21), 0.5, 0.21) == pytest.approx(0.9)
    assert relever(0.9, 0.0, 0.21) == pytest.approx(0.9)


# --- financing ---
def test_loan_with_no_tax_costs_its_rate():
    assert all_in_cost(1000, 0.05, constant_principal(1000, 5), 0.0) == pytest.approx(0.05)


def test_bullet_loan_costs_rate_after_tax():
    assert all_in_cost(1000, 0.05, [0, 0, 1000], 0.21) == pytest.approx(0.05 * 0.79)


def test_repayments_must_add_up():
    with pytest.raises(ValueError):
        loan_flows(1000, 0.05, [100, 100], 0.2)


def test_loan_interest_follows_opening_balance():
    f = loan_flows(900, 0.10, constant_principal(900, 3), 0.2)
    assert f["interest"] == pytest.approx([90, 60, 30])
    assert f["tax_shield"] == pytest.approx([18, 12, 6])


def test_apv_without_debt_is_the_plain_npv_and_wacc_blend():
    assert apv(500.0, [0, 0, 0], 0.04) == pytest.approx(500.0)
    assert apv(500.0, [10, 10], 0.05) == pytest.approx(500 + 10 / 1.05 + 10 / 1.05 ** 2)
    assert wacc_from_all_in(0.10, 0.8, 0.03) == pytest.approx(0.086)


# --- project model ---
def inputs(**kw):
    base = dict(assets=[Asset("Machine", 800, 0.125)], years=8, units_year1=100, unit_growth=[0.0],
                price=10.0, unit_cogs=6.0, fse=50.0, other_costs=20.0, staff=100.0, inflation=0.0,
                tax_rate=0.2, receivables_months=0, inventory_months=0, payables_months=0,
                vat_payable_months=0, social_payable_months=0)
    base.update(kw)
    return Inputs(**base)


def test_replacement_timing_and_inflated_cost():
    p = depreciation_plan([Asset("Tools", 90, 1 / 3)], 8, 0.05)
    assert [t for t, c in enumerate(p["capex"]) if c] == [0, 3, 6]
    assert p["capex"][6] == pytest.approx(90 * 1.05 ** 6)
    assert p["depreciation"][1] == pytest.approx(30) and p["depreciation"][4] == pytest.approx(30 * 1.05 ** 3)


def test_asset_not_replaced_and_asset_with_life_equal_to_horizon():
    p = depreciation_plan([Asset("Oven", 700, 0.1, replace=False), Asset("Line", 800, 0.125)], 8, 0.0)
    assert p["capex"][1:] == [0.0] * 8
    assert p["depreciation"][8] == pytest.approx(70 + 100)
    assert p["net_book_value"][8] == pytest.approx(700 - 8 * 70)   # the oven is not fully depreciated; the line is


def test_net_book_value_is_capex_less_depreciation():
    p = depreciation_plan([Asset("A", 100, 0.2), Asset("B", 60, 0.5)], 6, 0.03)
    assert p["net_book_value"][6] == pytest.approx(sum(p["capex"]) - sum(p["depreciation"]))


def test_cashflows_without_working_capital_by_hand():
    r = build(inputs())
    # EBITDA = 1000 - 600 - 50 - 20 - 100 - 23.75 = 206.25 ; dep 100 ; tax 20% of EBIT 106.25
    assert r["ebitda"][0] == pytest.approx(206.25)
    ocf = 106.25 * 0.8 + 100
    assert r["cashflows"][0] == pytest.approx(-800)
    assert r["cashflows"][1] == pytest.approx(ocf)
    assert r["cashflows"][8] == pytest.approx(ocf)          # NBV at year 8 is zero


def test_working_capital_is_fully_recovered_over_the_project():
    r = build(inputs(receivables_months=2, inventory_months=1, payables_months=1.5))
    assert sum(r["d_wc"]) == pytest.approx(r["wc"][-1])
    flat = build(inputs())
    gap = sum(a - b for a, b in zip(r["cashflows"], flat["cashflows"]))
    assert gap == pytest.approx(0, abs=1e-9)     # invested during the life, recovered in the last year


def test_inflation_lifts_sales_year_by_year():
    r = build(inputs(inflation=0.03))
    assert r["sales"][2] == pytest.approx(1000 * 1.03 ** 3)


# --- sensitivity ---
def test_one_way_is_monotonic_and_two_way_shape():
    inp = inputs()
    values = one_way(inp, 0.08, "price", [9, 10, 11])
    assert values[0] < values[1] < values[2]
    grid = two_way(inp, 0.08, "price", [9, 10], "unit_cogs", [5, 6, 7])
    assert len(grid) == 2 and len(grid[0]) == 3 and grid[0][0] > grid[0][2]


def test_scenarios_and_tornado():
    inp = inputs()
    s = scenarios(inp, 0.08, {"base": {}, "bad": {"price": 9.0, "rate": 0.10}})
    assert s["bad"]["npv"] < s["base"]["npv"] and s["bad"]["rate"] == 0.10
    rows = tornado(inp, 0.08, ["price", "staff"], shock=0.1)
    assert rows[0][0] == "price"
    assert dataclasses.is_dataclass(inp)

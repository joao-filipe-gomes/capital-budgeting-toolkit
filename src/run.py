"""Appraise a fictional project end to end: python src/run.py [--charts docs]

Harbor Beverages (fictional): a new bottling line, 8-year horizon, EUR.
"""
import argparse
import pathlib

import numpy as np

from beta import beta_cov, relever
from financing import all_in_cost, apv, constant_principal, loan_flows, wacc_from_all_in
from metrics import discounted_payback, irr, npv, npv_profile, profitability_index, simple_payback
from project import Asset, Inputs, build
from sensitivity import scenarios, tornado, two_way

TAX = 0.21
RF, MRP = 0.030, 0.055


def project() -> Inputs:
    return Inputs(
        assets=[Asset("Oven", 250_000, 0.1428, replace=False), Asset("Bottling machine", 500_000, 0.125),
                Asset("Tools", 40_000, 0.3333), Asset("Delivery van", 90_000, 0.2)],
        years=8, units_year1=400_000, unit_growth=[0.08, 0.05, 0.03], price=10.2, unit_cogs=8.3,
        fse=300_000, other_costs=90_000, staff=210_000, inflation=0.02, tax_rate=TAX)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--charts", default=None)
    a = ap.parse_args()

    # 1. beta from (simulated) weekly returns, then the unlevered cost of capital
    rng = np.random.default_rng(42)
    market = rng.normal(0.001, 0.02, 300)
    asset = 0.0005 + 1.1 * market + rng.normal(0, 0.015, 300)
    bu = beta_cov(asset, market)
    ru = RF + bu * MRP
    print(f"Beta (cov/var) {bu:.3f} -> unlevered cost of capital RU = {ru:.2%}")

    inp = project()
    model = build(inp)
    cf = model["cashflows"]
    print("\nCash flows:", [round(x) for x in cf])
    print(f"NPV @ RU {npv(ru, cf):,.0f} | IRR {irr(cf):.2%} | discounted payback {discounted_payback(ru, cf):.2f} y"
          f" | simple payback {simple_payback(cf):.2f} y | PI {profitability_index(ru, cf, model['capex']):.2f}")

    # 2. financing: 80% of the initial capex borrowed, two offers
    debt = 0.8 * model["capex"][0]
    offer_a = constant_principal(debt, 8)
    offer_b = [0, 0, 0, 0.3 * debt, 0, 0, 0, 0.7 * debt]
    cost_a = all_in_cost(debt, 0.035, offer_a, TAX)
    cost_b = all_in_cost(debt, 0.032, offer_b, TAX)
    print(f"\nAll-in after-tax cost: offer A {cost_a:.2%} (amortising), offer B {cost_b:.2%} (30% year 4, 70% year 8)")
    best_rate, best_sched, best_cost = (0.032, offer_b, cost_b) if cost_b < cost_a else (0.035, offer_a, cost_a)

    # 3. WACC and APV
    bl = relever(bu, 0.25, TAX)
    re = RF + bl * MRP
    w = wacc_from_all_in(re, 0.8, best_cost)
    shields = loan_flows(debt, best_rate, best_sched, TAX)["tax_shield"]
    print(f"Levered beta {bl:.3f} | cost of equity {re:.2%} | WACC {w:.2%}")
    print(f"NPV @ WACC {npv(w, cf):,.0f} | APV (NPV @ RU + PV tax shield) {apv(npv(ru, cf), shields, best_rate):,.0f}")

    # 4. sensitivity
    print("\nNPV @ WACC, price x unit cost (rows: price, columns: unit cost)")
    prices, costs = [9.6, 9.9, 10.2, 10.5, 10.8], [7.9, 8.3, 8.7]
    for p, row in zip(prices, two_way(inp, w, "price", prices, "unit_cogs", costs)):
        print(f"  {p:5.1f} ", "  ".join(f"{v:>11,.0f}" for v in row))
    sc = scenarios(inp, w, {"base": {}, "pessimistic": {"price": 9.7, "unit_cogs": 8.6, "rate": w + 0.01},
                            "optimistic": {"price": 10.7, "unit_cogs": 8.0, "rate": w - 0.01}})
    for k, v in sc.items():
        print(f"  {k:<12} rate {v['rate']:.2%}  NPV {v['npv']:>10,.0f}  IRR {v['irr']:.2%}")

    if a.charts:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        out = pathlib.Path(a.charts)
        rates = [r / 1000 for r in range(0, 260, 5)]
        fig, ax = plt.subplots(figsize=(7, 3.8))
        ax.plot(rates, npv_profile(cf, rates), color="#005966")
        ax.axhline(0, color="grey", lw=0.8)
        ax.axvline(irr(cf), color="#c0392b", ls="--", lw=1, label=f"IRR {irr(cf):.1%}")
        ax.axvline(w, color="#e69f00", ls="--", lw=1, label=f"WACC {w:.1%}")
        ax.set(xlabel="Discount rate", ylabel="NPV (EUR)", title="NPV profile (fictional project)")
        ax.legend(); ax.grid(alpha=0.25); fig.tight_layout(); fig.savefig(out / "npv_profile.png", dpi=130)

        rows = tornado(inp, w, ["price", "unit_cogs", "units_year1", "staff", "fse"])
        base = npv(w, cf)
        fig, ax = plt.subplots(figsize=(7, 3.4))
        for k, (name, lo, hi) in enumerate(reversed(rows)):
            ax.barh(k, lo - base, left=base, color="#e69f00"); ax.barh(k, hi - base, left=base, color="#005966")
        ax.set_yticks(range(len(rows)), [r[0] for r in reversed(rows)]); ax.axvline(base, color="grey", lw=0.8)
        ax.set(xlabel="NPV (EUR) after a -10% (orange) / +10% (teal) change", title="Which input matters most")
        fig.tight_layout(); fig.savefig(out / "tornado.png", dpi=130)


if __name__ == "__main__":
    main()

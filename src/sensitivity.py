"""Sensitivity tables and scenarios for a project defined by ``project.Inputs``."""
from __future__ import annotations

import dataclasses

from metrics import irr, npv
from project import Inputs, build


def evaluate(inp: Inputs, rate: float) -> dict:
    cf = build(inp)["cashflows"]
    return {"npv": npv(rate, cf), "irr": irr(cf), "cashflows": cf}


def one_way(inp: Inputs, rate: float, field: str, values: list[float]) -> list[float]:
    """NPV for each value of one input field (e.g. 'price')."""
    return [evaluate(dataclasses.replace(inp, **{field: v}), rate)["npv"] for v in values]


def two_way(inp: Inputs, rate: float, field_a: str, values_a: list[float], field_b: str,
            values_b: list[float]) -> list[list[float]]:
    """NPV grid: rows follow ``values_a``, columns follow ``values_b``."""
    return [[evaluate(dataclasses.replace(inp, **{field_a: a, field_b: b}), rate)["npv"] for b in values_b]
            for a in values_a]


def scenarios(inp: Inputs, base_rate: float, cases: dict[str, dict]) -> dict[str, dict]:
    """Run named cases. Each case may override input fields and the discount rate (key 'rate')."""
    out = {}
    for name, changes in cases.items():
        changes = dict(changes)
        rate = changes.pop("rate", base_rate)
        out[name] = {"rate": rate, **{k: v for k, v in evaluate(dataclasses.replace(inp, **changes), rate).items()
                                      if k != "cashflows"}}
    return out


def tornado(inp: Inputs, rate: float, fields: list[str], shock: float = 0.10) -> list[tuple[str, float, float]]:
    """NPV after moving each field by -shock and +shock (relative), sorted by swing size."""
    rows = []
    for f in fields:
        base = getattr(inp, f)
        lo = evaluate(dataclasses.replace(inp, **{f: base * (1 - shock)}), rate)["npv"]
        hi = evaluate(dataclasses.replace(inp, **{f: base * (1 + shock)}), rate)["npv"]
        rows.append((f, lo, hi))
    return sorted(rows, key=lambda r: abs(r[2] - r[1]), reverse=True)

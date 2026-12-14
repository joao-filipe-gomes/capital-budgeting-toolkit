<img src="assets/banner.png" alt="Capital Budgeting Toolkit" width="100%">

Appraisal of an investment project in Python: cash flows built from the income statement and working capital, NPV, IRR, payback and profitability index, beta from return series, the cost of a loan, WACC, APV, and sensitivity tables. It started as an Excel case for a corporate-finance course, where every step was a spreadsheet block; here each block is a small tested function.

> **What this shows:** A complete project appraisal from the income statement to NPV, IRR, WACC and APV, plus sensitivity analysis. I found and documented two inconsistencies in my own spreadsheet while rebuilding it.

The company and every number here are **fictional** (Harbor Beverages, a new bottling line).

| NPV profile | What matters most |
|---|---|
| ![NPV profile](docs/npv_profile.png) | ![Tornado](docs/tornado.png) |

## What is in it

| Module | What it does |
|---|---|
| `project.py` | Straight-line depreciation with replacements and inflation, income statement, working capital (receivables, stock, suppliers, VAT and social-security balances), project cash flows with residual value |
| `metrics.py` | `npv`, `irr`, simple and discounted payback (with the fraction of the year), `profitability_index`, NPV profile |
| `beta.py` | Beta by covariance/variance and by regression slope (same result), relevering and unlevering |
| `financing.py` | Loan schedule with tax shield, all-in after-tax cost (IRR of the loan flows), WACC from that cost, APV |
| `sensitivity.py` | One-way and two-way NPV tables, named scenarios (including a different discount rate), tornado |
| `run.py` | Complete worked example, prints the results and saves the two charts |

## Method in short

1. **Unlevered rate**: `RU = rf + beta_unlevered x MRP` is used to value the project as if it had no debt.
2. **Cash flow**: `NOPLAT + depreciation - capex - change in working capital`; in the last year the net book value of the assets (sold at book value) and the working capital invested are recovered.
3. **Financing**: the all-in cost of each loan offer is the IRR of its flows after the interest tax shield, so offers with different repayment profiles compare on one number.
4. **Two ways to account for debt**: WACC (levered beta, cost of equity and the all-in cost of debt) and APV (NPV at `RU` plus the present value of the interest tax shield at the cost of debt). Both are shown.

## Run it

```bash
pip install -r requirements.txt
python src/run.py --charts docs
pytest
```

Example output is in `data/demo_output.txt`.

## How it was checked

The model was first run on the inputs of the original Excel case and compared with the spreadsheet: every yearly cash flow, NPV, IRR, discounted payback, the all-in cost of both loan offers, WACC and APV matched to at least 6 decimals once one spreadsheet quirk was reproduced on purpose (see below). The tests in `tests/` use small fictional numbers with hand-calculated results and identities, for example:

- the NPV at the IRR is zero, and a loan with no tax costs exactly its interest rate;
- a bullet loan costs `rate x (1 - tax)` after tax;
- covariance/variance beta equals the regression slope, and relevering then unlevering returns the original beta;
- net book value equals capex minus accumulated depreciation, and working capital invested is fully recovered over the project.

### Two things the check turned up in the spreadsheet

- The second replacement of a short-lived asset was inflated for 9 years (compounding on the first replacement) instead of 6 from the start. The code uses 6. The effect on the NPV of the original case was small (about 0.3%).
- The profitability index there divided the present value of the net flows of years 1 to n by the present value of all capex, including replacements. With replacements this can be below 1 while the NPV is positive. Here `PI = 1 + NPV / PV(capex)`, so PI > 1 exactly when NPV > 0.

## Limits

- Annual periods, one average inflation rate, no tax losses carried forward (negative EBIT produces a negative tax, i.e. a credit).
- Debt is a single loan drawn at t = 0; interest is paid yearly on the opening balance.
- Beta is estimated on the data you give it; the example uses simulated returns.
- Teaching-level tool, not investment advice.

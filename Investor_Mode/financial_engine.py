"""
financial_engine.py  —  Phase 2: the deterministic valuation engine.

No AI. No external data. Pure finance. Depends only on numpy.
This is the foundation every AI agent later plugs into: agents produce
ASSUMPTIONS, this engine turns assumptions into a VALUE deterministically,
so results are reproducible and auditable.

Models
------
  two_stage_dcf : unlevered FCFF DCF with Gordon-growth terminal value
  reverse_dcf   : solve for the constant growth the current price implies
  owner_earnings: Buffett-style owner earnings
  ev_multiples  : EV/EBITDA, EV/EBIT, EV/FCF, P/E
  monte_carlo   : sample assumptions -> distribution of intrinsic value
"""

from __future__ import annotations
from dataclasses import dataclass, field, replace
from typing import Sequence
import numpy as np


# ----------------------------------------------------------------------
# Assumptions container
# ----------------------------------------------------------------------
@dataclass
class DCFAssumptions:
    revenue0: float          # most recent annual revenue (any consistent unit, e.g. $M)
    growth: Sequence[float]  # per-year revenue growth (or a single rate for all years)
    ebit_margin: float       # EBIT / revenue
    tax_rate: float          # effective cash tax rate
    da_pct: float            # depreciation & amortization as % of revenue
    capex_pct: float         # capex as % of revenue
    nwc_pct: float           # incremental net working capital as % of *change* in revenue
    wacc: float              # weighted average cost of capital
    terminal_growth: float   # perpetual growth after the forecast horizon
    net_debt: float          # total debt - cash & equivalents (negative == net cash)
    shares: float            # diluted shares outstanding (same unit scale as revenue)
    horizon: int = 5         # forecast horizon in years; growth is fit to this length
    # Why each input was chosen, keyed by field name (e.g. {"wacc": "low
    # beta, stable cash flows"}). Ignored by the math — carried so that
    # assumptions stay auditable wherever they travel.
    rationales: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.horizon < 1:
            raise ValueError(f"horizon must be >= 1, got {self.horizon}")
        g = self.growth
        if isinstance(g, (int, float)):
            g = [float(g)] * self.horizon
        else:
            g = [float(x) for x in g]
            if not g:
                raise ValueError("growth must be a rate or a non-empty sequence")
            if len(g) < self.horizon:        # hold the last rate to the horizon
                g = g + [g[-1]] * (self.horizon - len(g))
            elif len(g) > self.horizon:      # truncate to the horizon
                g = g[: self.horizon]
        self.growth = g


# ----------------------------------------------------------------------
# Two-stage FCFF DCF
# ----------------------------------------------------------------------
def two_stage_dcf(a: DCFAssumptions) -> dict:
    if a.wacc <= a.terminal_growth:
        raise ValueError("WACC must exceed terminal growth for a finite terminal value.")

    rev_prev = a.revenue0
    pv_explicit = 0.0
    fcff_last = 0.0
    schedule = []

    for t, g in enumerate(a.growth, start=1):
        rev = rev_prev * (1 + g)
        ebit = rev * a.ebit_margin
        nopat = ebit * (1 - a.tax_rate)
        da = rev * a.da_pct
        capex = rev * a.capex_pct
        d_nwc = (rev - rev_prev) * a.nwc_pct
        fcff = nopat + da - capex - d_nwc
        pv = fcff / (1 + a.wacc) ** t

        pv_explicit += pv
        fcff_last = fcff
        rev_prev = rev
        schedule.append(
            {"year": t, "revenue": rev, "ebit": ebit, "fcff": fcff, "pv_fcff": pv}
        )

    n = a.horizon
    tv = fcff_last * (1 + a.terminal_growth) / (a.wacc - a.terminal_growth)
    pv_tv = tv / (1 + a.wacc) ** n

    ev = pv_explicit + pv_tv
    equity = ev - a.net_debt
    per_share = equity / a.shares

    return {
        "enterprise_value": ev,
        "pv_explicit_fcff": pv_explicit,
        "pv_terminal_value": pv_tv,
        "terminal_value_pct_of_ev": pv_tv / ev if ev else float("nan"),
        "equity_value": equity,
        "value_per_share": per_share,
        "schedule": schedule,
    }


# ----------------------------------------------------------------------
# Reverse DCF: what constant growth does today's price already assume?
# ----------------------------------------------------------------------
def reverse_dcf(a: DCFAssumptions, current_price: float,
                years: int | None = None, lo: float = -0.50, hi: float = 1.00,
                tol: float = 1e-5, max_iter: int = 200) -> float:
    years = years or a.horizon

    def price_for(g: float) -> float:
        return two_stage_dcf(replace(a, growth=[g] * years, horizon=years))["value_per_share"]

    f_lo = price_for(lo) - current_price
    f_hi = price_for(hi) - current_price
    if f_lo * f_hi > 0:
        raise ValueError(
            "No growth in [lo, hi] reproduces the price. Widen the bracket "
            "or check inputs (price may be unreachable given WACC/margins)."
        )

    for _ in range(max_iter):
        mid = (lo + hi) / 2
        f_mid = price_for(mid) - current_price
        if abs(f_mid) < tol:
            return mid
        if f_lo * f_mid < 0:
            hi = mid
        else:
            lo, f_lo = mid, f_mid
    return (lo + hi) / 2


# ----------------------------------------------------------------------
# Owner earnings (Buffett)
# ----------------------------------------------------------------------
def owner_earnings(net_income: float, da: float, maintenance_capex: float,
                   other_noncash: float = 0.0, wc_change: float = 0.0) -> float:
    """Net income + D&A + other non-cash charges - maintenance capex - WC increase."""
    return net_income + da + other_noncash - maintenance_capex - wc_change


# ----------------------------------------------------------------------
# EV / earnings multiples
# ----------------------------------------------------------------------
def ev_multiples(price: float, shares: float, net_debt: float,
                 ebitda: float, ebit: float, fcf: float, eps: float) -> dict:
    market_cap = price * shares
    ev = market_cap + net_debt
    def safe(n, d):
        return n / d if d else float("nan")
    return {
        "market_cap": market_cap,
        "enterprise_value": ev,
        "EV/EBITDA": safe(ev, ebitda),
        "EV/EBIT": safe(ev, ebit),
        "EV/FCF": safe(ev, fcf),
        "P/E": safe(price, eps),
    }


# ----------------------------------------------------------------------
# Monte Carlo over the key assumptions
# ----------------------------------------------------------------------
def monte_carlo(base: DCFAssumptions, n: int = 10_000, seed: int = 0,
                growth=None, margin=None, wacc=None, terminal=None) -> dict:
    """
    Each of growth/margin/wacc/terminal is a (bear, base, bull) triple sampled
    from a triangular distribution. Anything left None is held at its base value.
    'growth' is applied as a flat rate across the whole horizon.
    """
    rng = np.random.default_rng(seed)
    horizon = base.horizon

    def draw(tri):
        if tri is None:
            return None
        left, mode, right = sorted(tri)
        return rng.triangular(left, mode, right, n)

    g_s, m_s, w_s, t_s = draw(growth), draw(margin), draw(wacc), draw(terminal)
    vals = np.empty(n)

    for i in range(n):
        a = replace(
            base,
            growth=[float(g_s[i])] * horizon if g_s is not None else base.growth,
            ebit_margin=float(m_s[i]) if m_s is not None else base.ebit_margin,
            wacc=float(w_s[i]) if w_s is not None else base.wacc,
            terminal_growth=float(t_s[i]) if t_s is not None else base.terminal_growth,
        )
        try:
            vals[i] = two_stage_dcf(a)["value_per_share"]
        except ValueError:
            vals[i] = np.nan

    vals = vals[~np.isnan(vals)]
    pct = np.percentile(vals, [5, 25, 50, 75, 95])
    return {
        "n_valid": int(vals.size),
        "expected_value": float(vals.mean()),
        "median": float(np.median(vals)),
        "p5": float(pct[0]), "p25": float(pct[1]),
        "p75": float(pct[3]), "p95": float(pct[4]),
        "samples": vals,
    }


# ----------------------------------------------------------------------
# Demo  (ILLUSTRATIVE placeholder numbers — NOT live data)
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # Figures are hand-entered placeholders to show the mechanics.
    base = DCFAssumptions(
        revenue0=8_400,                      # $M
        growth=[0.15, 0.14, 0.13, 0.12, 0.11],
        ebit_margin=0.27,
        tax_rate=0.13,
        da_pct=0.05,
        capex_pct=0.06,
        nwc_pct=0.04,
        wacc=0.085,
        terminal_growth=0.03,
        net_debt=-8_000,                     # net cash
        shares=355,                          # millions
    )

    dcf = two_stage_dcf(base)
    print("=== Two-stage DCF (illustrative) ===")
    print(f"Enterprise value      : ${dcf['enterprise_value']:,.0f}M")
    print(f"Terminal value % of EV: {dcf['terminal_value_pct_of_ev']:.0%}")
    print(f"Intrinsic value/share : ${dcf['value_per_share']:,.2f}")

    price = 500.0
    implied = reverse_dcf(base, current_price=price)
    print(f"\n=== Reverse DCF ===")
    print(f"At ${price:.0f}, the market is pricing ~{implied:.1%} annual growth")

    mc = monte_carlo(
        base, n=10_000,
        growth=(0.07, 0.12, 0.18),   # bear / base / bull
        margin=(0.23, 0.27, 0.30),
        wacc=(0.075, 0.085, 0.095),
        terminal=(0.02, 0.03, 0.035),
    )
    print(f"\n=== Monte Carlo (10k sims) ===")
    print(f"Expected value/share  : ${mc['expected_value']:,.2f}")
    print(f"90% band              : ${mc['p5']:,.0f}  ->  ${mc['p95']:,.0f}")
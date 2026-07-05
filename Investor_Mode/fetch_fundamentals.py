"""
fetch_fundamentals.py  —  Phase 3: live data in, assumptions out.

Pulls revenue, diluted shares outstanding, and net debt for a ticker from
yfinance and feeds them into DCFAssumptions. Operating ratios (EBIT margin,
tax rate, D&A%, capex%, NWC%) are derived as multi-year averages of the
company's own historicals. What history can't tell you (growth path, WACC,
terminal growth) stays an explicit, overridable input — the engine remains
deterministic; live data only supplies anchors and starting ratios.

Units: dollars are converted to $M and shares to millions, matching the
engine's convention (equity $M / shares M = $ per share).

Usage
-----
  python fetch_fundamentals.py AAPL
  python fetch_fundamentals.py MSFT --wacc 0.09 --ebit-margin 0.42

Or from code:
  a = build_assumptions("AAPL", growth=[0.08]*5, ebit_margin=0.31)
"""

from __future__ import annotations
import argparse
import functools
import inspect
from dataclasses import replace
from typing import Sequence

import yfinance as yf

from financial_engine import DCFAssumptions, two_stage_dcf, reverse_dcf

_MILLION = 1e6

# When True, every function call prints its inputs and its output.
TRACE = True


def _fmt(value) -> str:
    """Compact one-line rendering of a value for trace output."""
    if value is None:
        return "None"
    if isinstance(value, float):
        return f"{value:,.4f}"
    if hasattr(value, "columns"):  # pandas DataFrame
        rows = ", ".join(str(r) for r in value.index[:3])
        more = ", ..." if len(value.index) > 3 else ""
        return f"<DataFrame {value.shape[0]}x{value.shape[1]} rows=[{rows}{more}]>"
    if hasattr(value, "iloc"):  # pandas Series
        vals = ", ".join(f"{float(x):,.2f}" for x in list(value)[:4])
        more = ", ..." if len(value) > 4 else ""
        return f"<Series n={len(value)} [{vals}{more}]>"
    if isinstance(value, dict):
        return "{" + ", ".join(f"{k}: {_fmt(v)}" for k, v in value.items()) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_fmt(v) for v in value) + "]"
    return repr(value)


def _trace(fn):
    """Print each call's inputs and output when TRACE is on."""
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if TRACE:
            bound = sig.bind(*args, **kwargs)
            arg_str = ", ".join(f"{k}={_fmt(v)}" for k, v in bound.arguments.items())
            print(f"[trace] {fn.__name__}(inputs: {arg_str})")
        result = fn(*args, **kwargs)
        if TRACE:
            print(f"[trace] {fn.__name__} -> output: {_fmt(result)}")
        return result

    return wrapper


@_trace
def _row(df, labels: Sequence[str]):
    """First matching row as a Series (columns newest-first), or None."""
    if df is None or getattr(df, "empty", True):
        return None
    for label in labels:
        if label in df.index:
            series = df.loc[label].dropna()
            if not series.empty:
                return series
    return None


@_trace
def _first_row(df, labels: Sequence[str]) -> float | None:
    """Most recent non-null value from the first matching row label."""
    series = _row(df, labels)
    return float(series.iloc[0]) if series is not None else None


@_trace
def _avg_ratio(num, den, lo: float, hi: float, min_obs: int = 2) -> float | None:
    """Average of yearly num/den over the years both exist, keeping only
    ratios inside [lo, hi] so one distorted year can't poison the mean.
    Requires at least min_obs surviving years — an average of one noisy
    year is worse than falling back to the default."""
    if num is None or den is None:
        return None
    ratios = []
    for year in num.index:
        if year in den.index and den[year]:
            r = float(num[year]) / float(den[year])
            if lo <= r <= hi:
                ratios.append(r)
    if len(ratios) < min_obs:
        if ratios and TRACE:
            print(f"[sanity] only {len(ratios)} usable year(s) after bounds "
                  f"[{lo}, {hi}] — discarding, will fall back to default")
        return None
    return sum(ratios) / len(ratios)


@_trace
def fetch_fundamentals(ticker: str, overridden: Sequence[str] = ()) -> dict:
    """
    Return {'revenue0', 'shares', 'net_debt'} in $M / millions of shares,
    plus the raw pieces for auditability. Raises ValueError if any of the
    three anchors can't be resolved — except anchors named in `overridden`
    (revenue0/shares/net_debt), which the caller supplies itself; those
    come back None when yfinance has no value.
    """
    tk = yf.Ticker(ticker)
    income = tk.income_stmt
    balance = tk.balance_sheet
    cashflow = tk.cashflow
    info = tk.info or {}

    # --- revenue: latest fiscal year, fall back to TTM from info ---
    revenue = _first_row(income, ["Total Revenue", "Operating Revenue"])
    if revenue is None:
        revenue = info.get("totalRevenue")

    # --- shares: prefer diluted from the income statement ---
    shares = _first_row(income, ["Diluted Average Shares", "Basic Average Shares"])
    if shares is None:
        shares = info.get("sharesOutstanding")

    # --- net debt: total debt - cash & equivalents ---
    total_debt = _first_row(balance, ["Total Debt"])
    if total_debt is None:
        total_debt = info.get("totalDebt")
    cash = _first_row(
        balance,
        [
            "Cash Cash Equivalents And Short Term Investments",
            "Cash And Cash Equivalents",
        ],
    )
    if cash is None:
        cash = info.get("totalCash")

    missing = [
        name
        for name, val, anchor in [
            ("revenue", revenue, "revenue0"),
            ("shares", shares, "shares"),
            ("total_debt", total_debt, "net_debt"),
            ("cash", cash, "net_debt"),
        ]
        if val is None and anchor not in overridden
    ]
    if missing:
        raise ValueError(f"{ticker}: could not resolve {', '.join(missing)} from yfinance")

    # Current market price (for reverse DCF); None if unavailable.
    price = None
    try:
        price = tk.fast_info["last_price"]
    except Exception:
        price = info.get("currentPrice") or info.get("regularMarketPrice")

    return {
        "ticker": ticker.upper(),
        "revenue0": revenue / _MILLION if revenue is not None else None,
        "shares": shares / _MILLION if shares is not None else None,
        "net_debt": ((total_debt - cash) / _MILLION
                     if total_debt is not None and cash is not None else None),
        "price": float(price) if price is not None else None,
        "hist_growth": _revenue_cagr(_row(income, ["Total Revenue", "Operating Revenue"])),
        "derived": derive_ratios(income, balance, cashflow),
        "raw": {"total_debt": total_debt, "cash": cash},
    }


@_trace
def _revenue_cagr(revenue) -> float | None:
    """CAGR across the available annual revenue history (newest-first)."""
    if revenue is None or len(revenue) < 2:
        return None
    newest, oldest = float(revenue.iloc[0]), float(revenue.iloc[-1])
    years = len(revenue) - 1
    if oldest <= 0:
        return None
    return (newest / oldest) ** (1 / years) - 1


@_trace
def derive_ratios(income, balance, cashflow) -> dict:
    """
    Multi-year average operating ratios from the historical statements.
    Only ratios that resolve are returned; anything missing falls back to
    DEFAULTS in build_assumptions. Bounds keep one-off years (tax credits,
    write-downs) from poisoning the averages.
    """
    revenue = _row(income, ["Total Revenue", "Operating Revenue"])
    capex = _row(cashflow, ["Capital Expenditure"])  # reported negative
    ratios = {
        "ebit_margin": _avg_ratio(
            _row(income, ["EBIT", "Operating Income"]), revenue, -0.5, 0.8
        ),
        "tax_rate": _avg_ratio(
            _row(income, ["Tax Provision"]),
            _row(income, ["Pretax Income"]),
            0.0, 0.5,
        ),
        "da_pct": _avg_ratio(
            _row(cashflow, ["Depreciation And Amortization",
                            "Depreciation Amortization Depletion"]),
            revenue, 0.0, 0.4,
        ),
        "capex_pct": _avg_ratio(
            -capex if capex is not None else None, revenue, 0.0, 0.5
        ),
    }

    # NWC%: *operating* working capital (ex-cash, ex-short-term debt) as a
    # % of revenue, averaged across years. If NWC scales with revenue, this
    # level ratio equals the marginal ΔNWC/ΔRevenue the engine applies.
    # Never derive this from yearly ΔWC/ΔRev of the reported Working
    # Capital row: cash and debt swings dominate it and the ratio explodes
    # whenever ΔRevenue is small (that's how AAPL once derived to +22.8%
    # when its true operating NWC is ~-13% of revenue).
    ca = _row(balance, ["Current Assets"])
    cl = _row(balance, ["Current Liabilities"])
    cash = _row(balance, ["Cash Cash Equivalents And Short Term Investments",
                          "Cash And Cash Equivalents"])
    st_debt = _row(balance, ["Current Debt And Capital Lease Obligation",
                             "Current Debt"])
    if ca is not None and cl is not None and cash is not None:
        op_cl = cl.sub(st_debt, fill_value=0.0) if st_debt is not None else cl
        nwc = (ca - cash) - op_cl
        ratios["nwc_pct"] = _avg_ratio(nwc.dropna(), revenue, -0.30, 0.35)
    else:
        ratios["nwc_pct"] = None

    return {k: v for k, v in ratios.items() if v is not None}


# Fallbacks for ratios that don't resolve from historicals, plus the
# judgment inputs history can't supply (growth path, WACC, terminal growth).
DEFAULTS = dict(
    horizon=5,
    growth=[0.10, 0.09, 0.08, 0.07, 0.06],
    ebit_margin=0.25,
    tax_rate=0.21,
    da_pct=0.05,
    capex_pct=0.06,
    nwc_pct=0.04,
    wacc=0.09,
    terminal_growth=0.025,
)


def _input_source(key: str, derived: dict, overrides: dict) -> str:
    if key in overrides:
        return "override (user-supplied)"
    if key in derived:
        return "derived (historical average)"
    return "DEMO VALUE (DEFAULTS fallback)"


def print_inputs(data: dict, overrides: dict, rationales: dict | None = None) -> None:
    """Call out every engine input, its value, where it came from, and —
    when one was supplied — the rationale behind it."""
    rationales = rationales or {}

    def why(key):
        if key in rationales:
            print(f"{'':<16}  ↳ why: {rationales[key]}")

    print(f"\n=== Engine inputs for {data['ticker']} ===")
    for key, fmt in (("revenue0", "${:,.0f}M"), ("shares", "{:,.0f}M"),
                     ("net_debt", "${:,.0f}M")):
        val = overrides.get(key, data[key])
        src = ("override (user-supplied)" if key in overrides
               else "derived (live yfinance)")
        print(f"{key:<16}: {fmt.format(val)}  [{src}]")
        why(key)
    horizon = overrides.get("horizon", data["derived"].get("horizon", DEFAULTS["horizon"]))
    for key in ("horizon", "growth", "ebit_margin", "tax_rate", "da_pct",
                "capex_pct", "nwc_pct", "wacc", "terminal_growth"):
        val = overrides.get(key, data["derived"].get(key, DEFAULTS[key]))
        if key == "horizon":
            shown = f"{val} years"
        elif key == "growth":
            shown = ", ".join(f"{g:.1%}" for g in val)
            if len(val) != horizon:  # engine holds last rate / truncates to fit
                shown += f" (fit to {horizon}-yr horizon)"
        else:
            shown = f"{val:.1%}"
        print(f"{key:<16}: {shown}  [{_input_source(key, data['derived'], overrides)}]")
        why(key)


@_trace
def build_assumptions(ticker: str, rationales: dict | None = None,
                      **overrides) -> DCFAssumptions:
    """Live anchors + historically derived ratios, in priority order:
    DEFAULTS < derived-from-historicals < explicit overrides.
    `rationales` maps input name -> why it was chosen; it is printed with
    the inputs and carried on the returned DCFAssumptions. Anchors
    (revenue0/shares/net_debt, in $M / millions) are overridable too."""
    anchor_keys = ("revenue0", "shares", "net_debt")
    data = fetch_fundamentals(
        ticker, overridden=[k for k in anchor_keys if k in overrides])
    print_inputs(data, overrides, rationales)
    anchors = {k: overrides.get(k, data[k]) for k in anchor_keys}
    params = {**DEFAULTS, **data["derived"],
              **{k: v for k, v in overrides.items() if k not in anchor_keys}}
    return DCFAssumptions(**anchors, rationales=rationales or {}, **params)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Fetch fundamentals and run a two-stage DCF.")
    p.add_argument("ticker")
    p.add_argument("--revenue0", type=float, metavar="$M",
                   help="latest annual revenue in $M (overrides yfinance)")
    p.add_argument("--shares", type=float, metavar="M",
                   help="diluted shares outstanding in millions (overrides yfinance)")
    p.add_argument("--net-debt", type=float, metavar="$M",
                   help="net debt in $M, negative = net cash (overrides yfinance)")
    p.add_argument("--price", type=float,
                   help="current share price for the reverse DCF (overrides yfinance)")
    p.add_argument("--growth", type=float, nargs="+", help="per-year growth, e.g. 0.12 0.10 0.08")
    p.add_argument("--ebit-margin", type=float)
    p.add_argument("--tax-rate", type=float)
    p.add_argument("--da-pct", type=float)
    p.add_argument("--capex-pct", type=float)
    p.add_argument("--nwc-pct", type=float)
    p.add_argument("--wacc", type=float)
    p.add_argument("--terminal-growth", type=float)
    p.add_argument("--horizon", type=int,
                   help="forecast horizon in years (default 5)")
    p.add_argument("--rationale", action="append", metavar="KEY=TEXT",
                   help="why an input was chosen, e.g. --rationale "
                        "wacc='low beta, stable cash flows' (repeatable)")
    p.add_argument("--no-trace", action="store_true",
                   help="silence per-function input/output tracing")
    args = p.parse_args()
    if args.no_trace:
        TRACE = False

    _INPUT_KEYS = {"revenue0", "shares", "net_debt", "price", *DEFAULTS}
    rationales = {}
    for item in args.rationale or []:
        key, sep, text = item.partition("=")
        if not sep or not text.strip():
            p.error(f"--rationale expects KEY=TEXT, got {item!r}")
        if key not in _INPUT_KEYS:
            p.error(f"--rationale key {key!r} is not an input "
                    f"(expected one of {', '.join(sorted(_INPUT_KEYS))})")
        rationales[key] = text.strip()

    overrides = {
        k: v
        for k, v in {
            "revenue0": args.revenue0,
            "shares": args.shares,
            "net_debt": args.net_debt,
            "growth": args.growth,
            "ebit_margin": args.ebit_margin,
            "tax_rate": args.tax_rate,
            "da_pct": args.da_pct,
            "capex_pct": args.capex_pct,
            "nwc_pct": args.nwc_pct,
            "wacc": args.wacc,
            "terminal_growth": args.terminal_growth,
            "horizon": args.horizon,
        }.items()
        if v is not None
    }

    _ANCHORS = ("revenue0", "shares", "net_debt")
    data = fetch_fundamentals(
        args.ticker, overridden=[k for k in _ANCHORS if k in overrides])

    def _m(val, dollar=True):
        if val is None:
            return "n/a from yfinance (using override)"
        return f"${val:,.0f}M" if dollar else f"{val:,.0f}M"

    print(f"=== {data['ticker']} fundamentals (yfinance) ===")
    print(f"Revenue (latest FY)   : {_m(data['revenue0'])}")
    print(f"Diluted shares        : {_m(data['shares'], dollar=False)}")
    nd = data["net_debt"]
    print(f"Net debt              : {_m(nd)}"
          + ("  (net cash)" if nd is not None and nd < 0 else ""))

    print_inputs(data, overrides, rationales)

    anchors = {k: overrides.get(k, data[k]) for k in _ANCHORS}
    params = {**DEFAULTS, **data["derived"],
              **{k: v for k, v in overrides.items() if k not in _ANCHORS}}
    a = DCFAssumptions(**anchors, rationales=rationales, **params)
    dcf = two_stage_dcf(a)
    print(f"\n=== Two-stage DCF ===")
    print(f"Enterprise value      : ${dcf['enterprise_value']:,.0f}M")
    print(f"Equity value          : ${dcf['equity_value']:,.0f}M")
    print(f"Terminal value % of EV: {dcf['terminal_value_pct_of_ev']:.0%}")
    print(f"Intrinsic value/share : ${dcf['value_per_share']:,.2f}")

    # --- Reverse DCF: growth the market is pricing in vs. delivered growth ---
    print(f"\n=== Reverse DCF ===")
    price = args.price if args.price is not None else data["price"]
    price_src = ("override (user-supplied)" if args.price is not None
                 else "derived (live yfinance)")
    if price is None:
        print("Current price unavailable — pass --price to run the reverse DCF.")
    else:
        try:
            implied = reverse_dcf(a, current_price=price)
        except ValueError as e:
            print(f"Could not solve for implied growth: {e}")
        else:
            print(f"Current price         : ${price:,.2f}  [{price_src}]")
            if "price" in rationales:
                print(f"  ↳ why: {rationales['price']}")
            print(f"Market-implied growth : {implied:.1%}/yr "
                  f"(constant, {len(a.growth)}-yr horizon)")
            hist = data["hist_growth"]
            if hist is None:
                print("Historical revenue growth unavailable — no comparison.")
            else:
                print(f"Historical rev. CAGR  : {hist:.1%}/yr")
                gap = implied - hist
                if abs(gap) <= 0.01:  # within 1pp = in line
                    verdict = "IN LINE with"
                elif gap > 0:
                    verdict = "GREATER than"
                else:
                    verdict = "LOWER than"
                print(f"Verdict               : market is pricing growth "
                      f"{verdict} history ({implied:.1%} vs {hist:.1%}, "
                      f"{gap:+.1%} gap)")

            # An implied-growth number is meaningless without knowing how
            # fragile it is — always show it against the dominant lever.
            print("\nSensitivity of implied growth to WACC:")
            for dw in (-0.01, 0.0, +0.01):
                aa = replace(a, wacc=a.wacc + dw)
                tag = " (base)" if dw == 0.0 else ""
                try:
                    imp = reverse_dcf(aa, current_price=price)
                    print(f"  WACC {aa.wacc:5.1%} : {imp:6.1%}/yr{tag}")
                except ValueError:
                    print(f"  WACC {aa.wacc:5.1%} : unsolvable in bracket{tag}")

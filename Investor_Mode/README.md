# Investor Mode

A small, auditable stock-valuation toolkit: a deterministic financial engine
plus a live-data layer that anchors it to real fundamentals.

The design principle is separation of **judgment** from **arithmetic**.
Agents (or you) produce *assumptions*; the engine turns assumptions into a
*value* deterministically, so every result is reproducible and auditable.

## Files

| File | Purpose |
|------|---------|
| `financial_engine.py` | Pure valuation engine — no AI, no network, depends only on numpy. Two-stage FCFF DCF, reverse DCF, owner earnings, EV multiples, Monte Carlo. |
| `fetch_fundamentals.py` | Pulls live fundamentals from yfinance, derives operating ratios from the company's own history, and feeds them into `DCFAssumptions` with full provenance tracing. |

## Install

```bash
pip install numpy yfinance
```

## Usage

Run a DCF on live data:

```bash
python fetch_fundamentals.py AAPL
python fetch_fundamentals.py NVDA --wacc 0.10 --growth 0.30 0.22 0.16 0.12 0.09
python fetch_fundamentals.py AAPL --horizon 8 --no-trace
python fetch_fundamentals.py AAPL --wacc 0.08 \
    --rationale "wacc=mega-cap, low beta, fortress balance sheet"
```

**Every input is overridable**, including the live anchors:
`--revenue0` ($M), `--shares` (millions), `--net-debt` ($M, negative =
net cash), `--price` ($/share, for the reverse DCF), `--growth`,
`--ebit-margin`, `--tax-rate`, `--da-pct`, `--capex-pct`, `--nwc-pct`,
`--wacc`, `--terminal-growth`, `--horizon`,
`--rationale KEY=TEXT` (repeatable), `--no-trace`.

Or from code:

```python
from fetch_fundamentals import build_assumptions
from financial_engine import two_stage_dcf, reverse_dcf, monte_carlo

a = build_assumptions(
    "AAPL",
    wacc=0.08,
    growth=[0.08] * 5,
    rationales={"wacc": "low beta, stable cash flows",
                "growth": "services mix shift sustains high-single-digit"},
)
print(two_stage_dcf(a)["value_per_share"])
print(reverse_dcf(a, current_price=210.0))   # growth the price implies
```

The engine alone (no network) also runs standalone with illustrative numbers:

```bash
python financial_engine.py
```

## What the CLI reports

1. **Function-level trace** (`[trace]` lines): every function call in the
   data layer prints its inputs and its output, so each derived number can
   be followed back to the raw statement rows it came from. Silence with
   `--no-trace` or `fetch_fundamentals.TRACE = False`.
2. **Engine inputs report**: every input to the DCF is printed with its
   value, its **provenance** —

   | Label | Meaning |
   |-------|---------|
   | `derived (live yfinance)` | anchor fetched from the latest statements |
   | `derived (historical average)` | ratio averaged from the company's own history |
   | `override (user-supplied)` | you (or an agent) set it explicitly |
   | `DEMO VALUE (DEFAULTS fallback)` | placeholder — **not researched**, treat with suspicion |

   — and, when supplied, its rationale (`↳ why: ...`).
3. **Two-stage DCF**: enterprise value, equity value, terminal-value share
   of EV, intrinsic value per share.
4. **Reverse DCF**: the constant growth rate today's price implies,
   compared against the company's historical revenue CAGR with a
   GREATER / LOWER / IN LINE verdict, followed by a **sensitivity table**
   of implied growth at WACC ±1pp. The implied-growth number is never
   reported alone — a single point is meaningless without knowing how
   fragile it is.

## How assumptions are sourced

Each `DCFAssumptions` field comes from one of three places, in priority
order **defaults < derived from historicals < your explicit overrides**:

- **Live anchors** (fetched by default): latest annual revenue, diluted
  shares outstanding, net debt (total debt − cash & short-term
  investments). Each can be overridden like any other input — and an
  overridden anchor also rescues a ticker whose statements yfinance can't
  resolve.
- **Derived ratios** (multi-year averages of the company's own statements):
  `ebit_margin`, `tax_rate`, `da_pct`, `capex_pct`, `nwc_pct`. Each yearly
  ratio must pass a plausibility band before averaging, and at least
  **two years must survive** the band or the ratio is discarded in favor of
  the default (an average of one noisy year is worse than an honest
  default — the discard is announced with a `[sanity]` message).
- **Judgment inputs** (never inferred from history): the growth path,
  `wacc`, `terminal_growth`, and the forecast `horizon` (default 5 years).
  Override them per company — the defaults are only a sanity-check baseline.

### Forecast horizon

`horizon` is an explicit input (default **5 years**). The growth path is
fit to it: a single rate becomes a flat path, a shorter list holds its
last rate to the horizon, a longer list is truncated. The reverse DCF and
Monte Carlo both respect it.

### Working capital: a cautionary tale

`nwc_pct` is derived from **operating** working capital — (current assets
− cash & short-term investments) − (current liabilities − short-term
debt) — as a level ratio to revenue, with bounds that admit negative-WC
businesses (Apple, Amazon).

It is *not* derived from yearly ΔWC/ΔRevenue of the reported "Working
Capital" row. That method once produced **+22.8%** for Apple — whose true
operating NWC is ~**−13%** of revenue — because cash and debt swings
dominate the reported row and the ratio explodes whenever ΔRevenue is
small. The distortion crushed the forward DCF and inflated the reverse
DCF's implied growth from ~25% to ~36%. The lesson generalizes:
**a reverse DCF is only as trustworthy as the other inputs you feed it** —
an implausible implied-growth number usually indicts an input, not the
market.

## Recommendation: drive the inputs by research or by agents

**The engine's arithmetic is exact; its output is only as good as the
inputs.** Every input labeled `DEMO VALUE` in the report is a generic
placeholder, not an opinion about the company. Before acting on any
valuation:

- **Research the judgment inputs per company** — the growth path (segment
  trends, analyst estimates, TAM), `wacc` (a real cost-of-capital buildup:
  risk-free rate + beta × equity-risk premium, not a flat 9%), and
  `terminal_growth` (≤ long-run nominal GDP). These are the largest levers
  on value and history cannot supply them.
- **Or delegate them to agents**: this codebase is built so that AI agents
  produce *assumptions* (with rationales) and the engine deterministically
  prices them. An agent that researches a company should emit a
  `DCFAssumptions` populated with sourced values and a `rationales` entry
  for each — never let a demo default flow silently into a conclusion.
- **Sanity-check derived ratios against what you know.** The guardrails
  (bounds, minimum observations) catch gross distortions, but a plausible-
  looking wrong number can pass them. If a company famously runs negative
  working capital and the report shows +20%, the derivation — not the
  company — is wrong.
- **Attach rationales.** Every overridden input should carry a
  `--rationale key=...` (CLI) or `rationales={...}` (code) explaining the
  choice. Rationales are printed with the inputs and travel on the
  `DCFAssumptions` object, so any downstream consumer can audit not just
  *what* was assumed but *why*.
- **Read the sensitivity table, not the point estimate.** If implied
  growth swings 21% → 30% across WACC 8–10%, the honest claim is a range.

## Units

Dollar figures are in **$ millions** and share counts in **millions of
shares** throughout, so `equity value / shares` yields dollars per share.

## Disclaimer

This is an analysis tool, not investment advice. Data comes from Yahoo
Finance via `yfinance` and may be delayed, incomplete, or wrong. Do your
own research.

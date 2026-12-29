#!/usr/bin/env python3
"""
Sleeper Hold scanner (US stocks, daily chart).

Run once a day AFTER the 4 PM ET close:
    python sleeper_scanner.py

It finds stocks whose latest daily candle is a Sleeper Hold candidate:
  1. Narrow body bar (body <= 25% of the high-low range) that makes a new
     high (short setup) or new low (long setup) versus the prior day
  2. A time count from the most extreme recent pivot
  3. Price at a level: prior pivot, Fibonacci retracement, or unfilled gap
Universe: US-listed, market cap >= $10B, 90-day avg volume >= 1.5M,
price >= $20, no biotech/pharma, no earnings before the next open.

Results are printed and saved to sleeper_results_YYYY-MM-DD.csv.
This only finds candidates. It is not trading advice.
"""

import argparse
import datetime as dt
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Settings (edit these to tune the scan)
# ----------------------------------------------------------------------------
MIN_MARKET_CAP = 10e9          # $10B
MIN_AVG_VOLUME = 1_500_000     # 90-day average shares per day
MIN_PRICE = 20.0
MAX_BODY_PCT = 0.25            # body / (high - low)
STRICT_COUNTS = {7, 14}        # his "most powerful" counts
LOOSE_COUNTS = set(range(6, 16))  # 6 through 15
PIVOT_LOOKBACK = 25            # bars back to look for the extreme pivot
LEVEL_TOLERANCE = 0.01         # bar's high/low within 1% of a level
FIB_RATIOS = (0.382, 0.5, 0.618, 0.786)
SWING_WING = 5                 # bars each side to call a swing high/low
HISTORY = "1y"

EXCLUDE_INDUSTRY_WORDS = ("biotech", "pharma", "biological products",
                          "in vitro", "medicinal chemicals")

NASDAQ_SCREENER = ("https://api.nasdaq.com/api/screener/stocks"
                   "?tableonly=true&limit=10000&download=true")
# Same Nasdaq screener data, republished daily on GitHub. Used when Nasdaq's own
# site doesn't answer (it stopped responding to GitHub's servers in Dec 2026).
MIRROR = ("https://raw.githubusercontent.com/rreichel3/US-Stock-Symbols/main/"
          "{0}/{0}_full_tickers.json")


# ----------------------------------------------------------------------------
# Universe
# ----------------------------------------------------------------------------
def fetch_stock_rows():
    """Raw stock list from Nasdaq, or from the GitHub mirror if Nasdaq fails."""
    import requests
    try:
        r = requests.get(NASDAQ_SCREENER, timeout=30,
                         headers={"User-Agent": "Mozilla/5.0",
                                  "Accept": "application/json"})
        r.raise_for_status()
        rows = r.json()["data"]["rows"]
        if rows:
            print("Stock list: Nasdaq")
            return rows
        print("Nasdaq returned an empty stock list; using the backup list")
    except (requests.RequestException, ValueError, KeyError, TypeError) as e:
        print(f"Nasdaq stock list unavailable ({type(e).__name__}); using the backup list")
    rows = []
    for exchange in ("nasdaq", "nyse", "amex"):
        r = requests.get(MIRROR.format(exchange), timeout=60)
        r.raise_for_status()
        rows += r.json()
    print("Stock list: GitHub mirror")
    return rows


def load_universe(tickers_file=None):
    """Return a DataFrame with symbol, name, marketCap, sector, industry."""
    if tickers_file:
        syms = [s.strip().upper() for s in Path(tickers_file).read_text().split()
                if s.strip() and not s.startswith("#")]
        print(f"Using {len(syms)} tickers from {tickers_file}")
        return pd.DataFrame({"symbol": syms, "name": "", "marketCap": np.nan,
                             "sector": "", "industry": ""})

    df = pd.DataFrame(fetch_stock_rows())
    df["marketCap"] = pd.to_numeric(df["marketCap"], errors="coerce")
    df["price"] = pd.to_numeric(df["lastsale"].str.replace("$", "", regex=False),
                                errors="coerce")
    df = df[df["country"].fillna("").str.contains("United States")]
    df = df[(df["marketCap"] >= MIN_MARKET_CAP) & (df["price"] >= MIN_PRICE)]
    ind = df["industry"].fillna("").str.lower()
    df = df[~ind.apply(lambda s: any(w in s for w in EXCLUDE_INDUSTRY_WORDS))]
    # Skip odd share classes / preferreds like "BRK^A"; convert "BRK/B" -> "BRK-B"
    df["symbol"] = df["symbol"].str.strip()
    # Drop preferreds (^), warrants, units and rights (e.g. OXY.WS, ABC.U, ABC.R)
    df = df[~df["symbol"].str.contains(r"\^|[./](?:WS|W|U|R)$", regex=True)]
    # Class shares: Yahoo uses a dash, e.g. "BRK/B" or "MOG.B" -> "BRK-B", "MOG-B"
    df["symbol"] = df["symbol"].str.replace(r"[./]", "-", regex=True)
    print(f"Universe after cap/price/sector filters: {len(df)} stocks")
    return df[["symbol", "name", "marketCap", "sector", "industry"]].reset_index(drop=True)


def download_prices(symbols, retry=True):
    import yfinance as yf
    # threads=False avoids yfinance's "database is locked" cache error
    data = yf.download(symbols, period=HISTORY, interval="1d", group_by="ticker",
                       auto_adjust=False, threads=False, progress=False)
    out = {}
    for s in symbols:
        try:
            d = data[s] if len(symbols) > 1 else data
            d = d[["Open", "High", "Low", "Close", "Volume"]].dropna()
            if len(d) >= 60:
                out[s] = d
        except KeyError:
            pass
    missing = [s for s in symbols if s not in out]
    if retry and missing:
        print(f"Retrying {len(missing)} tickers that failed...")
        out.update(download_prices(missing, retry=False))
    return out


# ----------------------------------------------------------------------------
# Signal logic (works on one DataFrame with Open/High/Low/Close/Volume)
# ----------------------------------------------------------------------------
def swing_points(d, wing=SWING_WING):
    """Indexes (positions) of swing highs and swing lows."""
    h, l = d["High"].values, d["Low"].values
    highs, lows = [], []
    for i in range(wing, len(d) - wing):
        if h[i] == h[i - wing:i + wing + 1].max():
            highs.append(i)
        if l[i] == l[i - wing:i + wing + 1].min():
            lows.append(i)
    return highs, lows


def find_levels(d, direction):
    """Levels that matter for this direction, as (price, label)."""
    n = len(d)
    hist = d.iloc[: n - 1]           # everything before the signal bar
    levels = []

    # Prior pivots (both swing highs and swing lows act as levels)
    highs, lows = swing_points(hist.iloc[:-2] if len(hist) > 10 else hist)
    for i in highs:
        levels.append((hist["High"].iloc[i], f"pivot high {hist.index[i]:%Y-%m-%d}"))
    for i in lows:
        levels.append((hist["Low"].iloc[i], f"pivot low {hist.index[i]:%Y-%m-%d}"))

    # Fibonacci retracements of the 6-month swing
    w = hist.iloc[-126:]
    hi_i, lo_i = int(np.argmax(w["High"].values)), int(np.argmin(w["Low"].values))
    hi, lo = w["High"].iloc[hi_i], w["Low"].iloc[lo_i]
    if hi > lo:
        for r in FIB_RATIOS:
            if hi_i > lo_i:   # swing up, retracement measured down from the high
                p = hi - (hi - lo) * r
            else:             # swing down, retracement measured up from the low
                p = lo + (hi - lo) * r
            levels.append((p, f"fib {r * 100:.1f}%"))

    # Unfilled gaps in the last 6 months (gap fill = the edge price returns to)
    g = hist.iloc[-126:]
    for i in range(1, len(g)):
        prev, cur = g.iloc[i - 1], g.iloc[i]
        after = g.iloc[i + 1:]
        if cur["Low"] > prev["High"]:          # gap up; fills down to prev high
            if after.empty or after["Low"].min() > prev["High"]:
                levels.append((prev["High"], f"gap up {g.index[i]:%Y-%m-%d}"))
        elif cur["High"] < prev["Low"]:        # gap down; fills up to prev low
            if after.empty or after["High"].max() < prev["Low"]:
                levels.append((prev["Low"], f"gap down {g.index[i]:%Y-%m-%d}"))
    return levels


def analyze(d):
    """Return a dict describing the setup on the last bar, or None."""
    if len(d) < 60:
        return None
    bar, prev = d.iloc[-1], d.iloc[-2]
    rng = bar["High"] - bar["Low"]
    if rng <= 0:
        return None
    body_pct = abs(bar["Close"] - bar["Open"]) / rng
    if body_pct > MAX_BODY_PCT:
        return None

    new_high = bar["High"] > prev["High"]
    new_low = bar["Low"] < prev["Low"]
    if not (new_high or new_low):
        return None  # he skips bars that don't push past the prior day's range

    window = d.iloc[-(PIVOT_LOOKBACK + 1):-1]   # bars before the signal bar
    lo_pos = int(np.argmin(window["Low"].values))
    hi_pos = int(np.argmax(window["High"].values))
    # Move up into the bar -> short; move down -> long.
    if new_high and new_low:   # outside bar: use whichever pivot is older
        direction = "SHORT" if lo_pos < hi_pos else "LONG"
    else:
        direction = "SHORT" if new_high else "LONG"

    if direction == "SHORT":
        # Bar must be the highest point since the pivot low
        pivot_pos = lo_pos
        if bar["High"] < window["High"].iloc[pivot_pos:].max():
            return None
        pivot_price = window["Low"].iloc[pivot_pos]
        test_price = bar["High"]
        move_pct = (bar["High"] / pivot_price - 1) * 100
    else:
        pivot_pos = hi_pos
        if bar["Low"] > window["Low"].iloc[pivot_pos:].min():
            return None
        pivot_price = window["High"].iloc[pivot_pos]
        test_price = bar["Low"]
        move_pct = (bar["Low"] / pivot_price - 1) * 100

    # Count = candles between the pivot and the narrow body bar
    count = len(window) - 1 - pivot_pos
    if count not in LOOSE_COUNTS:
        return None

    hits = [lbl for p, lbl in find_levels(d, direction)
            if abs(test_price - p) / p <= LEVEL_TOLERANCE]
    if not hits:
        return None

    return {
        "date": d.index[-1].strftime("%Y-%m-%d"),
        "direction": direction,
        "count": count,
        "tier": "STRICT" if count in STRICT_COUNTS else "loose",
        "pivot_date": window.index[pivot_pos].strftime("%Y-%m-%d"),
        "move_pct": round(move_pct, 1),
        "body_pct": round(body_pct * 100, 1),
        "close": round(float(bar["Close"]), 2),
        "levels": "; ".join(sorted(set(hits))),
        "n_factors": 2 + min(len(set(hits)), 3),  # bar + count + up to 3 levels
    }


# ----------------------------------------------------------------------------
# Earnings check
# ----------------------------------------------------------------------------
def next_earnings(symbol):
    import yfinance as yf
    try:
        cal = yf.Ticker(symbol).calendar
        dates = cal.get("Earnings Date") if isinstance(cal, dict) else None
        if dates:
            return min(pd.Timestamp(x).date() for x in dates)
    except Exception:
        pass
    return None


def earnings_before_next_open(symbol, signal_date):
    """True if earnings fall on the signal date (after close) or next trading day."""
    e = next_earnings(symbol)
    if e is None:
        return None
    d = pd.Timestamp(signal_date).date()
    nxt = (pd.Timestamp(d) + pd.offsets.BDay(1)).date()
    return d <= e <= nxt



# ----------------------------------------------------------------------------
# Results page (self-contained HTML, Signal Board style)
# ----------------------------------------------------------------------------
PAGE_CSS = """
:root{color-scheme:light dark;--bg:light-dark(#f6f7f9,#0f1319);--card:light-dark(#fff,#171c24);--line:light-dark(#e5e7eb,#2a313c);--ink:light-dark(#1d2433,#e5e7eb);--mute:light-dark(#4b5563,#9ca3af);--up:light-dark(#0a7d3b,#4ade80);--upbg:light-dark(#e7f5ec,#13301f);--dn:light-dark(#c42b2b,#f87171);--dnbg:light-dark(#fbeaea,#3a1a1a);--soft:light-dark(#f1f2f4,#232a35)}
*{box-sizing:border-box;min-width:0}
body{background:var(--bg);color:var(--ink);font:16px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;margin:0}
.wrap{max-width:1240px;margin:0 auto;padding:20px max(5vw,16px) 48px}
.bar{display:flex;align-items:center;gap:12px;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:12px 18px}
.bar b{font-size:18px}.bar span{color:var(--mute);font-size:15px}
.logo{display:flex;gap:3px}.logo i{width:14px;height:22px;border-radius:3px;display:block}
.head{display:flex;flex-wrap:wrap;gap:20px;align-items:end;justify-content:space-between;margin:28px 0 18px}
h1{font-size:clamp(30px,4vw,44px);line-height:1.05;letter-spacing:-.02em;margin:0 0 8px}
.sub{color:var(--mute);margin:0}
.tally{display:flex;gap:10px;flex-wrap:wrap}
.t{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:10px 16px;min-width:96px}
.t div{font-size:13px;color:var(--mute)}.t strong{font-size:28px}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,280px),1fr));gap:16px}
.c{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:18px;display:flex;flex-direction:column;gap:12px}
.top{display:flex;align-items:center;gap:12px}
.dir{width:48px;height:48px;border-radius:12px;display:grid;place-items:center;flex-shrink:0}
.L .dir{background:var(--upbg);color:var(--up)}.S .dir{background:var(--dnbg);color:var(--dn)}
.sym{font-size:22px;font-weight:700;line-height:1.1;color:inherit;text-decoration:none}
.dl{font-size:14px;font-weight:600}.L .dl{color:var(--up)}.S .dl{color:var(--dn)}
.tier{margin-left:auto;font-size:13px;padding:3px 10px;border-radius:99px;background:var(--soft);color:var(--mute)}
.tier.st{background:var(--ink);color:var(--bg)}
.meter{display:grid;grid-template-columns:repeat(15,1fr);gap:3px}
.meter i{height:10px;border-radius:2px;background:var(--soft)}.meter i.on{background:var(--mute)}
.L .meter i.at{background:var(--up)}.S .meter i.at{background:var(--dn)}
.ml{display:flex;justify-content:space-between;font-size:13px;color:var(--mute)}
.lv{font-size:14px;background:var(--soft);border-radius:8px;padding:8px 10px}
.nums{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;font-size:13px;color:var(--mute)}
.nums b{display:block;font-size:16px;color:var(--ink)}
.warn{font-size:13px;color:var(--dn)}
.empty{background:var(--card);border:1px dashed var(--line);border-radius:12px;padding:32px;text-align:center;color:var(--mute)}
.fine{font-size:13px;color:var(--mute);margin-top:20px}
"""


def write_html(rows, scan_date, n_scanned, path):
    from html import escape as e
    cards = []
    for r in rows:
        L = r["direction"] == "LONG"
        n = int(r["count"])
        st = r["tier"] == "STRICT"
        cells = "".join(f'<i class="{"at" if i == n else "on" if i < n else ""}"></i>'
                        for i in range(1, 16))
        arrow = "M5 15l7-7 7 7" if L else "M5 9l7 7 7-7"
        warn = ('<div class="warn">Earnings date unknown, check before trading</div>'
                if str(r.get("earnings_check", "")).startswith("unknown") else "")
        sym = e(str(r["symbol"]))
        cards.append(f"""<article class="c {'L' if L else 'S'}">
<div class="top"><div class="dir"><svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="{arrow}"/></svg></div>
<div><a class="sym" href="https://www.tradingview.com/chart/?symbol={sym}" target="_blank">{sym}</a><div class="dl">{'Long, bounce setup' if L else 'Short, pullback setup'}</div></div>
<span class="tier {'st' if st else ''}">{'Strict' if st else 'Loose'}</span></div>
<div><div class="meter" role="img" aria-label="Time count {n}">{cells}</div>
<div class="ml"><span>Pivot {e(str(r['pivot_date']))}</span><span>Count <b>{n}</b></span></div></div>
<div class="lv">{e(str(r['levels']))}</div>
<div class="nums"><div>Close<b>${r['close']}</b></div><div>Move in<b>{r['move_pct']}%</b></div><div>Factors<b>{r['n_factors']}</b></div></div>
{warn}</article>""")
    nL = sum(r["direction"] == "LONG" for r in rows)
    nS = len(rows) - nL
    nT = sum(r["tier"] == "STRICT" for r in rows)
    body = ("".join(cards) if cards else
            '<div class="empty">No Sleeper Hold setups today. That happens on quiet days.</div>')
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Sleeper Hold {scan_date}</title><style>{PAGE_CSS}</style></head><body><div class="wrap">
<div class="bar"><div class="logo" aria-hidden="true"><i style="background:var(--up)"></i><i style="background:var(--dn)"></i></div><b>Signal Board</b><span>Sleeper Hold scanner</span></div>
<div class="head"><div><h1>Sleeper Hold setups for {scan_date}</h1>
<p class="sub">{n_scanned} US stocks scanned. Click a ticker to open its chart.</p></div>
<div class="tally"><div class="t"><div>Long</div><strong style="color:var(--up)">{nL}</strong></div>
<div class="t"><div>Short</div><strong style="color:var(--dn)">{nS}</strong></div>
<div class="t"><div>Strict (7 or 14)</div><strong>{nT}</strong></div></div></div>
<div class="grid">{body}</div>
<p class="fine">Candidates only. Check trend lines and earnings on the chart. Not financial advice.</p>
</div></body></html>"""
    Path(path).write_text(page, encoding="utf-8")

# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Sleeper Hold daily scanner")
    ap.add_argument("--tickers", help="optional text file of tickers to scan instead "
                                      "of the automatic US universe")
    ap.add_argument("--strict", action="store_true", help="only show counts of 7 and 14")
    ap.add_argument("--outdir", default=".", help="folder for the results CSV")
    ap.add_argument("--no-open", action="store_true", help="don't open the results page")
    ap.add_argument("--json", help="also save results as JSON here (for the web page)")
    args = ap.parse_args()

    now_et = pd.Timestamp.now(tz="America/New_York")
    market_closed = now_et.hour >= 16 or now_et.weekday() >= 5

    uni = load_universe(args.tickers)
    syms = uni["symbol"].tolist()
    print(f"Downloading daily prices for {len(syms)} stocks...")
    prices = download_prices(syms)

    results = []
    for s, d in prices.items():
        if not market_closed and d.index[-1].date() == now_et.date():
            d = d.iloc[:-1]   # today's candle is still forming; ignore it
        avg_vol = d["Volume"].iloc[-90:].mean()
        if avg_vol < MIN_AVG_VOLUME or d["Close"].iloc[-1] < MIN_PRICE:
            continue
        r = analyze(d)
        if r and (not args.strict or r["tier"] == "STRICT"):
            r["symbol"] = s
            r["avg_vol_90d_M"] = round(avg_vol / 1e6, 1)
            results.append(r)

    # Earnings filter (only looked up for the few candidates)
    kept = []
    for r in results:
        e = earnings_before_next_open(r["symbol"], r["date"])
        if e is True:
            print(f"  skipped {r['symbol']}: earnings before next open")
            continue
        r["earnings_check"] = "ok" if e is False else "unknown - check manually"
        kept.append(r)

    if not market_closed:
        print("\nNote: the market is still open, so this used yesterday's candle.")

    cols = ["symbol", "direction", "tier", "count", "levels", "n_factors", "close",
            "move_pct", "body_pct", "pivot_date", "date", "avg_vol_90d_M",
            "earnings_check"]
    html_path = Path(args.outdir) / "Sleeper Hold Results.html"
    scan_date = kept[0]["date"] if kept else now_et.strftime("%Y-%m-%d")
    if not kept:
        print("\nNo Sleeper Hold candidates today.")
        write_html([], scan_date, len(prices), html_path)
    else:
        out = pd.DataFrame(kept)[cols].sort_values(
            ["tier", "n_factors", "count"], ascending=[True, False, True])
        path = Path(args.outdir) / f"sleeper_results_{scan_date}.csv"
        out.to_csv(path, index=False)
        pd.set_option("display.width", 200, "display.max_colwidth", 60)
        print(f"\n{len(out)} candidates:\n")
        print(out.to_string(index=False))
        print(f"\nSaved to {path.resolve()}")
        write_html(out.to_dict("records"), scan_date, len(prices), html_path)
    if args.json:
        import json
        recs = (out.fillna("").to_dict("records") if kept else [])
        Path(args.json).write_text(json.dumps({
            "scan_date": scan_date, "n_scanned": len(prices),
            "generated": pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d %I:%M %p ET"),
            "rows": recs}, indent=1, default=str), encoding="utf-8")
        print(f"JSON saved to {args.json}")
    if not args.no_open:
        import webbrowser
        webbrowser.open(html_path.resolve().as_uri())
    print(f"Results page: {html_path.resolve()}")

if __name__ == "__main__":
    sys.exit(main())

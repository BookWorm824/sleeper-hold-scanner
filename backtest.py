"""Backtest: check what past Sleeper Hold picks did after they were flagged.

Reads every saved results/*.csv, looks up prices since each pick's signal day,
and writes docs/backtest.json for the page's side panel.

A pick "went right" if price moved the flagged way: up for LONG, down for SHORT.
Target and stop follow the rule set: ~3% target, stop on a close 8% against.
"""
import argparse
import glob
import json
import os
from datetime import datetime, timedelta

import pandas as pd

TARGET_PCT = 3.0
STOP_PCT = 8.0
HOLD_DAYS = 5          # "a week later" = 5 trading days after the signal day
LOOKBACK_DAYS = 10     # how many trading days of past signals to show


def load_signals(results_dir):
    frames = []
    for f in sorted(glob.glob(os.path.join(results_dir, "*.csv"))):
        try:
            frames.append(pd.read_csv(f))
        except Exception:
            pass
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["symbol", "date", "direction", "close"])
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.drop_duplicates(subset=["symbol", "date", "direction"], keep="last")
    return df


def download_prices(symbols, start):
    import yfinance as yf
    data = yf.download(symbols, start=start, interval="1d", group_by="ticker",
                       auto_adjust=False, threads=False, progress=False)
    out = {}
    for s in symbols:
        try:
            d = data[s] if len(symbols) > 1 else data
            d = d[["High", "Low", "Close"]].dropna()
            d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
            if len(d):
                out[s] = d
        except KeyError:
            pass
    return out


def score(row, d):
    """Score one pick against its price history d (High/Low/Close by date)."""
    long_ = row["direction"] == "LONG"
    sign = 1 if long_ else -1
    entry = float(row["close"])
    after = d[d.index > row["date"]]
    days = len(after)
    res = {
        "symbol": row["symbol"], "direction": row["direction"],
        "tier": row.get("tier", ""), "date": row["date"].strftime("%Y-%m-%d"),
        "entry": round(entry, 2), "days": days,
    }
    if days == 0:
        return None
    now = float(after["Close"].iloc[-1])
    res["now"] = round(now, 2)
    res["ret_pct"] = round(sign * (now / entry - 1) * 100, 2)
    if days >= HOLD_DAYS:
        c5 = float(after["Close"].iloc[HOLD_DAYS - 1])
        res["ret5_pct"] = round(sign * (c5 / entry - 1) * 100, 2)
    # Best and worst point along the way (intraday), in the flagged direction
    fav = after["High"] if long_ else after["Low"]
    adv = after["Low"] if long_ else after["High"]
    res["best_pct"] = round(max(sign * (fav / entry - 1) * 100), 2)
    res["worst_pct"] = round(min(sign * (adv / entry - 1) * 100), 2)
    # Which came first: target touched, or a close 8% against
    outcome = "open"
    for _, b in after.iterrows():
        hit = sign * ((b["High"] if long_ else b["Low"]) / entry - 1) * 100 >= TARGET_PCT
        stop = sign * (b["Close"] / entry - 1) * 100 <= -STOP_PCT
        if hit:
            outcome = "target"
            break
        if stop:
            outcome = "stop"
            break
    res["outcome"] = outcome
    return res


def summarize(picks):
    def block(ps, key):
        ps = [p for p in ps if key in p]
        if not ps:
            return {"n": 0}
        right = sum(1 for p in ps if p[key] > 0)
        return {"n": len(ps), "right": right,
                "accuracy": round(100 * right / len(ps)),
                "avg_pct": round(sum(p[key] for p in ps) / len(ps), 2),
                "targets": sum(1 for p in ps if p.get("outcome") == "target"),
                "stops": sum(1 for p in ps if p.get("outcome") == "stop")}
    return {"week": block(picks, "ret5_pct"), "now": block(picks, "ret_pct")}


def run(results_dir, out_path, prices=None):
    sig = load_signals(results_dir)
    out = {"generated": datetime.now().strftime("%Y-%m-%d"),
           "target_pct": TARGET_PCT, "stop_pct": STOP_PCT, "hold_days": HOLD_DAYS,
           "picks": [], "summary": summarize([])}
    if not sig.empty:
        dates = sorted(sig["date"].unique())
        # Skip the newest scan day (no days after it yet); show the ones before it
        keep = dates[-(LOOKBACK_DAYS + 1):]
        sig = sig[sig["date"].isin(keep)]
        if prices is None:
            start = (min(keep) - timedelta(days=3)).strftime("%Y-%m-%d")
            prices = download_prices(sorted(sig["symbol"].unique()), start)
        picks = []
        for _, r in sig.iterrows():
            d = prices.get(r["symbol"])
            if d is None:
                continue
            p = score(r, d)
            if p:
                picks.append(p)
        picks.sort(key=lambda p: (p["date"], p["symbol"]), reverse=True)
        out["picks"] = picks
        out["summary"] = summarize(picks)
    with open(out_path, "w") as f:
        json.dump(out, f, indent=1)
    s = out["summary"]["week"]
    print(f"Backtest: {len(out['picks'])} picks; 5-day accuracy "
          f"{s.get('accuracy', '-')}% over {s['n']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="docs/backtest.json")
    a = ap.parse_args()
    run(a.results, a.out)

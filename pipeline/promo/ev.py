"""
Alpha Lines - promo value check (2026-12-31).

Why this exists. Through December every test says DraftKings' soccer prices in our four leagues are fair
against our model and against Pinnacle:
  - Test A (1X2, v9 vs DraftKings, 172 matches): -0.0015 log loss, 95% -0.016 to +0.015.
  - Test 1 (side lines, 1,686 lines / 214 matches): +0.0000, 95% -0.0015 to +0.0017.
  - P1 (DraftKings beats Pinnacle fair by 2%+): 0 candidates in 222 matches.
So a plain bet pays DraftKings' margin (~5.6% on a moneyline, more per parlay leg). A promo boost is the
one thing that can push the expected value above zero, and only when the boost beats the margin the legs
carry. This script prices that honestly with the fairest free probability we have:
  - 1X2 legs: Pinnacle's latest pre-kickoff moneyline, Shin de-vig (pulled with DraftKings at no extra
    credit, data/odds/sharp.csv). Falls back to DraftKings' own Shin de-vig when Pinnacle is missing.
  - other markets: DraftKings' own Shin de-vig (Test 1 shows the model adds nothing over it).
Parlay legs are treated as independent, which is right for legs from different matches and WRONG for a
same-game parlay; SGP legs are refused rather than mispriced.

Usage (from the repo root):
  python -m pipeline.promo.ev scan  --boost 0.25 --legs 3 --min-odds 5.0
  python -m pipeline.promo.ev check --boost 0.25 --leg "Arsenal" --leg "Paris SG" --leg "Barcelona"
  python -m pipeline.promo.ev check --boost 0.50 --leg "Chelsea=2.40"      # your slip's price

Read-only: writes nothing. Paper analysis, not a recommendation to bet.
"""
from __future__ import annotations
import argparse, itertools, math, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))
from v5 import market as M  # noqa: E402

ODDS = ROOT / "data" / "odds"


def _latest_h2h(path: Path, now: datetime, book: str | None = None) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    s = pd.read_csv(path, dtype={"point": str})
    s = s[s.market == "h2h"]
    if book:
        s = s[s.bookmaker == book]
    ko = pd.to_datetime(s.commence, utc=True)
    pulled = pd.to_datetime(s.pulled_at, utc=True)
    s = s[(ko > now) & (pulled <= now)].copy()
    if s.empty:
        return s
    s["pulled"] = pd.to_datetime(s.pulled_at, utc=True)
    last = s.groupby("event_id").pulled.transform("max")
    return s[s.pulled == last]


def _three_way(rows: pd.DataFrame):
    """rows: one event's h2h outcomes from one pull -> {'home','draw','away'} prices, or None."""
    r = rows.iloc[0]
    out = {}
    for o in rows.itertuples():
        side = "home" if o.outcome == r.home else "away" if o.outcome == r.away else "draw" if o.outcome == "Draw" else None
        if side:
            out[side] = float(o.price)
    return out if len(out) == 3 else None


def board(now: datetime | None = None) -> pd.DataFrame:
    """Every upcoming 1X2 selection with DraftKings' price and a fair probability."""
    now = now or datetime.now(timezone.utc)
    dk = _latest_h2h(ODDS / "snapshots.csv", now, "draftkings")
    pin = _latest_h2h(ODDS / "sharp.csv", now, "pinnacle")
    rows = []
    for eid, e in dk.groupby("event_id"):
        d = _three_way(e)
        if not d:
            continue
        p_src, fair = "DraftKings", None
        pe = pin[pin.event_id == eid] if len(pin) else pin
        if len(pe):
            pp = _three_way(pe)
            if pp:
                fair = dict(zip(("home", "draw", "away"), M.shin([pp["home"], pp["draw"], pp["away"]])))
                p_src = "Pinnacle"
        if fair is None:
            fair = dict(zip(("home", "draw", "away"), M.shin([d["home"], d["draw"], d["away"]])))
        h = e.iloc[0]
        for side in ("home", "draw", "away"):
            team = h.home if side == "home" else h.away if side == "away" else "Draw"
            rows.append(dict(event_id=eid, comp=h.comp, kickoff=h.commence, match=f"{h.home} v {h.away}",
                             side=side, pick=f"{team} to win" if side != "draw" else "Draw",
                             dk_price=d[side], fair_p=float(fair[side]), fair_from=p_src))
    b = pd.DataFrame(rows)
    if len(b):
        b["ev"] = b.fair_p * b.dk_price - 1
    return b


def boosted_ev(prices, probs, boost: float) -> dict:
    """Independent legs. boost is the profit boost as a fraction (0.25 = +25% on winnings)."""
    D = float(np.prod(prices))
    P = float(np.prod(probs))
    plain = P * D - 1
    boosted = P * (1 + (D - 1) * (1 + boost)) - 1
    # boost that makes EV exactly 0: P*(1 + (D-1)(1+b)) = 1
    be = (1 / P - 1) / (D - 1) - 1 if D > 1 else math.inf
    return dict(odds=D, american=_american(D), p=P, ev_plain=plain, ev_boosted=boosted, breakeven_boost=be,
                boosted_odds=1 + (D - 1) * (1 + boost))


def _american(d: float) -> str:
    return f"+{round((d - 1) * 100)}" if d >= 2 else f"-{round(100 / (d - 1))}"


def scan(b: pd.DataFrame, boost: float, legs: int, min_odds: float, top: int = 18, show: int = 5):
    """Best parlays of `legs` legs from different matches with combined DK odds >= min_odds."""
    # pool: the legs whose own EV is least negative, i.e. that carry the least margin
    pool = b.sort_values("ev", ascending=False).head(top)
    best = []
    for combo in itertools.combinations(pool.itertuples(), legs):
        if len({c.event_id for c in combo}) < legs:
            continue
        r = boosted_ev([c.dk_price for c in combo], [c.fair_p for c in combo], boost)
        if r["odds"] < min_odds:
            continue
        best.append((r["ev_boosted"], combo, r))
    best.sort(key=lambda x: -x[0])
    return best[:show]


def _find(b: pd.DataFrame, text: str):
    name, _, price = text.partition("=")
    name = name.strip().lower()
    if name.startswith("draw "):   # "draw arsenal" -> the draw in Arsenal's match
        team = name[5:].strip()
        hit = b[(b.side == "draw") & b.match.str.lower().str.contains(team, regex=False)]
    else:
        hit = b[(b.side != "draw") & b.pick.str.lower().str.contains(name, regex=False)]
    if hit.empty:
        raise SystemExit(f"no upcoming 1X2 selection matches '{name}'")
    if len(hit) > 1:
        raise SystemExit(f"'{name}' is ambiguous: " + "; ".join(hit.pick + " (" + hit.match + ")"))
    row = hit.iloc[0].copy()
    if price:
        row["dk_price"] = float(price)
    return row


def _pct(x):
    return f"{x * 100:+.1f}%"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["scan", "check", "board"])
    ap.add_argument("--boost", type=float, default=0.0, help="profit boost as a fraction, 0.25 = +25%%")
    ap.add_argument("--legs", type=int, default=3)
    ap.add_argument("--min-odds", type=float, default=1.0, help="promo's minimum combined decimal odds")
    ap.add_argument("--leg", action="append", default=[], help='team name, optionally "=price" from your slip')
    a = ap.parse_args(argv)
    b = board()
    if b.empty:
        print("No upcoming DraftKings 1X2 prices in data/odds/snapshots.csv.")
        return
    if a.cmd == "board":
        print(b.sort_values("ev", ascending=False)[["kickoff", "match", "pick", "dk_price", "fair_p", "fair_from", "ev"]]
              .to_string(index=False))
        return
    if a.cmd == "check":
        rows = [_find(b, t) for t in a.leg]
        if len({r.event_id for r in rows}) < len(rows):
            raise SystemExit("Two legs are from the same match (a same-game parlay). Legs in one match are "
                             "correlated, so this check would misprice it; it refuses instead.")
        r = boosted_ev([x.dk_price for x in rows], [x.fair_p for x in rows], a.boost)
        for x in rows:
            print(f"  {x.pick:32s} {x.match:40s} DK {x.dk_price:5.2f}  fair {x.fair_p:.3f} ({x.fair_from})  "
                  f"leg EV {_pct(x.fair_p * x.dk_price - 1)}")
        print(f"\nCombined {r['odds']:.2f} ({r['american']}), boosted to {r['boosted_odds']:.2f}; fair chance {r['p']:.3f}")
        print(f"EV without boost {_pct(r['ev_plain'])}  |  with +{a.boost:.0%} boost {_pct(r['ev_boosted'])}  |  "
              f"boost needed to break even: {r['breakeven_boost']:+.0%}")
        return
    res = scan(b, a.boost, a.legs, a.min_odds)
    if not res:
        print("No combination meets the minimum odds.")
        return
    print(f"Best {a.legs}-leg parlays, combined odds >= {a.min_odds}, boost +{a.boost:.0%} (different matches only):\n")
    for ev, combo, r in res:
        print(f"EV {_pct(ev)} boosted ({_pct(r['ev_plain'])} plain) · {r['odds']:.2f} ({r['american']}) · fair chance {r['p']:.3f}")
        for c in combo:
            print(f"    {c.pick:32s} {c.match:40s} DK {c.dk_price:5.2f}  fair {c.fair_p:.3f} ({c.fair_from})")
        print()


if __name__ == "__main__":
    main()

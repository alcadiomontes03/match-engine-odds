# Amendment to the forward tests (2026-12-31)

Decided by Alcadio on 2026-12-31, after the statistical check in `data/research/reports` (research-6) and
`claude/current/stats-check-2026-12-31.md`. This amends `docs/prereg-forward-2026-11.md` (Test B, rule S1),
`docs/prereg-forward-2026-11b.md` (Test A) and `docs/prereg-sharp-2026-11-01.md` (P1, F1). It is written
before any match under the new settings has kicked off (first affected kickoff: 2027-01-01 20:00 UTC).

## 1. Rule S1 (Test B) is closed
- **Status at close:** 132 matches decided, 5 picks, all graded, 0 won. Every pick had CLV; mean CLV
  −0.0577 (95% −0.0671 to −0.0496). The pre-registered looks (100, 200, 400 picks with CLV) were never
  reached, so this is **not** a registered stop or a registered pass. It is a closure by the owner.
- **Why:** at 5 picks in 132 matches, the first look (100 picks) was about two seasons away, at roughly
  110 side-market credits a week. All 5 picks came from one model lean (section 3), not from information.
- `data/picks/s1.csv` stays as recorded; `pipeline/picks/s1.py` is kept but no longer runs.

## 2. Credits move from side markets to moneyline snapshots
- **Stopped:** DraftKings BTTS and alternate spreads per match.
- **Kept:** DraftKings alternate totals per match (1 credit), so the market-anchored grid stays anchored to
  the main total, and Test 1 keeps gaining totals lines.
- **Added:** DraftKings + Pinnacle moneyline pulled once inside each of 480, 180 and 65 minutes before
  kickoff (was: 480 and 65). Each bulk call bills 1 credit for both books.
- Expected cost: about 37 (totals) + 45 (moneyline) + 4 (weekly) credits a week, against about 110 + 30 + 4 before.

## 3. Model v9.1: BTTS calibration of the market-anchored grid
- **Finding:** on every non-anchor BTTS line (214 lines, Oct–Dec), the grid priced BTTS No +1.7 points above
  DraftKings (95% +1.5 to +1.8). Totals showed no lean (0.569 vs 0.569).
- **Fix:** P(BTTS Yes) = logistic(logit(grid BTTS) + 0.0713). The constant was fitted on Oct–Nov lines only
  (121). On December (93 lines, not used in the fit) the lean went from +1.64 to −0.06 points and BTTS log loss
  from 0.64839 to 0.64420 (DraftKings 0.64811). Per-league fits: D1 0.063, E0 0.071, F1 0.070, SP1 0.074.
- Only BTTS changes. 1X2, totals and spreads come out of the grid exactly as before. Code:
  `pipeline/v5/market.py` (`BTTS_LOGIT_SHIFT`, `btts_yes`), `pipeline/v6/research.py` (research-7), and the
  dashboard's `mktPred()`.
- Rows in `data/research/lines.csv` recorded before research-7 keep their uncalibrated `model_p_a`; the lean
  table in the weekly report splits the two eras.

## 4. What stays as registered
- **Test A** (v9 1X2 vs DraftKings): unchanged. The 1X2 grid is untouched by v9.1.
- **P1 / F1** (DraftKings vs Pinnacle): unchanged rule, endpoints and looks. The extra 180-minute snapshot
  gives more bet-time prices; bet time stays defined as in the registration.
- **Test 1:** BTTS and spread lines stop accruing (sample frozen at the 2026-12-22 record). Totals lines keep
  accruing under unchanged pricing. The end-of-season look is reported for totals alone as well as pooled.

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pipeline.promo.ev import boosted_ev  # noqa: E402


def test_fair_even_money_no_boost_is_zero_ev():
    r = boosted_ev([2.0], [0.5], 0.0)
    assert abs(r["ev_plain"]) < 1e-12 and abs(r["ev_boosted"]) < 1e-12
    assert abs(r["breakeven_boost"]) < 1e-12


def test_boost_applies_to_profit_only():
    # 2.0 fair, +50% boost -> pays 2.5, EV = 0.5*2.5 - 1 = +25%
    r = boosted_ev([2.0], [0.5], 0.5)
    assert math.isclose(r["boosted_odds"], 2.5)
    assert math.isclose(r["ev_boosted"], 0.25)


def test_parlay_multiplies_independent_legs_and_breakeven_solves_zero():
    r = boosted_ev([1.9, 1.9, 1.9], [0.5, 0.5, 0.5], 0.0)
    assert math.isclose(r["odds"], 1.9 ** 3) and math.isclose(r["p"], 0.125)
    be = boosted_ev([1.9, 1.9, 1.9], [0.5, 0.5, 0.5], r["breakeven_boost"])
    assert abs(be["ev_boosted"]) < 1e-9


def test_btts_calibration_shifts_yes_up_and_inverts():
    from pipeline.v5 import market as M
    G = M.grid(1.4, 1.1)
    raw, cal = M.btts_yes(G, calibrated=False), M.btts_yes(G)
    assert cal > raw and abs(cal - raw) < 0.03          # small shift toward Yes (BTTS No was over-priced)
    assert abs(M.btts_raw_target(cal) - raw) < 1e-9     # the anchor inversion undoes it exactly

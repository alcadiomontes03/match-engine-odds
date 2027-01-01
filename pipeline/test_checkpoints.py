import importlib, os, sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def _mod(cps):
    os.environ["LATE_CHECKPOINTS"] = cps
    import capture_odds
    return importlib.reload(capture_odds)


def _ev(now, mins):
    return {"id": "e1", "commence_time": (now + timedelta(minutes=mins)).strftime("%Y-%m-%dT%H:%M:%SZ")}


def test_three_windows_pull_once_each():
    C = _mod("480,180,65")
    now = datetime(2027, 1, 2, 12, tzinfo=timezone.utc)
    st = {}
    assert C.due_late([_ev(now, 400)], st, now)              # inside 480
    st["e1"] = {"late": "x", "late_cp": [480]}
    assert not C.due_late([_ev(now, 300)], st, now)          # still the 480 window
    assert C.due_late([_ev(now, 170)], st, now)              # 180 window
    st["e1"]["late_cp"] = [480, 180]
    assert not C.due_late([_ev(now, 100)], st, now)
    assert C.due_late([_ev(now, 60)], st, now)               # team-news window
    st["e1"]["late_final"] = True
    assert not C.due_late([_ev(now, 30)], st, now)


def test_default_matches_old_two_pull_rule_and_legacy_state():
    C = _mod("")
    assert C.LATE_CHECKPOINTS == [480, 65]
    now = datetime(2027, 1, 2, 12, tzinfo=timezone.utc)
    st = {"e1": {"late": "x"}}                                  # state written before late_cp existed
    assert not C.due_late([_ev(now, 170)], st, now)
    assert C.due_late([_ev(now, 60)], st, now)


def test_landing_late_skips_missed_windows():
    C = _mod("480,180,65")
    now = datetime(2027, 1, 2, 12, tzinfo=timezone.utc)
    st = {"e1": {"late": "x", "late_cp": [65]}}
    assert not C.due_late([_ev(now, 40)], st, now)
    os.environ.pop("LATE_CHECKPOINTS", None)

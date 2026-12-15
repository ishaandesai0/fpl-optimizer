"""Offline checks for test_priorweight.py — no network, synthetic league."""
import io
import random
import sys
from contextlib import redirect_stdout

import projections as P
import ratings as R
import test_priorweight as T

# --- pure pieces -------------------------------------------------------------
hist = [
    {"round": 1, "minutes": 90, "starts": 1, "expected_goals": "0.50", "bps": 20,
     "total_points": 6, "value": 70, "selected": 1000, "fixture": 1, "was_home": True},
    {"round": 2, "minutes": 0, "starts": 0, "total_points": 0, "value": 70,
     "selected": 900, "fixture": 2, "was_home": False},
    # double gameweek 3
    {"round": 3, "minutes": 90, "starts": 1, "expected_goals": "0.20",
     "total_points": 2, "value": 71, "selected": 950, "fixture": 3, "was_home": True},
    {"round": 3, "minutes": 30, "starts": 0, "expected_goals": "0.10",
     "total_points": 1, "value": 71, "selected": 950, "fixture": 4, "was_home": False},
    {"round": 4, "minutes": 90, "starts": 1, "total_points": 9, "value": 72,
     "selected": 1200, "fixture": 5, "was_home": True},
]
rounds = T.by_round(hist)
assert rounds[3]["minutes"] == 120 and len(rounds[3]["fixtures"]) == 2
assert abs(rounds[3]["expected_goals"] - 0.30) < 1e-9

e = {"id": 7, "web_name": "X", "element_type": P.MID, "now_cost": 99}
s = T.snapshot(e, rounds, 4, team=1)
# only rounds 1-3 count, at the price he had in round 4 — not today's 9.9
assert s["minutes"] == 210 and s["starts"] == 2, s
assert abs(s["expected_goals"] - 0.80) < 1e-9
assert s["now_cost"] == 72 and "total_points" not in s
# round 4's own stats never leak into the snapshot for round 4
assert T.snapshot(e, rounds, 1, team=1)["minutes"] == 0

assert T.is_regular(rounds, 4)            # 2 starts in 4 games
assert not T.is_regular(rounds, 2)        # too few games to judge
assert T.missed_before({"missed": [2, 4]}, rounds, 4) == 1   # 4 is not before 4
assert T.missed_before({"missed": [1]}, rounds, 4) == 0      # he played GW1

assert abs(T.spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1.0) < 1e-12
assert abs(T.spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1.0) < 1e-12

a = [((1, 1), 1.0), ((1, 1), 1.0), ((2, 1), 1.0)]
b = [((1, 1), 2.0), ((1, 1), 2.0), ((2, 1), 2.0)]
lo, hi = T.cluster_bootstrap(a, b, trials=200)
assert abs(lo + 1.0) < 1e-9 and abs(hi + 1.0) < 1e-9

# --- whole run on a synthetic league ------------------------------------------
rng = random.Random(1)
team_ids = [1, 2, 3, 4]
fixtures, fid = [], 0
for gw in range(1, 11):
    pairs = [(1, 2), (3, 4)] if gw % 2 else [(1, 3), (2, 4)]
    for h, a_ in pairs:
        fid += 1
        fixtures.append({"id": fid, "event": gw, "team_h": h, "team_a": a_,
                         "team_h_score": rng.randint(0, 3),
                         "team_a_score": rng.randint(0, 3), "stats": []})

elements, histories = [], {}
pid = 0
for tid in team_ids:
    for pos in (P.GKP, P.DEF, P.DEF, P.MID, P.MID, P.FWD):
        pid += 1
        elements.append({"id": pid, "web_name": f"p{pid}", "element_type": pos,
                         "team": tid, "now_cost": 50 + pid})
        rows = []
        for f in fixtures:
            if tid not in (f["team_h"], f["team_a"]):
                continue
            plays = rng.random() < 0.8
            rows.append({"round": f["event"], "fixture": f["id"],
                         "was_home": f["team_h"] == tid,
                         "minutes": 90 if plays else 0, "starts": int(plays),
                         "expected_goals": f"{rng.random() * 0.4:.2f}",
                         "expected_assists": f"{rng.random() * 0.2:.2f}",
                         "defensive_contribution": rng.randint(0, 12),
                         "bps": rng.randint(0, 35), "saves": 3 if pos == P.GKP else 0,
                         "yellow_cards": 0, "total_points": rng.randint(0, 10) if plays else 0,
                         "value": 50 + pid, "selected": 1000})
        histories[pid] = rows

boot = {"teams": [{"id": t, "short_name": f"T{t}", "strength": 3} for t in team_ids],
        "elements": elements}


def fake_get(path, fname, **kw):
    if path.startswith("bootstrap"):
        return boot
    if path.startswith("fixtures"):
        return fixtures
    return {"history": histories[int(path.split("/")[1])], "history_past": []}


saved = (P._get, R.load_results_csv, R.tier_prior, P.prior_strength)
P._get = fake_get
R.load_results_csv = lambda *a, **k: []
R.tier_prior = lambda teams: {t: (1.0, 1.0) for t in teams}
sys.argv = ["test_priorweight.py", "--results-csv", "none.csv", "--start-gw", "5",
            "--lambdas", "0.5,1,2", "--priors", "", "--availability", ""]
out = io.StringIO()
try:
    with redirect_stdout(out):
        T.main()
finally:
    P._get, R.load_results_csv, R.tier_prior, restored = saved
text = out.getvalue()
assert P.prior_strength is restored, "prior_strength was not restored"
assert "<- current" in text and "GW5:" in text and "GW10:" in text, text
for lam in ("0.5", "1", "2"):
    assert any(line.strip().startswith(lam + " ") for line in text.splitlines()), lam

# lambda must actually change the projections — otherwise the test measures nothing
lines = [l for l in text.splitlines() if l.strip()[:3] in ("0.5", "1  ", "2  ")]
assert len({l.split()[1] for l in lines}) > 1, "every lambda gave the same MSE"


# each scope runs, and rates-only differs from all
def run(extra):
    P._get = fake_get
    R.load_results_csv = lambda *a, **k: []
    R.tier_prior = lambda teams: {t: (1.0, 1.0) for t in teams}
    sys.argv = ["test_priorweight.py", "--results-csv", "x", "--start-gw", "5",
                "--lambdas", "0.5,1", "--priors", ""] + extra
    buf = io.StringIO()
    try:
        with redirect_stdout(buf):
            T.main()
    finally:
        P._get, R.load_results_csv, R.tier_prior = saved[0], saved[1], saved[2]
    assert P.prior_strength is saved[3]
    return [l for l in buf.getvalue().splitlines() if l.strip().startswith("0.5 ")][0]

import json, os, tempfile
r_all = run(["--availability", "", "--scope", "all"])
r_rates = run(["--availability", "", "--scope", "rates"])
r_mins = run(["--availability", "", "--scope", "minutes"])
assert r_all != r_rates and r_all != r_mins, (r_all, r_rates, r_mins)

# a listed absence zeroes that player's projection for that gameweek
tmp = os.path.join(tempfile.mkdtemp(), "avail.json")
json.dump({"players": {"1": {"missed": [6, 7]}}}, open(tmp, "w"))
r_av = run(["--availability", tmp, "--scope", "all"])
assert r_av != r_all, "availability entry had no effect"

print("test_priorweight_unit: all checks passed")

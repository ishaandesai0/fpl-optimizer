"""Offline checks for absences.py — no network."""
import absences as A


def hist(mins_by_gw, out_by_gw=None, val_by_gw=None):
    h = []
    for gw, m in mins_by_gw.items():
        h.append({"round": gw, "minutes": m,
                  "transfers_out": (out_by_gw or {}).get(gw, 1000),
                  "value": (val_by_gw or {}).get(gw, 80)})
    return h


# Mateta shape: injured GW2-6 (heavy selling, price drop), back, then a second
# gap GW9-12 that is also injury-shaped, then playing again.
mins = {g: 90 for g in range(1, 16)}
for g in list(range(2, 7)) + list(range(9, 13)):
    mins[g] = 0
outs = {g: (30000 if 2 <= g <= 6 else 4000 if 9 <= g <= 12 else 1000)
        for g in range(1, 16)}
vals = {g: 80 for g in range(1, 16)}
vals.update({2: 80, 6: 78, 9: 78, 12: 77})
runs, rounds, played = A.detect_runs(hist(mins, outs, vals), 3)
assert [(r["start"], r["end"]) for r in runs] == [(2, 6), (9, 12)], runs
assert all(r["shape"] == "injury" for r in runs), runs

# the old entry only had the first run -> second is new and addable
covered, add, bench = A.assess(runs, [2, 3, 4, 5, 6])
assert [(r["start"], r["end"]) for r in covered] == [(2, 6)]
assert [(r["start"], r["end"]) for r in add] == [(9, 12)]
assert not bench

# a benching: zeros with normal selling and a flat price is NOT added
mins_b = {g: 90 for g in range(1, 12)}
for g in (4, 5, 6, 7):
    mins_b[g] = 0
runs_b, _, _ = A.detect_runs(hist(mins_b), 3)
assert len(runs_b) == 1 and runs_b[0]["shape"] == "bench?", runs_b
_, add_b, bench_b = A.assess(runs_b, [])
assert not add_b and len(bench_b) == 1

# ongoing absence (zeros to the end) is never proposed
mins_o = {g: 90 for g in range(1, 10)}
for g in (7, 8, 9):
    mins_o[g] = 0
runs_o, _, _ = A.detect_runs(hist(mins_o, {7: 9000, 8: 9000, 9: 9000}), 3)
assert runs_o == [], runs_o

# a 2-week gap is below min_run
mins_s = {g: 90 for g in range(1, 10)}
mins_s[4] = mins_s[5] = 0
assert A.detect_runs(hist(mins_s, {4: 9000, 5: 9000}), 3)[0] == []

# double gameweek: two fixtures in one round are summed, not double-counted
h = hist({1: 90, 2: 0, 3: 0, 4: 0, 5: 90}, {2: 9000, 3: 9000, 4: 9000})
h.append({"round": 5, "minutes": 0, "transfers_out": 0, "value": 80})
r_d, rounds_d, played_d = A.detect_runs(h, 3)
assert [(r["start"], r["end"]) for r in r_d] == [(2, 4)] and played_d == 2

# merge: extends a stale entry, keeps its note, adds a new one, skips by id,
# never removes anything
existing = {
    "223": {"missed": [2, 3, 4, 5, 6], "note": "Mateta — verified injury"},
    "400": {"missed": [1, 2, 3, 4], "note": "Doku"},
}
findings = [
    {"id": 223, "name": "Mateta", "team": "CRY", "add": add},
    {"id": 999, "name": "Newguy", "team": "XXX", "add": runs},
    {"id": 555, "name": "Skipme", "team": "XXX", "add": runs},
]
players, log = A.merge(existing, findings, skip={"555"}, today="2026-12-14")
assert players["223"]["missed"] == [2, 3, 4, 5, 6, 9, 10, 11, 12]
assert players["223"]["note"].startswith("Mateta — verified injury")
assert players["400"] == existing["400"]
assert players["999"]["missed"] == [2, 3, 4, 5, 6, 9, 10, 11, 12]
assert "555" not in players
assert existing["223"]["missed"] == [2, 3, 4, 5, 6], "merge mutated its input"


# skip by web name, and drop an existing entry by name
findings.append({"id": 400, "name": "Doku", "team": "MCI", "add": []})
players2, _ = A.merge(existing, findings, skip=A.parse_keys("Newguy, 555"),
                      today="2026-12-14", drop=A.parse_keys("doku"))
assert "999" not in players2 and "555" not in players2
assert "400" not in players2 and "223" in players2
assert "400" in existing, "drop mutated its input"

print("test_absences: all checks passed")

#!/usr/bin/env python3
"""
absences.py — who else is the minutes model reading as "dropped"?

The minutes model divides starts by league gameweeks played. A player who
missed five weeks injured and has started both games since looks like "2
starts in 7" — a rotation risk — when he is actually nailed. Doku was the case
that surfaced this; he will not be the only one.

The signature is detectable without any injury feed: a run of consecutive
gameweeks with zero minutes, followed by a return to playing. A player who is
simply out of favour usually shows scattered zeros and cameos instead — but a
month on the bench can look the same, so every run is labelled with the
market's evidence and still needs checking.

    python absences.py --min-price 5.0
    python absences.py --xp xp.csv --top 30 --write availability.new.json

Each separate absence is judged on its own evidence. A player injured in
GW2-6 and dropped in GW9-12 gets the first run and not the second.

It also checks entries already in availability.json. An entry that misses a
later absence is marked STALE and gets the new run when you --write.

--write never touches availability.json itself. It writes a merged copy:
every existing entry kept, stale ones extended, new players added. Compare
the two, then rename. --skip leaves out new absences you could not verify;
--drop removes an existing entry that turned out to be a benching. Both take
ids or FPL web names, comma-separated.

Only COMPLETED absences are proposed — a run of zeros at the end of the
record means he is still unavailable, and the model is right to discount him.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from datetime import date

import projections as P

README = [
    "Gameweeks a player was UNAVAILABLE for. The FPL API keeps no history of",
    "this, so the minutes model divides starts by gameweeks PLAYED and reads",
    "an injury absence as a manager's decision to leave someone out.",
    "",
    "Only shrinks the denominator — it cannot invent starts. One start in",
    "three available games still reads as a rotation risk.",
    "",
    "projections.py refuses any gameweek the player actually featured in.",
    "That catches mistakes; it cannot tell injury from being dropped.",
    "Run `absences.py --write availability.new.json` to refresh.",
    "",
    "KEEP verified entries all season. The start rate is a season total, so",
    "a correct absence never goes stale — deleting one puts the missed weeks",
    "back in the denominator and understates him again. Delete an entry only",
    "if it turns out he was dropped, not injured. Use ids; names are refused",
    "when ambiguous.",
]


def by_round(history):
    """Per-gameweek totals (double gameweeks summed)."""
    out: dict = {}
    for h in history:
        d = out.setdefault(h["round"], {"mins": 0, "out": 0, "value": None})
        d["mins"] += h.get("minutes", 0)
        d["out"] += h.get("transfers_out", 0) or 0
        if d["value"] is None:
            d["value"] = h.get("value")
    return out


def classify(ratio, dv):
    """Injury-shaped or bench-shaped? Evidence, not proof.

    An announced injury gets the player sold and his price falls. A player
    quietly left out drifts: ownership erodes slowly and the price holds.
    """
    if ratio >= 1.8 or dv <= -0.2:
        return "injury"
    if ratio >= 1.2 or dv < 0:
        return "unclear"
    return "bench?"


def detect_runs(history, min_run=3):
    """Completed zero-minute runs, each with its own evidence.

    Returns (runs, rounds, rounds_played) where each run is a dict with
    start, end, gws, ratio, dv, shape. "Completed" means he has played since.
    """
    rnd = by_round(history)
    rounds = sorted(rnd)
    if not rounds:
        return [], [], 0

    raw, cur = [], []
    for r in rounds:
        if rnd[r]["mins"] == 0:
            cur.append(r)
        else:
            if cur:
                raw.append(cur)
            cur = []
    # a trailing run (cur) is an ongoing absence: deliberately not proposed

    played = [r for r in rounds if rnd[r]["mins"] > 0]
    out_rest = (sum(rnd[r]["out"] for r in played) / len(played)) if played else 0.0

    runs = []
    for gws in raw:
        if len(gws) < min_run:
            continue
        out_gap = sum(rnd[r]["out"] for r in gws) / len(gws)
        vals = [rnd[r]["value"] for r in gws if rnd[r]["value"] is not None]
        dv = (vals[-1] - vals[0]) / 10.0 if len(vals) > 1 else 0.0
        ratio = out_gap / out_rest if out_rest > 0 else 0.0
        runs.append({"start": gws[0], "end": gws[-1], "gws": list(gws),
                     "ratio": ratio, "dv": dv, "shape": classify(ratio, dv)})
    return runs, rounds, len(played)


def span(run):
    a, b = run["start"], run["end"]
    return f"{a}-{b}" if b > a else str(a)


def assess(runs, existing_missed):
    """Split runs into covered / new-and-addable / new-but-bench-shaped.

    A run counts as covered if every gameweek in it is already listed.
    """
    have = set(existing_missed or [])
    covered = [r for r in runs if set(r["gws"]) <= have]
    new = [r for r in runs if not set(r["gws"]) <= have]
    add = [r for r in new if r["shape"] != "bench?"]
    bench = [r for r in new if r["shape"] == "bench?"]
    return covered, add, bench


def run_note(r):
    return (f"GW{span(r)} sold {r['ratio']:.1f}x usual, price {r['dv']:+.1f} "
            f"({r['shape']})")


def matches(f, keys: set) -> bool:
    return str(f["id"]) in keys or f["name"].lower() in keys


def parse_keys(text: str) -> set:
    return {k.strip().lower() for k in text.split(",") if k.strip()}


def merge(existing: dict, findings: list, skip: set, today: str,
          drop: set = frozenset()) -> tuple[dict, list]:
    """Merged players dict plus a change log.

    Removes an entry only when asked to with `drop`.
    """
    players = {k: dict(v) for k, v in existing.items()}
    log = []
    for f in findings:
        pid = str(f["id"])
        if matches(f, drop) and pid in players:
            del players[pid]
            log.append(f"  drop   {f['name']}")
            continue
        if matches(f, skip) or not f["add"]:
            continue
        gws = sorted({g for r in f["add"] for g in r["gws"]})
        evidence = "; ".join(run_note(r) for r in f["add"])
        if pid in players:
            old = [int(g) for g in players[pid].get("missed", [])]
            players[pid]["missed"] = sorted(set(old) | set(gws))
            note = players[pid].get("note", "")
            players[pid]["note"] = (note + f" | +{today}: {evidence}. VERIFY."
                                    ).strip(" |")
            log.append(f"  extend {f['name']:<16} {sorted(old)} -> "
                       f"{players[pid]['missed']}")
        else:
            players[pid] = {
                "missed": gws,
                "note": f"{f['name']} ({f['team']}) — {evidence}. "
                        f"Added {today}. VERIFY."
            }
            log.append(f"  add    {f['name']:<16} {gws}")
    return players, log


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-price", type=float, default=5.0)
    ap.add_argument("--min-run", type=int, default=3,
                    help="consecutive blank gameweeks that count as an absence")
    ap.add_argument("--xp", default="xp.csv")
    ap.add_argument("--top", type=int, default=25,
                    help="new players to show/add (existing entries always checked)")
    ap.add_argument("--availability", default="availability.json")
    ap.add_argument("--write", metavar="OUT",
                    help="write a merged availability file here (never in place)")
    ap.add_argument("--skip", default="",
                    help="ids or web names whose NEW absences to leave out")
    ap.add_argument("--drop", default="",
                    help="ids or web names of EXISTING entries to remove")
    ap.add_argument("--template", action="store_true",
                    help="(old flag) print new entries as JSON instead of writing")
    args = ap.parse_args()

    if args.write and os.path.abspath(args.write) == os.path.abspath(args.availability):
        ap.error("--write must be a new file; compare it, then rename it yourself")
    skip, drop = parse_keys(args.skip), parse_keys(args.drop)

    boot = P._get("bootstrap-static/", "bootstrap.json")
    teams = {t["id"]: t["short_name"] for t in boot["teams"]}

    xp: dict = {}
    if os.path.exists(args.xp):
        for r in csv.DictReader(open(args.xp, encoding="utf-8")):
            xp[int(r["id"])] = xp.get(int(r["id"]), 0.0) + float(r["ep"])

    existing: dict = {}
    if os.path.exists(args.availability):
        existing = {str(k): v for k, v in
                    P.load_availability(args.availability).items()}
    named = [k for k in existing if not k.isdigit()]
    if named:
        print(f"Note: entries keyed by name are not checked here: {', '.join(named)}")

    pool = [e for e in boot["elements"]
            if (e["now_cost"] / 10.0 >= args.min_price or str(e["id"]) in existing)
            and P.fnum(e, "minutes") > 0]
    print(f"Checking {len(pool)} players (£{args.min_price}m+ plus existing "
          f"entries) — cached; first run is slow...")

    findings = []
    for e in pool:
        try:
            hist = P._get(f"element-summary/{e['id']}/",
                          f"element-{e['id']}.json").get("history", [])
        except Exception:
            continue
        runs, rounds, played = detect_runs(hist, args.min_run)
        pid = str(e["id"])
        in_file = pid in existing
        if not runs and not in_file:
            continue
        old = [int(g) for g in existing.get(pid, {}).get("missed", [])]
        covered, add, bench = assess(runs, old)

        # start rate as the model will see it after the change
        starts = P.fnum(e, "starts")
        listed = len(set(old) | {g for r in add for g in r["gws"]})
        naive = starts / max(len(rounds), 1)
        fixed = starts / max(len(rounds) - listed, starts, 1)   # as minutes_model does
        status = ("new" if not in_file else
                  "STALE" if add else "ok")
        findings.append({
            "id": e["id"], "name": e["web_name"], "team": teams[e["team"]],
            "runs": runs, "add": add, "bench": bench, "status": status,
            "naive": naive, "fixed": fixed, "lift": fixed - naive,
            "xp": xp.get(e["id"], 0.0), "old": old,
        })

    existing_f = [f for f in findings if f["status"] != "new"]
    new_f = sorted([f for f in findings if f["status"] == "new" and f["add"]],
                   key=lambda f: -f["lift"])[:args.top]
    bench_only = [f for f in findings if f["status"] == "new" and not f["add"]]

    def tag(f, r):
        if r in f["add"]:
            return r["shape"]
        if r in f["bench"]:
            return "bench? (not added)"
        return "in file"

    def line(f):
        runs = "  ".join(f"{span(r)} {r['ratio']:.1f}x {r['dv']:+.1f} {tag(f, r)}"
                         for r in f["runs"]) or "—"
        return (f"  {f['status']:<6}{f['name']:<16}{f['team']:>4}"
                f"{f['naive']:>6.2f}{f['fixed']:>6.2f}{f['xp']:>6.1f}   {runs}")

    hdr = (f"  {'':<6}{'PLAYER':<16}{'TEAM':>4}{'NAIVE':>6}{'FIXED':>6}"
           f"{'HZN':>6}   ABSENCES (gws, sold-rate, price change, verdict)")
    print(f"\nEXISTING ENTRIES ({len(existing_f)})")
    print(hdr); print("-" * 92)
    for f in sorted(existing_f, key=lambda f: (f["status"] != "STALE", f["name"])):
        print(line(f))
    missing = [k for k in existing if k.isdigit()
               and int(k) not in {f["id"] for f in findings}]
    if missing:
        print(f"  (not checked — no minutes or not found: ids {', '.join(missing)})")

    print(f"\nNEW CANDIDATES ({len(new_f)} shown, by start-rate lift)")
    print(hdr); print("-" * 92)
    for f in new_f:
        print(line(f))
    if bench_only:
        print(f"\nBench-shaped only, not proposed: "
              f"{', '.join(f['name'] for f in bench_only[:15])}"
              f"{' …' if len(bench_only) > 15 else ''}")

    print("\nSTALE = in the file but missing a later absence.  FIXED = start rate "
          "after the change.")
    print("Each absence judged on its own: sold Nx faster than his usual, price "
          "change across the gap.")
    print("'unclear' runs with a sold-rate under ~1.5x are weak evidence — "
          "check before keeping.")

    today = date.today().isoformat()
    todo = existing_f + new_f
    if args.write:
        players, log = merge(existing, todo, skip, today, drop)
        out = {"_readme": README, "players": players}
        text = json.dumps(out, indent=2, ensure_ascii=False)
        # keep gameweek lists on one line, as hand-written files have them
        text = re.sub(r"\[([\d,\s]*)\]",
                      lambda m: "[" + re.sub(r"\s+", " ", m.group(1)).strip() + "]",
                      text)
        with open(args.write, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
        print(f"\nWrote {args.write}: {len(existing)} -> {len(players)} entries"
              + (f", skipped {', '.join(sorted(skip))}" if skip else ""))
        known = {str(f["id"]) for f in todo} | {f["name"].lower() for f in todo}
        unknown = sorted((skip | drop) - known)
        if unknown:
            print(f"  ! not matched, check spelling: {', '.join(unknown)}")
        print("\n".join(log) or "  (no changes)")
        print(f"\nCompare, then: Move-Item -Force {args.write} {args.availability}")
    elif args.template:
        players, log = merge({}, [f for f in todo if f["status"] == "new"], skip, today)
        print("\n" + json.dumps(players, indent=2, ensure_ascii=False))
        print("\nStale existing entries are not in this output — use --write.")


if __name__ == "__main__":
    main()

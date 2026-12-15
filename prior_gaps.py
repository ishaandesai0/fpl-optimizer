#!/usr/bin/env python3
"""
prior_gaps.py — who is the model guessing about from price alone?

A player's prior comes from his most recent Premier League season. Three
groups have no usable one:

  none   never played a PL season: signings from abroad, and players at the
         promoted clubs who came up from the Championship
  old    his last PL season isn't last season. It is used until a priors.json
         entry with a more recent "season" replaces it.
  thin   last season exists but is under 450 minutes, so it's ignored

Ranked by projected points over the horizon, so the top of the list is where
a real prior changes a decision. Output is a worklist: look up each player's
previous league season (FBref or Transfermarkt) and add it to priors.json.

    python prior_gaps.py --xp xp.csv --top 40
"""

from __future__ import annotations

import argparse
import csv
import os

import projections as P

POS = {1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"}


def classify(past: list, latest: str) -> tuple[str, str]:
    """(gap kind, last PL season label) for one player's history_past."""
    if not past:
        return "none", "—"
    p = past[-1]
    season = p.get("season_name", "?")
    if season != latest:
        return "old", season
    if P.fnum(p, "minutes") < 450:
        return "thin", f"{season} ({int(P.fnum(p, 'minutes'))}m)"
    return "", season


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xp", default="xp.csv")
    ap.add_argument("--priors", default="priors.json")
    ap.add_argument("--top", type=int, default=40)
    ap.add_argument("--min-minutes", type=int, default=270,
                    help="PL minutes this season to be worth a prior (3 games)")
    args = ap.parse_args()

    boot = P._get("bootstrap-static/", "bootstrap.json")
    teams = {t["id"]: t["short_name"] for t in boot["teams"]}
    elements = boot["elements"]

    xp: dict = {}
    if os.path.exists(args.xp):
        for r in csv.DictReader(open(args.xp, encoding="utf-8")):
            xp[int(r["id"])] = xp.get(int(r["id"]), 0.0) + float(r["ep"])
    else:
        print(f"(no {args.xp}; ranking by minutes instead)")

    have: set = set()
    if os.path.exists(args.priors):
        raw = P.load_foreign_priors(args.priors)
        have = set(P.resolve_overrides(elements, raw))

    pool = [e for e in elements if P.fnum(e, "minutes") >= args.min_minutes]
    print(f"Checking {len(pool)} players with {args.min_minutes}+ minutes "
          f"(cached after projections runs)...")

    pasts = {}
    for e in pool:
        try:
            s = P._get(f"element-summary/{e['id']}/", f"elsum_{e['id']}.json",
                       ttl=86400)
        except Exception:
            continue
        pasts[e["id"]] = s.get("history_past") or []

    # the most recent completed season anyone has: that's "last season"
    latest = max((p[-1].get("season_name", "") for p in pasts.values() if p),
                 default="")
    print(f"Last completed season in the data: {latest}\n")

    rows = []
    for e in pool:
        if e["id"] not in pasts:
            continue
        kind, last = classify(pasts[e["id"]], latest)
        if not kind:
            continue
        rows.append((e, kind, last))

    key = (lambda r: -xp.get(r[0]["id"], 0.0)) if xp else \
          (lambda r: -P.fnum(r[0], "minutes"))
    rows.sort(key=key)

    counts = {k: sum(1 for r in rows if r[1] == k) for k in ("none", "old", "thin")}
    print(f"{len(rows)} without a usable prior: {counts['none']} never in the PL, "
          f"{counts['old']} last PL season is old, {counts['thin']} too thin.\n")

    print(f"{'ID':>4}  {'PLAYER':<18}{'TEAM':<5}{'POS':<4}{'£':>5}{'MINS':>6}"
          f"{'HZN xP':>8}  {'GAP':<5}{'LAST PL':<16}PRIOR")
    print("-" * 82)
    for e, kind, last in rows[:args.top]:
        status = "in file" if e["id"] in have else ""
        print(f"{e['id']:>4}  {e['web_name']:<18}{teams[e['team']]:<5}"
              f"{POS[e['element_type']]:<4}{e['now_cost'] / 10:>5.1f}"
              f"{int(P.fnum(e, 'minutes')):>6}{xp.get(e['id'], 0.0):>8.1f}  "
              f"{kind:<5}{last:<16}{status}")

    print("\nnone = no PL season, price guess only.  thin = under 450 min, ignored."
          f"\nold = last PL season isn't {latest}; a priors.json entry with "
          f'"season": "{latest}" replaces it.')


if __name__ == "__main__":
    main()

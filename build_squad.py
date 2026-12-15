#!/usr/bin/env python3
"""
build_squad.py — write squad.json from a list of names.

Needed whenever the API cannot tell you what you own: between making a
transfer and the deadline, or after a Free Hit, when /entry/picks/ reports the
one-week squad rather than the one that reverts.
"""
import projections as P, json, sys

# Current squad. GW13: Doku -> Wirtz, Joao Pedro -> Evanilson.
# GW14: Bentley -> Verbruggen.
NAMES = [
    "Raya", "Verbruggen",                                 # GKP
    "Van Hecke", "Silva", "De Cuyper", "Calafiori", "Muharemović",   # DEF
    "Tavernier", "Rogers", "Groß", "Wirtz", "Belloumi",   # MID
    "Haaland", "N.Jackson", "Evanilson",                  # FWD
]
BANK = 0.9

# ids for names that are ambiguous in the API
FORCE = {"Silva": 566}

boot = P._get("bootstrap-static/", "bootstrap.json")
teams = {t["id"]: t["short_name"] for t in boot["teams"]}
ids = []
for n in NAMES:
    if n in FORCE:
        e = next(x for x in boot["elements"] if x["id"] == FORCE[n])
    else:
        hits = [x for x in boot["elements"]
                if P.strip_accents(x["web_name"]).lower()
                == P.strip_accents(n).lower()]
        if len(hits) != 1:
            print(f"CHECK {n}: "
                  f"{[(x['id'], x['web_name'], teams[x['team']]) for x in hits]}")
            continue
        e = hits[0]
    ids.append(e["id"])
    print(f"{n:<16}{e['id']:>5}  {teams[e['team']]:>4} "
          f"{P.POS[e['element_type']]}  £{e['now_cost']/10:.1f}m")

print(f"\n{len(ids)} of {len(NAMES)} resolved")
if len(ids) != 15:
    sys.exit("need all 15 — add the missing ones to FORCE")
by_pos = {}
for i in ids:
    e = next(x for x in boot["elements"] if x["id"] == i)
    by_pos[P.POS[e["element_type"]]] = by_pos.get(P.POS[e["element_type"]], 0) + 1
print(f"shape: {by_pos}")
assert by_pos.get("GKP") == 2 and by_pos.get("DEF") == 5
assert by_pos.get("MID") == 5 and by_pos.get("FWD") == 3
json.dump({"squad": ids, "bank": BANK}, open("squad.json", "w"))
print(f"wrote squad.json (bank £{BANK}m)")

import projections as P, json

NAMES = ["Verbruggen", "Virgil", "De Cuyper", "Muharemović", "Groß", "Okafor",
         "B.Fernandes", "Wirtz", "N.Jackson", "Isak", "Calvert-Lewin",
         "Kinsky", "Van Hecke", "Silva", "Belloumi"]

boot = P._get("bootstrap-static/", "bootstrap.json")
teams = {t["id"]: t["short_name"] for t in boot["teams"]}
ids = []
for n in NAMES:
    hits = [e for e in boot["elements"]
            if P.strip_accents(e["web_name"]).lower()
            == P.strip_accents(n).lower()]
    if len(hits) == 1:
        e = hits[0]
        ids.append(e["id"])
        print(f"{n:<16}{e['id']:>5}  {teams[e['team']]:>4} "
              f"{P.POS[e['element_type']]}  £{e['now_cost']/10:.1f}m")
    else:
        print(f"CHECK {n}: "
              f"{[(e['id'], e['web_name'], teams[e['team']]) for e in hits]}")

print(f"\n{len(ids)} of {len(NAMES)} resolved")
if len(ids) == len(NAMES):
    json.dump({"squad": ids, "bank": 0.0}, open("fh.json", "w"))
    print("wrote fh.json")

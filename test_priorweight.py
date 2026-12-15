#!/usr/bin/env python3
"""
test_priorweight.py — does the model lean on priors for too long?

Every per-player rate is a blend of a prior (last season, a foreign season, or
a price guess) and this season's data. The prior's share is k / (k + minutes),
so it fades as minutes pile up — the question is whether it fades fast enough.
"Prior weight" is really three knobs: PRIOR_MINUTES (bonus, cards, saves),
PRIOR_EVENTS (xG, xA, DefCon) and the minutes model's prior games. All three
are multiplied by prior_strength(), so scaling that one function by a factor
LAMBDA turns the whole prior up or down together. LAMBDA=1 is the model as it
stands; 0.5 means season data takes over twice as fast.

Walk-forward, no future information:
  - each player is rebuilt from his per-gameweek history using only rounds
    before the target gameweek, at the PRICE HE HAD THEN
  - team ratings are refitted from matches before the target gameweek, at the
    production settings (history weight 0.5, prior weight 6)
  - availability entries only count gameweeks before the target

Scored against actual FPL points. The primary pool is REGULAR STARTERS
(started at least half his games so far) — chosen from data, not from any
variant's projections, so every variant is judged on the same players.
Bootstrap resamples team-gameweeks, because teammates' points move together.

    python test_priorweight.py --results-csv E0.csv
    python test_priorweight.py --results-csv E0.csv --lambdas 0.25,0.5,1,1.5 --start-gw 5

Injury status is not in the history, so every rebuilt player is "available"
— unlike the live model, which projects an injured player at zero. That would
flatter a low LAMBDA: it reacts faster to a run of blanks, catching injuries
the real model never had to infer. Two guards:
  - a gameweek listed in availability.json marks him unavailable (xP 0), as
    the live model would have had him
  - --scope rates applies LAMBDA to the per-90 rates only, leaving the minutes
    model alone. If a low LAMBDA only wins with --scope all, suspect the
    residual injury effect rather than a real improvement.

Known residual leak, shared by every variant: ratings.tier_prior() reads
today's FPL team strengths (see test_history.py). It touches team ratings
only, identically for every LAMBDA, so it cannot favour one over another.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from collections import defaultdict

import projections as P
import ratings as R

NUMERIC = ("minutes", "starts", "expected_goals", "expected_assists",
           "defensive_contribution", "bps", "yellow_cards", "saves",
           "total_points")


# ---------------------------------------------------------------------------
# reconstruction — pure functions, tested offline in test_priorweight_unit
# ---------------------------------------------------------------------------
def by_round(history: list) -> dict:
    """round -> summed stats, fixture ids, price and ownership at that round."""
    out: dict = {}
    for h in history:
        r = h["round"]
        d = out.setdefault(r, {k: 0.0 for k in NUMERIC} | {
            "fixtures": [], "value": h.get("value"),
            "selected": h.get("selected", 0) or 0})
        for k in NUMERIC:
            d[k] += P.fnum(h, k)
        d["fixtures"].append((h.get("fixture"), bool(h.get("was_home"))))
    return out


def snapshot(e: dict, rounds: dict, t: int, team: int) -> dict:
    """The player as the model would have seen him before gameweek t."""
    before = [d for r, d in rounds.items() if r < t]
    snap = {k: sum(d[k] for d in before) for k in NUMERIC if k != "total_points"}
    snap.update({
        "id": e["id"], "web_name": e["web_name"],
        "element_type": e["element_type"], "team": team,
        "now_cost": rounds[t]["value"] or e["now_cost"],
        "selected": rounds[t]["selected"],
        "status": "a", "chance_of_playing_next_round": None,
    })
    return snap


def is_regular(rounds: dict, t: int) -> bool:
    """Started at least half the games his team played before t."""
    before = [d for r, d in rounds.items() if r < t]
    games = sum(len(d["fixtures"]) for d in before)
    return games >= 3 and sum(d["starts"] for d in before) / games >= 0.5


def missed_before(entry: dict | None, rounds: dict, t: int) -> int:
    """Availability gameweeks before t in which he really didn't play."""
    if not entry:
        return 0
    return sum(1 for g in entry.get("missed", [])
               if int(g) < t and rounds.get(int(g), {}).get("minutes", 0) == 0)


def spearman(xs: list, ys: list) -> float:
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2.0
            i = j + 1
        return r
    if len(xs) < 3:
        return float("nan")
    rx, ry = ranks(xs), ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx)
    vy = sum((b - my) ** 2 for b in ry)
    return cov / math.sqrt(vx * vy) if vx and vy else float("nan")


def cluster_bootstrap(rows_a: list, rows_b: list, trials=4000, seed=0):
    """CI on mean(sqerr_a - sqerr_b), resampling (gw, team) clusters.

    rows are (cluster, sqerr) pairs aligned between the two variants.
    """
    clusters: dict = defaultdict(lambda: [0.0, 0])
    for (ca, ea), (cb, eb) in zip(rows_a, rows_b):
        assert ca == cb
        clusters[ca][0] += ea - eb
        clusters[ca][1] += 1
    keys = list(clusters)
    rng = random.Random(seed)
    means = []
    for _ in range(trials):
        s = n = 0
        for _ in keys:
            d, c = clusters[keys[rng.randrange(len(keys))]]
            s += d
            n += c
        means.append(s / n)
    means.sort()
    return means[int(0.025 * trials)], means[int(0.975 * trials)]


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-csv", required=True,
                    help="last season's results, as passed to ratings.py")
    ap.add_argument("--lambdas", default="0.25,0.5,0.75,1,1.5")
    ap.add_argument("--start-gw", type=int, default=5)
    ap.add_argument("--history-weight", type=float, default=0.5)
    ap.add_argument("--prior-weight", type=float, default=6.0)
    ap.add_argument("--priors", default=P.DEFAULT_PRIORS)
    ap.add_argument("--availability", default=P.DEFAULT_AVAILABILITY)
    ap.add_argument("--scope", choices=("all", "rates", "minutes"), default="all",
                    help="where LAMBDA applies: per-90 rates, the minutes "
                         "model, or both")
    args = ap.parse_args()

    lambdas = sorted({float(x) for x in args.lambdas.split(",")} | {1.0})

    boot = P._get("bootstrap-static/", "bootstrap.json")
    fixtures = P._get("fixtures/", "fixtures.json")
    teams = {t["id"]: t for t in boot["teams"]}
    fx_by_id = {f["id"]: f for f in fixtures}
    elements = boot["elements"]

    played = [f for f in fixtures if f.get("team_h_score") is not None
              and f.get("team_a_score") is not None and f.get("event")]
    done = sorted({f["event"] for f in played})
    targets = [g for g in done if g >= args.start_gw]
    if len(targets) < 3:
        sys.exit(f"Only {len(targets)} finished gameweeks from GW{args.start_gw}.")

    # --- player histories (cached by projections --deep) -------------------
    print(f"Loading {len(elements)} player histories (cached)...")
    rounds_of, last_rates = {}, {}
    for i, e in enumerate(elements, 1):
        try:
            s = P._get(f"element-summary/{e['id']}/", f"elsum_{e['id']}.json",
                       ttl=86400)
        except Exception:
            continue
        rounds_of[e["id"]] = by_round(s.get("history") or [])
        r = P.last_season_rates(e["id"])
        if r:
            last_rates[e["id"]] = r
        if i % 100 == 0:
            print(f"  {i}/{len(elements)}")

    sample = next((h for s in rounds_of.values() for h in s.values()), None)
    if sample is None or not any(d["starts"] for s in rounds_of.values()
                                 for d in s.values()):
        sys.exit("History rows carry no 'starts' — cannot rebuild the minutes "
                 "model honestly. Stopping rather than guessing.")
    if not any(d["defensive_contribution"] for s in rounds_of.values()
               for d in s.values()):
        print("  ! no defensive_contribution in history rows — DefCon will "
              "run on priors for every variant")

    raw_priors = P.load_foreign_priors(args.priors) if args.priors else {}
    if raw_priors:
        P.apply_foreign_priors(elements, raw_priors, last_rates)
    raw_avail = P.load_availability(args.availability) if args.availability else {}
    avail = P.resolve_overrides(elements, raw_avail) if raw_avail else {}

    # --- ratings, refitted per gameweek ------------------------------------
    hist_raw = R.load_results_csv(args.results_csv, teams, 1.0, R.RED_CARD_WEIGHT)
    hist = [dict(r, w=r.get("w", 1.0) * args.history_weight) for r in hist_raw] \
        if args.history_weight > 0 else []
    tier = R.tier_prior(teams)

    def had_red(f):
        return any(st.get("identifier") == "red_cards" and (st.get("h") or st.get("a"))
                   for st in (f.get("stats") or []))

    def fitted_before(t):
        cur = [{"h": f["team_h"], "a": f["team_a"], "hg": f["team_h_score"],
                "ag": f["team_a_score"],
                "w": R.RED_CARD_WEIGHT if had_red(f) else 1.0}
               for f in played if f["event"] < t]
        atk, dfn, mu, gamma = R.fit(hist + cur, list(teams), tier, args.prior_weight)
        return {"mu": mu, "gamma": gamma,
                "attack": {str(k): v for k, v in atk.items()},
                "defence": {str(k): v for k, v in dfn.items()}}

    # --- walk forward --------------------------------------------------------
    orig_strength = P.prior_strength
    # results[lam] = list of (cluster, pid, xp, actual, regular)
    results: dict = {lam: [] for lam in lambdas}
    print(f"\nWalk-forward GW{targets[0]}-{targets[-1]}, "
          f"lambdas {', '.join(f'{x:g}' for x in lambdas)}, "
          f"applied to: {args.scope}\n")

    try:
        for t in targets:
            fitted = fitted_before(t)
            avg_for = {tid: P.team_baseline(fixtures, {}, fitted, tid) for tid in teams}
            avg_against = {tid: P.team_baseline_against(fixtures, {}, fitted, tid)
                           for tid in teams}

            # who existed at t, on which team, at what price
            snaps = {}
            for e in elements:
                rounds = rounds_of.get(e["id"])
                if not rounds or t not in rounds:
                    continue
                fid, home = rounds[t]["fixtures"][0]
                f = fx_by_id.get(fid)
                if not f:
                    continue
                team = f["team_h"] if home else f["team_a"]
                snaps[e["id"]] = snapshot(e, rounds, t, team)
                entry = avail.get(e["id"])
                if entry and t in {int(g) for g in entry.get("missed", [])}:
                    snaps[e["id"]]["status"] = "i"   # live model knew he was out

            med = {}
            for pos in P.POS:
                prices = sorted(s["now_cost"] / 10.0 for s in snaps.values()
                                if s["element_type"] == pos)
                med[pos] = prices[len(prices) // 2] if prices else 5.5
            gk_rank = {}
            for tid in teams:
                ks = sorted((s for s in snaps.values()
                             if s["element_type"] == P.GKP and s["team"] == tid),
                            key=lambda s: (-s["now_cost"], -s["selected"]))
                for i, s in enumerate(ks):
                    gk_rank[s["id"]] = i

            games_played = t - 1
            for lam in lambdas:
                scaled = (lambda last, _l=lam: orig_strength(last) * _l)
                for pid, s in snaps.items():
                    rounds = rounds_of[pid]
                    last = last_rates.get(pid)
                    P.prior_strength = scaled if args.scope in ("all", "rates") \
                        else orig_strength
                    rates = P.player_rates(s, med[s["element_type"]],
                                           P.PRIOR_MINUTES, last)
                    P.prior_strength = scaled if args.scope in ("all", "minutes") \
                        else orig_strength
                    mins = P.minutes_model(s, games_played, last, gk_rank.get(pid),
                                           missed_before(avail.get(pid), rounds, t))
                    xp = 0.0
                    for fid, home in rounds[t]["fixtures"]:
                        f = fx_by_id[fid]
                        lh, la = P.fixture_lambdas({}, f["team_h"], f["team_a"], fitted)
                        lf, lagainst = (lh, la) if home else (la, lh)
                        xp += P.score_fixture(s, rates, mins, lf, lagainst,
                                              avg_for[s["team"]], avg_against[s["team"]])
                    results[lam].append(((t, s["team"]), pid, xp,
                                         rounds[t]["total_points"],
                                         is_regular(rounds, t)))
            n_reg = sum(1 for r in results[1.0] if r[0][0] == t and r[4])
            print(f"  GW{t}: {len(snaps)} players, {n_reg} regulars")
    finally:
        P.prior_strength = orig_strength

    # --- score -----------------------------------------------------------------
    def sq(rows, regular_only):
        return [(c, (xp - a) ** 2) for c, _, xp, a, reg in rows
                if reg or not regular_only]

    def mean(v):
        return sum(v) / len(v) if v else float("nan")

    base = results[1.0]
    print(f"\n{'LAMBDA':>7}{'MSE reg':>10}{'MAE reg':>9}{'BIAS reg':>10}"
          f"{'MSE all':>9}{'RANK reg':>10}   vs current (MSE reg, 95% CI)")
    print("-" * 92)
    summary = {}
    for lam in lambdas:
        rows = results[lam]
        reg = [r for r in rows if r[4]]
        mse_r = mean([e for _, e in sq(rows, True)])
        mae_r = mean([abs(xp - a) for _, _, xp, a, _ in reg])
        bias_r = mean([xp - a for _, _, xp, a, _ in reg])
        mse_a = mean([e for _, e in sq(rows, False)])
        rho = mean([x for x in (
            spearman([r[2] for r in reg if r[0][0] == t],
                     [r[3] for r in reg if r[0][0] == t]) for t in targets)
            if not math.isnan(x)])
        if lam == 1.0:
            ci = "  <- current"
        else:
            lo, hi = cluster_bootstrap(sq(rows, True), sq(base, True))
            verdict = ("better" if hi < 0 else "WORSE" if lo > 0 else "no different")
            ci = f"  {mse_r - mean([e for _, e in sq(base, True)]):+.3f} [{lo:+.3f}, {hi:+.3f}] {verdict}"
            summary[lam] = (lo, hi, verdict)
        print(f"{lam:>7g}{mse_r:>10.3f}{mae_r:>9.3f}{bias_r:>+10.3f}"
              f"{mse_a:>9.3f}{rho:>10.3f}{ci}")

    n_reg = sum(1 for r in base if r[4])
    n_clu = len({r[0] for r in base if r[4]})
    print(f"\n{n_reg} regular-starter appearances in {n_clu} team-gameweeks.")
    print("MSE/MAE: lower is better. RANK: mean per-gameweek Spearman, higher is "
          "better.\nA negative MSE difference means that lambda predicted better "
          "than the current model.")
    winners = [lam for lam, (lo, hi, v) in summary.items() if v == "better"]
    if winners:
        best = min(winners, key=lambda l: summary[l][1])
        print(f"\nLambda {best:g} beats the current weighting and the interval "
              f"clears zero.\nWorth implementing — then re-run this to confirm "
              f"the shipped version matches.")
    else:
        print("\nNo lambda beats the current weighting beyond noise. The prior "
              "fades at a\nrate the data can't distinguish from right — leave it.")


if __name__ == "__main__":
    main()

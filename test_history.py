#!/usr/bin/env python3
"""
test_history.py — how much should team ratings still lean on last season?

`ratings.py --history-weight 0.5` counts last season's matches at half weight.
That was set in August, when this season had no data. Thirteen gameweeks in,
it may be holding the ratings back: United lost 4-0 at home to Brentford and
their attack rating barely moved, while Bruno and Mbeumo kept topping the
over-projection list.

The claim is testable. Walk forward through the season; before each gameweek,
refit using only the matches already played, at several history weights; then
score how well each fit predicted that gameweek's actual scorelines. The fit
that predicts best is the right weight, measured rather than argued.

    python test_history.py --results-csv E0.csv
    python test_history.py --results-csv E0.csv --weights 0,0.1,0.25,0.5,1.0
    python test_history.py --results-csv E0.csv --prior-weights 2,4,6,10

Score is mean log-likelihood of the observed scoreline under the fitted
Poisson rates — higher is better. A difference between two settings is only a
result if its bootstrap interval clears zero.

KNOWN LEAK in the --prior-weights comparison. tier_prior() reads team
strengths from TODAY's bootstrap, and FPL revises those during the season. So
predicting GW4 uses strengths that may already reflect GW5 onwards, which
flatters a heavy prior. Comparisons of --weights at a FIXED prior weight are
clean, because last season's results never change and this season's are
filtered to before each gameweek. Treat any prior-weight result as suspect
until the tier strengths are snapshotted per gameweek.
"""

from __future__ import annotations

import argparse
import math
import random
import sys

import ratings as R


def scoreline_loglik(lh: float, la: float, hg: int, ag: int) -> float:
    """log P(home scores hg, away scores ag) under independent Poissons."""
    def logp(k, lam):
        lam = max(lam, 1e-6)
        return k * math.log(lam) - lam - math.lgamma(k + 1)
    return logp(hg, lh) + logp(ag, la)


def predict(atk, dfn, mu, gamma, h, a):
    lh = mu * gamma * atk.get(h, 1.0) * dfn.get(a, 1.0)
    la = mu * atk.get(a, 1.0) * dfn.get(h, 1.0)
    return lh, la


def bootstrap_diff(a, b, trials=4000, seed=0):
    """CI on mean(a - b) for paired per-match scores."""
    rng = random.Random(seed)
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n
                   for _ in range(trials))
    return means[int(0.025 * trials)], means[int(0.975 * trials)]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-csv", required=True,
                    help="last season's results, as passed to ratings.py")
    ap.add_argument("--weights", default="0,0.1,0.25,0.5,1.0",
                    help="history weights to compare")
    ap.add_argument("--prior-weights", default="6",
                    help="tier-prior strengths to compare alongside")
    ap.add_argument("--start-gw", type=int, default=4,
                    help="first gameweek to predict; earlier ones have too "
                         "little current-season data to be a fair test")
    ap.add_argument("--baseline", type=float, default=0.5,
                    help="history weight currently in use")
    ap.add_argument("--current-prior", type=float, default=6.0,
                    help="prior weight currently in use")
    args = ap.parse_args()

    weights = [float(x) for x in args.weights.split(",")]
    prior_ws = [float(x) for x in args.prior_weights.split(",")]

    boot = R._get("bootstrap-static/", "bootstrap.json")
    fixtures = R._get("fixtures/", "fixtures.json")
    teams = {t["id"]: t for t in boot["teams"]}
    prior = R.tier_prior(teams)

    def had_red(f):
        for st in (f.get("stats") or []):
            if st.get("identifier") == "red_cards" and (st.get("h") or st.get("a")):
                return True
        return False

    played = [f for f in fixtures
              if f.get("team_h_score") is not None
              and f.get("team_a_score") is not None and f.get("event")]
    if not played:
        sys.exit("No scored fixtures.")
    gws = sorted({f["event"] for f in played})
    targets = [g for g in gws if g >= args.start_gw]
    if len(targets) < 3:
        sys.exit(f"Only {len(targets)} gameweek(s) from GW{args.start_gw} — "
                 f"need at least 3.")

    # the historical block is identical for every fit; only its weight varies,
    # so load it once and rescale
    hist_raw = R.load_results_csv(args.results_csv, teams, 1.0, R.RED_CARD_WEIGHT)

    def this_season_before(g):
        out = []
        for f in played:
            if f["event"] >= g:
                continue
            out.append({"h": f["team_h"], "a": f["team_a"],
                        "hg": f["team_h_score"], "ag": f["team_a_score"],
                        "w": R.RED_CARD_WEIGHT if had_red(f) else 1.0})
        return out

    configs = [(w, p) for p in prior_ws for w in weights]
    # The comparison is only honest against the setting actually in use. If it
    # is not in the grid, add it rather than silently substituting the nearest
    # neighbour — an earlier version did that and understated the gap by half.
    current = (args.baseline, args.current_prior)
    if current not in configs:
        configs.append(current)
    scores = {c: [] for c in configs}

    print(f"Walk-forward over GW{targets[0]}-{targets[-1]}: "
          f"{len(targets)} gameweeks, {len(configs)} configurations.\n"
          f"Each gameweek is predicted from matches before it only.\n")

    for g in targets:
        cur = this_season_before(g)
        test = [f for f in played if f["event"] == g]
        for (w, p) in configs:
            hist = [dict(r, w=r.get("w", 1.0) * w) for r in hist_raw] if w > 0 else []
            atk, dfn, mu, gamma = R.fit(hist + cur, list(teams), prior, p)
            for f in test:
                lh, la = predict(atk, dfn, mu, gamma, f["team_h"], f["team_a"])
                scores[(w, p)].append(
                    scoreline_loglik(lh, la, f["team_h_score"], f["team_a_score"]))
        print(f"  GW{g}: {len(test)} matches scored")

    n = len(next(iter(scores.values())))
    print(f"\n{n} matches predicted in total.\n")
    print(f"{'HISTORY':>9}{'PRIOR':>8}{'MEAN LOGLIK':>14}{'vs base':>10}")
    print("-" * 41)
    base_key = current
    base = scores[base_key]
    base_mean = sum(base) / n
    ranked = sorted(configs, key=lambda c: -sum(scores[c]) / n)
    for c in ranked:
        m = sum(scores[c]) / n
        tag = "  <- current" if c == base_key else ""
        print(f"{c[0]:>9.2f}{c[1]:>8.1f}{m:>14.4f}{m - base_mean:>+10.4f}{tag}")

    best = ranked[0]
    print()
    if best == base_key:
        print("The current setting is already the best of those tested.")
    else:
        lo, hi = bootstrap_diff(scores[best], base)
        verdict = ("BETTER" if lo > 0 else
                   "WORSE" if hi < 0 else "no different")
        print(f"Best: history {best[0]}, prior {best[1]}.")
        print(f"  vs current: 95% CI [{lo:+.4f}, {hi:+.4f}] per match "
              f"-> {verdict}")
        if verdict == "BETTER":
            print(f"\n  Change ratings.py to --history-weight {best[0]}"
                  + (f" --prior-weight {best[1]}" if best[1] != 6.0 else ""))
        else:
            print("\n  The difference is within noise. Leave the setting alone.")

    if len(prior_ws) > 1 or prior_ws[0] != args.current_prior:
        print("\n  ! Prior-weight comparisons use today's FPL team strengths "
              "for every\n    gameweek. If FPL has revised them since, a heavy "
              "prior is being shown\n    future information. Trust history-weight "
              "comparisons at a fixed prior;\n    treat prior-weight wins as "
              "unconfirmed.")
    print("\nLog-likelihood rewards confident correct predictions and punishes "
          "confident\nwrong ones. A per-match gain of 0.01 is small but real "
          "if the interval clears zero.")


if __name__ == "__main__":
    main()

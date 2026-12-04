"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes {"ranked": [...]} (at most 10 eligible game ids,
most likely breakout first) to /output/<id>.out.

Method (fitted on the kit's 12 public practice snapshots):
  * per game, a logistic model estimates P(breakout) from level, growth,
    staying power and history length; a single-day jump > 3x is a spike
    that never breaks out and is scored ~0;
  * the week kind is read from the platform drift: the median
    last-7/first-7 daily-visits ratio of established (>= 25k visits)
    games. Below 0.89 the week is a no-breakout week -> empty list;
  * otherwise the list length is max(3, #strong growers), capped at 10,
    where a strong grower is an eligible, non-spike game with >= 6
    nonzero days, recent level > 300 and shrunk daily log-growth > 0.12.

Stdlib only, no network, deterministic.
"""

import json
import math
import os
import sys

# Logistic weights fitted on the 12 public practice snapshots
# (leave-one-case-out: 11/12 pass at the 0.4 bar, total nDCG 7.81/9).
# Feature order: logL, b, logNeed, fav10, sess10, nz7, spike, logAge, cons, b7.
W = [2.023041, 0.076134, 0.280182, 0.395956, 0.365663,
     0.540635, -2.485432, -0.102932, 0.228078, 1.532609]
B0 = -6.023173
MU = [4.668517, 0.022139, 11.446982, 0.507889, 1.341058,
      1.704516, 0.100215, 0.893194, 0.706812, 0.019892]
SD = [1.575144, 0.187176, 0.071477, 0.256479, 0.665169,
      0.575394, 0.300287, 0.395436, 0.191306, 0.144343]

JUMP_THR = 3.0     # a one-day jump above this never broke out (0/233 in dev)
MR_EMPTY = 0.89    # established-games median ratio below this: no-breakout week
STRONG_B = 0.12
STRONG_L = 300.0


def median(vals):
    v = sorted(vals)
    n = len(v)
    if n == 0:
        return 0.0
    if n % 2:
        return float(v[n // 2])
    return (v[n // 2 - 1] + v[n // 2]) / 2.0


def log_slope(pts):
    """Least-squares slope of log(value) vs index for [(i, log y), ...]."""
    n = len(pts)
    xm = sum(p[0] for p in pts) / n
    ym = sum(p[1] for p in pts) / n
    den = sum((p[0] - xm) ** 2 for p in pts)
    if den == 0:
        return 0.0
    return sum((p[0] - xm) * (p[1] - ym) for p in pts) / den


def game_feats(g):
    d = g.get("daily_visits") or []
    visits = g.get("visits") or 0
    nz_idx = [i for i, y in enumerate(d) if y and y > 0]
    nz = [d[i] for i in nz_idx]
    jump = 0.0
    for i in range(1, len(d)):
        if d[i - 1] is not None and d[i - 1] >= 30 and d[i]:
            jump = max(jump, d[i] / d[i - 1])
    level = median(nz[-3:]) if nz else 0.0
    if len(nz) >= 6:
        p3 = median(nz[-6:-3])
        l3 = median(nz[-3:])
        b_raw = math.log(max(l3, 1.0) / max(p3, 1.0)) / 3.0
        w = 1.0
    elif len(nz) >= 2:
        span = max(nz_idx[-1] - nz_idx[0], 1)
        b_raw = math.log(max(nz[-1], 1.0) / max(nz[0], 1.0)) / span
        w = (len(nz) - 1) / 8.0
    else:
        b_raw = 0.10
        w = 0.0
    b = w * b_raw + (1.0 - w) * 0.10
    fav = (g.get("favorites") or 0) / max(visits, 1)
    if len(nz) >= 3 and max(nz[-3:]) > 0:
        cons = min(nz[-3:]) / max(nz[-3:])
    else:
        cons = 1.0
    pts = [(i, math.log(max(y, 1))) for i, y in enumerate(d[-7:]) if y and y > 0]
    b7 = log_slope(pts) if len(pts) >= 3 else b
    # Clamp the staying-power inputs to their valid ranges: a negative
    # favorites share or session length is malformed data, not a signal.
    # (breakout_prob already caps fav at 0.10 and sess at 25, so this
    # changes nothing for valid inputs.)
    return {
        "level": level,
        "b": b,
        "nz": len(nz),
        "jump": jump,
        "fav": max(fav, 0.0),
        "sess": min(max(g.get("avg_session_min") or 0.0, 0.0), 25.0),
        "need": 100000 - visits,
        "age": g.get("days_since_release") or 1,
        "cons": cons,
        "b7": b7,
    }


def breakout_prob(f):
    x = [
        math.log(max(f["level"], 1.0)),
        f["b"],
        math.log(max(f["need"], 1.0)),
        min(f["fav"], 0.10) * 10.0,
        min(f["sess"], 25.0) / 10.0,
        min(f["nz"], 14) / 7.0,
        1.0 if f["jump"] > JUMP_THR else 0.0,
        math.log(max(f["age"], 1)) / 4.0,
        f["cons"],
        f["b7"],
    ]
    z = B0
    for wi, xi, mu, sd in zip(W, x, MU, SD):
        z += wi * (xi - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def rank_games(games):
    def valid_series(d):
        """A usable daily-visits series: a list of numbers, all >= 0.

        Short histories (e.g. 7 days) are valid -- the model shrinks
        growth for them. Anything else (not a list, non-numeric entries,
        negatives) is malformed and the game is skipped outright: one bad
        row used to raise inside the feature code and wipe the whole
        answer to an empty list.
        """
        if not isinstance(d, list) or not d:
            return False
        return all(isinstance(y, (int, float)) and not isinstance(y, bool)
                   and y >= 0 for y in d)

    eligible = [g for g in games
                if (g.get("visits") or 0) < 25000
                and valid_series(g.get("daily_visits"))]
    if not eligible:
        return []
    scored = []
    for g in eligible:
        f = game_feats(g)
        scored.append((breakout_prob(f), g.get("id"), f))
    # Deterministic tie-break: equal probabilities rank by game id. Ids
    # are coerced to str so a single non-string id cannot crash the sort
    # (mixed str/int comparison raises TypeError and would wipe the
    # whole answer); on normal string ids this changes nothing.
    scored.sort(key=lambda t: (-t[0], str(t[1] or "")))
    # Week kind from the established games' median drift.
    est = [g for g in games if (g.get("visits") or 0) >= 25000]
    ratios = []
    for g in est:
        d = g.get("daily_visits") or []
        if valid_series(d) and len(d) >= 2:
            a = median(d[-7:])
            b0 = median(d[:7])
            if b0 > 0:
                ratios.append(a / b0)
    mr = median(ratios) if ratios else 1.0
    if mr < MR_EMPTY:
        return []
    strong = 0
    for _, _, f in scored:
        if (f["jump"] <= JUMP_THR and f["b"] > STRONG_B
                and f["level"] > STRONG_L and f["nz"] >= 6):
            strong += 1
    k = min(10, max(3, strong))
    out = []
    seen = set()
    for _, gid, _ in scored:
        if gid is None or gid in seen:
            continue
        seen.add(gid)
        out.append(gid)
        if len(out) >= k:
            break
    return out


def find_input():
    in_dir = "/input"
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        names = []
    for name in names:
        if name.endswith(".in"):
            return os.path.join(in_dir, name), name[:-3]
    if len(sys.argv) > 1:
        path = sys.argv[1]
        base = os.path.basename(path)
        cid = base[:-3] if base.endswith(".in") else base
        return path, cid
    return None, None


def main():
    in_path, cid = find_input()
    if len(sys.argv) > 2:
        out_path = sys.argv[2]
    elif cid:
        out_path = os.path.join("/output", cid + ".out")
    else:
        out_path = "/output/out.out"
    ranked = []
    try:
        if in_path:
            with open(in_path, "r", encoding="utf-8") as fh:
                snap = json.load(fh)
            games = snap.get("games") or []
            ranked = rank_games(games)
    except Exception:
        ranked = []
    try:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
    except OSError:
        pass
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}))
    os.chmod(out_path, 0o644)


if __name__ == "__main__":
    main()

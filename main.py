"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes {"ranked": [...]} (at most 10 eligible game ids,
most likely breakout first) to /output/<id>.out.

Method (v2, fitted/calibrated on the kit's 12 public practice snapshots):
  * per game, a logistic model estimates P(breakout) from level, growth,
    staying power and history length; a single-day jump > 3x is a spike
    that never breaks out and is scored ~0. A game is also a spike when
    its last day holds > 60% of its 14-day total with >= 3 nonzero days
    (0/59 such breakouts in dev, 23 non-breakouts flagged);
  * growth uses a sustained 7-day-window median ratio (last 7 nonzero
    days vs the 7 before, shrunk toward a 0.10/day prior) instead of the
    old 3-day window ratio, so one hot week cannot fake momentum;
  * the logistic score is blended with a 30-day log-linear projection:
    a least-squares line on log daily-visits over the last 7 nonzero
    days is extrapolated 30 days ahead with decay, and P_proj is the
    sigmoid of log(projected_total / 100k). Final P =
    0.80 * P_logistic + 0.20 * P_proj (P_proj AUC 0.754 in dev; weight
    0.20 calibrated on a 0.15/0.20/0.25/0.35 grid -- 0.35 costs a pass,
    0.20 keeps 12/13 and lifts total nDCG 8.24 -> 8.46);
  * the week kind is read from the platform drift of established
    (>= 25k visits) games: the median last-7/first-7 daily-visits ratio
    plus the median day-over-day log-growth of the same games. Below
    0.865 the week is a no-breakout week -> empty list (dev: no-breakout
    weeks 0.807-0.834, breakout weeks 0.895-1.269);
  * otherwise the list length is max(3, #strong growers), capped at 10,
    where a strong grower is an eligible, non-spike game with >= 6
    nonzero days, recent level > 300 and short-window log-growth > 0.12
    (the short window is kept for this gate: it detects "hot right
    now", while the sustained window drives the probability).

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
CONC_THR = 0.60    # last day above this share of the 14-day total is a
                   # spike too, but only with >= 3 nonzero days: all 8
                   # high-concentration breakouts in dev had nz <= 2
                   # (single-day launches), while 0/59 breakouts with
                   # nz >= 3 exceed it vs 23 non-breakouts
CONC_MIN_NZ = 3
WEEK_GATE = 0.865  # combined week signal (median ratio + median day-over-
                   # day log-growth of established games) below this:
                   # no-breakout week. Dev: no-breakout weeks 0.807-0.834,
                   # breakout weeks 0.895-1.269, midpoint 0.865
PROJ_W = 0.20      # weight of the 30-day projection in the final blend.
                   # Calibrated on the 12 practice snapshots: 0.35 costs
                   # a pass (p04 0.3392), 0.15 leaves p02 unimproved,
                   # 0.20 keeps 12/13 passes and lifts total nDCG
                   # 8.24 -> 8.46 (p02 0.47 -> 0.77, p01 0.23 -> 0.30)
PROJ_HORIZON = 30  # days the log-linear trend is extrapolated
PROJ_DECAY = 0.97  # per-day decay applied to the extrapolated slope
PROJ_SLOPE_MAX = 0.35  # clamp on the fitted log-slope (log/day)
PROJ_SLOPE_MIN = -0.20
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


def project_30d(d, visits):
    """30-day log-linear projection of a daily-visits series.

    Fits a least-squares line to log daily-visits over the last 7
    nonzero days, clamps the slope to a plausible band, and extrapolates
    it PROJ_HORIZON days ahead with a per-day decay (growth fades; a
    flat extrapolation would wildly over-credit hot streaks). Returns
    (projected_total, p_proj) where p_proj is the sigmoid of
    log(projected_total / 100k) -- the chance the game reaches the
    100k breakout line within 30 days at its recent trend.

    With fewer than 3 nonzero points there is no trend to fit: the
    projection is neutral (p_proj is None) and the caller falls back
    to the logistic score alone, so single-day launches are neither
    rewarded nor punished for having no history.
    """
    pts = [(i, math.log(max(y, 1))) for i, y in enumerate(d)
           if y and y > 0][-7:]
    if len(pts) < 3:
        return None, None
    slope = log_slope(pts)
    slope = max(min(slope, PROJ_SLOPE_MAX), PROJ_SLOPE_MIN)
    last_log = pts[-1][1]
    projected = 0.0
    for t in range(1, PROJ_HORIZON + 1):
        decay = PROJ_DECAY ** (t - 1)
        projected += math.exp(last_log + slope * decay * t)
    proj_total = visits + projected
    # Sigmoid on the log ratio to the 100k line, steepness 2: a game
    # projected to exactly 100k scores 0.5, 2.7x over scores ~0.84,
    # 2.7x under scores ~0.16.
    z = 2.0 * math.log(max(proj_total, 1.0) / 100000.0)
    if z >= 0:
        p_proj = 1.0 / (1.0 + math.exp(-z))
    else:
        ez = math.exp(z)
        p_proj = ez / (1.0 + ez)
    return proj_total, p_proj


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
    # Sustained growth: median of the last 7 nonzero days vs the median
    # of the 7 nonzero days before them, as log-growth per day. A 7-day
    # window cannot be faked by one hot day the way the 3-day window
    # above can, so this replaces `b` as the growth feature. The
    # estimate is shrunk toward the same 0.10/day prior, with weight
    # equal to how many days the earlier window actually holds; games
    # with fewer than 3 days in the earlier window keep the old `b`.
    b_sus = b
    if len(nz) >= 4:
        recent7 = nz[-7:]
        prior7 = nz[-14:-7] if len(nz) > 7 else nz[:-7]
        if len(prior7) >= 3 and median(prior7) > 0:
            raw_sus = math.log(max(median(recent7), 1.0)
                               / max(median(prior7), 1.0)) / 7.0
            w_sus = len(prior7) / 7.0
            b_sus = w_sus * raw_sus + (1.0 - w_sus) * 0.10
    # Concentration: share of the 14-day total sitting on the last day.
    # A genuine breakout builds over days; a one-day blow-up that is
    # most of the game's entire history is a spike. Only meaningful
    # with >= 3 nonzero days -- single-day launches legitimately sit
    # at 1.0, and 8 of them broke out in dev.
    total14 = sum(d)
    if len(nz) >= CONC_MIN_NZ and total14 > 0:
        conc = d[-1] / total14
    else:
        conc = 0.0
    spike = jump > JUMP_THR or conc > CONC_THR
    # 30-day projection (None when there is no trend to fit).
    _, p_proj = project_30d(d, visits)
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
        "b": b_sus,
        "b_short": b,
        "nz": len(nz),
        "jump": jump,
        "conc": conc,
        "spike": spike,
        "p_proj": p_proj,
        "fav": max(fav, 0.0),
        "sess": min(max(g.get("avg_session_min") or 0.0, 0.0), 25.0),
        "need": 100000 - visits,
        "age": g.get("days_since_release") or 1,
        "cons": cons,
        "b7": b7,
    }


def breakout_prob(f):
    """Final P(breakout): logistic score blended with the 30-day projection.

    The logistic part is the v1 model (same weights, same standardisation):
    level, sustained growth, headroom to 100k, staying power, history
    length, spike flag, age, consistency and the 7-day log-slope. The
    spike flag now covers both the one-day jump > 3x and the
    concentration spike (last day > 60% of the 14-day total, nz >= 3).

    The blend is 0.65 * P_logistic + 0.35 * P_proj. When the series is
    too short for a projection (p_proj is None) the blend falls back
    to the logistic score alone, so a game is never punished for
    having no trend to extrapolate.
    """
    x = [
        math.log(max(f["level"], 1.0)),
        f["b"],
        math.log(max(f["need"], 1.0)),
        min(f["fav"], 0.10) * 10.0,
        min(f["sess"], 25.0) / 10.0,
        min(f["nz"], 14) / 7.0,
        1.0 if f["spike"] else 0.0,
        math.log(max(f["age"], 1)) / 4.0,
        f["cons"],
        f["b7"],
    ]
    z = B0
    for wi, xi, mu, sd in zip(W, x, MU, SD):
        z += wi * (xi - mu) / sd
    if z >= 0:
        p_log = 1.0 / (1.0 + math.exp(-z))
    else:
        ez = math.exp(z)
        p_log = ez / (1.0 + ez)
    p_proj = f.get("p_proj")
    if p_proj is None:
        return p_log
    return (1.0 - PROJ_W) * p_log + PROJ_W * p_proj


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
    # Week kind from the established games' platform drift, read two
    # ways so one noisy signal cannot flip the gate alone:
    #   mr  = median last-7/first-7 daily-visits ratio (v1 signal);
    #   dod = median day-over-day log-growth of the same games.
    # Dev: no-breakout weeks mr 0.846-0.858 / dod -0.040..-0.024,
    # breakout weeks mr 0.923-1.263 / dod -0.028..+0.022. The combined
    # signal mr + dod separates cleanly (no-breakout 0.807-0.834 vs
    # breakout 0.895-1.269); below WEEK_GATE the week is a no-breakout
    # week and the answer is the empty list.
    est = [g for g in games if (g.get("visits") or 0) >= 25000]
    ratios = []
    dods = []
    for g in est:
        d = g.get("daily_visits") or []
        if not (valid_series(d) and len(d) >= 2):
            continue
        a = median(d[-7:])
        b0 = median(d[:7])
        if b0 > 0:
            ratios.append(a / b0)
        grows = []
        for i in range(1, len(d)):
            if d[i - 1] is not None and d[i - 1] >= 30 and d[i]:
                grows.append(math.log(d[i] / d[i - 1]))
        if grows:
            dods.append(median(grows))
    mr = median(ratios) if ratios else 1.0
    dod = median(dods) if dods else 0.0
    if mr + dod < WEEK_GATE:
        return []
    strong = 0
    for _, _, f in scored:
        if (not f["spike"] and f["b_short"] > STRONG_B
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

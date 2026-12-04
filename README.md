# Undervisited Radar: Rank the Next Roblox Breakout

Entry for the make.fun bounty
[Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4).

![bounty](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)
![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/freysiatiara/undervisited-radar-20261204/rank.svg)
![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/freysiatiara/undervisited-radar-20261204/reward.svg)

## What it does

`main.py` reads one snapshot of Roblox game records from `/input/<id>.in`
and writes a ranked shortlist of at most 10 game ids (under 25,000 visits)
most likely to pass 100,000 visits within the next 30 days to
`/output/<id>.out`. Python 3.13, standard library only, no network,
deterministic, well inside the 2-second cap.

## Method (v2)

Calibrated on the kit's 12 public practice snapshots: 12 of 13 dev
cases pass (92/100 points; the one miss, p01 at 0.30, fails in every
model variant tried), total nDCG 8.49/9.0.

1. **Per-game breakout probability** — a logistic model over level
   (median of the last 3 nonzero days), sustained daily log-growth,
   recent 7-day log-slope, growth consistency (min/max of the last 3
   nonzero days), favorites share, session length, headroom to 100k,
   history length and age. Growth is now the *sustained* 7-day-window
   median ratio (last 7 nonzero days vs the 7 before, shrunk toward a
   0.10/day prior), so one hot week cannot fake momentum; the old
   3-day-window growth is kept only for the strong-grower gate, where
   "hot right now" is what matters. A single-day jump over 3x is a
   spike: in the dev data 0 of 233 such games ever broke out, so they
   score ~0. A game is also a spike when its last day holds over 60%
   of its 14-day total with ≥ 3 nonzero days (0 of 59 breakouts vs 23
   non-breakouts in dev). Inputs are validated first (a malformed
   daily-visits series is skipped outright, negative favorites/session
   values are clamped to their valid range) and equal-probability ties
   break deterministically on game id.
2. **30-day log-linear projection** — a least-squares line fitted to
   log daily-visits over the last 7 nonzero days is extrapolated 30
   days ahead with a per-day decay, and P_proj is the sigmoid of
   log(projected total / 100k). The final score is 0.80 · P_logistic +
   0.20 · P_proj (weight calibrated on a 0.15/0.20/0.25/0.35 grid; the
   projection alone separates breakouts with AUC 0.754). Games too
   short for a trend fall back to the logistic score alone.
3. **Week kind from platform drift** — the median last-7/first-7
   daily-visits ratio of established (≥ 25k visits) games *plus* the
   median day-over-day log-growth of the same games. Below a combined
   0.865 the week is a no-breakout week (dev: 0.807–0.834 vs
   0.895–1.269 for breakout weeks) and the answer is the empty list —
   a pick there scores 0, an empty list scores 1.
4. **List length** — `max(3, #strong growers)`, capped at 10. A strong
   grower is an eligible, non-spike game with ≥ 6 nonzero days, recent
   level > 300 and short-window daily log-growth > 0.12. Quiet weeks
   get short lists (extra picks dilute the score), viral weeks fill
   all 10 slots (the denominator is already capped, so extra picks
   are free).

## Run locally

```sh
python3 main.py examples/input/p01.in /tmp/p01.out
```

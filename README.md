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

## Method

Calibrated on the kit's 12 public practice snapshots (leave-one-case-out:
11 of 12 pass at the 0.4 bar).

1. **Per-game breakout probability** — a logistic model over level
   (median of the last 3 nonzero days), shrunk daily log-growth, recent
   7-day log-slope, growth consistency (min/max of the last 3 nonzero
   days), favorites share, session length, headroom to 100k, history
   length and age. A single-day jump over 3x is a spike: in the dev data
   0 of 233 such games ever broke out, so they score ~0. Inputs are
   validated first (a malformed daily-visits series is skipped outright,
   negative favorites/session values are clamped to their valid range)
   and equal-probability ties break deterministically on game id.
2. **Week kind from platform drift** — the median last-7/first-7
   daily-visits ratio of established (≥ 25k visits) games. Below 0.89
   the week is a no-breakout week (dev: 0.846–0.858 vs 0.923–1.263 for
   breakout weeks) and the answer is the empty list — a pick there
   scores 0, an empty list scores 1.
3. **List length** — `max(3, #strong growers)`, capped at 10. A strong
   grower is an eligible, non-spike game with ≥ 6 nonzero days, recent
   level > 300 and shrunk daily log-growth > 0.12. Quiet weeks get
   short lists (extra picks dilute the score), viral weeks fill all 10
   slots (the denominator is already capped, so extra picks are free).

## Run locally

```sh
python3 main.py examples/input/p01.in /tmp/p01.out
```

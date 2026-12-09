# DRF: how much space does a defence leave?

Giuseppe Piccininni · Analytics Cup 2.0, Defensive Positioning · Video: <YouTube link>

## What I built

drsframe or DRF reads SkillCorner tracking data at 10 Hz and answers one question about every attack a team faces: how much space did this defence leave, compared with what an average A-League defence leaves against the same attack? The answer is a ratio, where 1 is an average defence and 4 is four times its space.

![Figure 1: same attack, two defences](https://raw.githubusercontent.com/Peppone248/analytics_cup_2.0_drs/main/docs/figures/fig1_two_responses.png)

*Figure 1. A ball carry near the box. Left: Auckland FC (v Melbourne Victory, minute 19) leave over four times the normal space and concede a shot. Right: CC Mariners, the best observed response to a similar attack, leave 1.2 times and concede none. Red arrow: open passing lane. Black tick: normal space.*

The index is called DRF, which stands for Defensive Response Framework, with two channels: open passing lanes (DRF_opt) and space around the carrier (DRF_car).

## Why

Shots conceded depend on what the attacker does next, so a defence can leave a man free and get away with it. They also track how strong the opponent is: across 39 team-matches, shots conceded rise with the opponent's attacking danger measured in its other matches (Spearman ρ = +0.37, p = 0.02), DRF does not (+0.07). And they are the least stable team number I measured (split-half r over 12 teams: 0.36, against 0.73 for passing-lane coverage and 0.61 for DRF).

## How

1. **Space conceded (X).** A time-to-intercept model [1, 2] (reaction time 0.7 s, top speed 7 m/s; 7.7 m/s measured here) gives the chance that a defender intercepts a pass to each teammate or reaches the carrier. A teammate is an option worth the EPV he adds [3, 4]: EPV at his position minus at the ball. X sums that value times the chance that no defender intercepts in time (the option is uncovered), plus the carrier's EPV times the chance that no defender reaches him within about 1.5 s.
2. **Average defence (X̂).** A gradient-boosting model (scikit-learn, Poisson loss) predicts X from the attack alone (ball, attackers' positions and velocities), never the defenders. It is trained out of fold, grouped by match. Neither the EPV surface nor X̂ sees the defenders: they enter only through the interception model, so R is the defence's share. SkillCorner's phase is left out because it is labelled after the fact.
3. **Response (R = X̂ − X).** Positive means better than an average defence (Figure 1 shows X/X̂). DRF is the mean of R over a team's attacks, weighted by danger. An attack is a possession or an off-ball run (SkillCorner dynamic events [4]); danger is the EPV at the possession's start, or the run's xthreat. I take its log, standardise it per event type (z) and weight by Φ(z), the normal CDF. A critical episode has z > 1 and R < 0.

The tests use R from the two seconds before an attack starts, so shots cannot leak into it.

## Does it work?

20 matches, 27,982 attacks; logistic regressions with errors clustered by match.

![Figure 2: real defence against placebo](https://raw.githubusercontent.com/Peppone248/analytics_cup_2.0_drs/main/docs/figures/fig2_real_vs_placebo.png)

*Figure 2. Odds ratio per SD of better-than-expected response, at equal danger (and run subtype). Placebo: same attack, team and match, with the defenders' positions from 90 s or 300 s earlier. Turnover: the attackers lose the ball.*

The geometry alone works: a target's coverage before the kick predicts who touches the ball first (AUROC 0.87, 14,925 passes). Leaving each match out in turn, R improves run → shot log-loss in 14 of 20. One frame adds nothing: attack context already predicts a shot within 5 s (AUROC 0.93), and the defence adds ΔAUROC +0.0005 (95% CI −0.0007 to +0.0017).

## What it means

The signal lies in where the defence stood at that moment. Team quality, match context and the attack itself are unchanged in the placebo, yet every effect returns to about 1 (Figure 2).

Pressure on the carrier wins the ball back (+24% odds of a turnover per SD); lane coverage prevents shots after runs (−10%) without changing who receives the ball. The two channels are almost uncorrelated (r = 0.04).

`drsframe run` writes `attacks_ranked.csv`: one row per attack with danger z, R and a critical flag (about 1,650). `drsframe video` shows each critical episode next to the highest-R attack among analogues: same event type and subtype, similar attacking context, X̂ within a factor 1.5, another match and team, at least five candidates.

## Limits

- Association only, from one league and one season. Most teams have 2 to 4 matches, too few to rank them by score.
- About 18% of passes are aerial and use ground-ball geometry (`CHANGELOG.md`).

## Open source and reuse

MIT licence, `pip install -e .`. The core (X, X̂, R, DRF) works on a plain `MatchData` object; only `io.py`, `value.py` (EPV surface) and `events.py` are SkillCorner-specific, and I have not tried another provider. I used only SkillCorner open data and no proprietary software.

## Reproduce

Python 3.10 or later (reproduced on 3.13), Git LFS, ffmpeg for video.

```bash
git clone https://github.com/SkillCorner/opendata.git
cd opendata && git lfs install && git lfs pull && cd ..
git clone https://github.com/Peppone248/analytics_cup_2.0_drs.git
cd analytics_cup_2.0_drs
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements-lock.txt && pip install -e .
python DRS/drsframe/scripts/reproduce.py --data ../opendata/data/matches --placebo --tests
drsframe video --data ../opendata/data/matches --cache cache --out out/run --top 10
```

Results are in `out/run/`. Figure 1 is the last card of `top05_2017461.mp4`.

## References

1. W. Spearman, "Beyond Expected Goals", MIT Sloan Sports Analytics Conference, 2018.
2. J. Bekkers, "Pressing Intensity: An Intuitive Measure for Pressing in Soccer", arXiv:2501.04712, 2025.
3. J. Fernández, L. Bornn, D. Cervone, "A framework for the fine-grained evaluation of the instantaneous expected value of soccer possessions", Machine Learning 110, 2021.
4. SkillCorner open data and EPV documentation, github.com/SkillCorner/opendata.

# DRF: how much space does a defence leave?

Giuseppe Piccininni · Analytics Cup 2.0, Defensive Positioning · Video: <YouTube link>

## What I built

drsframe reads SkillCorner tracking data at 10 Hz and answers one question about every attack a team faces: how much space did this defence leave, compared with what an average A-League defence leaves against the same attack? The answer is a multiple of normal.

In Figure 1, Melbourne City leave their #9 free and concede more than four times the normal space. The move ends in a shot. In another match, Auckland FC face a similar attack and leave 0.3 times.

![Figure 1: Melbourne City v Macarthur, minute 1, coach's-board freeze frame](https://raw.githubusercontent.com/Peppone248/analytics_cup_2.0_drs/main/docs/figures/fig1_board.png)

*Figure 1. Melbourne City v Macarthur, minute 1. The red corridor is a passing lane nobody covers.*

The index is called DRF, which stands for Defensive Responsive Framework, with two channels: open passing lanes (DRF_opt) and space around the carrier (DRF_car). Each critical episode, a dangerous attack defended worse than expected, gets a coach's-board clip.

## Why

Shots and goals conceded judge a defence by what the attacker did next. A defence can leave a man free and get away with it, and another can defend well and still concede. Shots conceded are also the least stable team number I measured (split-half r over 12 teams: 0.36, against 0.72 for passing-lane coverage, 0.61 for DRF). I wanted to judge the response in every attack, shot or not.

## How

1. **Space conceded (X).** Time-to-intercept geometry gives, for each frame, the chance that a defender reaches each passing option and the carrier. Parameters come from the literature (reaction 0.7 s, top speed 7 m/s). Each uncovered option is valued with SkillCorner's EPV. X is the value left uncovered.
2. **Average defence (X̂).** A gradient-boosting model (scikit-learn, Poisson loss) predicts X from the attack alone: ball, attackers' positions and velocities. It sees no defenders and is trained out of fold, grouped by match, so no match is judged by a model that saw it.
3. **Response (R = X̂ − X).** Positive means better than an average defence. DRF is the mean of R over a team's attacks, weighted by danger (runs by xthreat, possessions by EPV).

R is measured in the second before an attack starts, and shots never enter the formulas. I only use them to test it.

## Does it work?

| Test (20 matches, 27,982 attacks) | Result |
|---|---|
| Frame level: does space add to attack context when predicting a shot within 5 s? | No: ΔAUROC +0.0007 (95% CI −0.0007 to +0.0020) |
| Response before a run → shot (9,869 runs) | OR 0.86 per SD, p = 0.001 |
| Passing-lane channel only | OR 0.90, p = 0.001; no effect on being targeted (0.99) or receiving (0.98) |
| Carrier channel → ball loss (18,040 possessions) | OR 1.24 per SD, p = 8e-9 |
| Placebo: same team's defence from 90 s / 300 s earlier | OR 1.00 / 1.01, p = 0.99 / 0.91 |
| Leave-one-match-out, run → shot | Response improves log-loss in 14 of 20 matches |

*Table 1. Logistic regressions with danger and subtype controls, standard errors clustered by match. Source: `out/run/validation*.csv`, `out/run/placebo/`.*

## What it means

The channels do different jobs. Pressing the carrier wins the ball (odds of a loss +24% per SD). Covering lanes cuts shots after runs (odds −10% per SD). They are almost uncorrelated (r = 0.04), so a staff can measure and train them separately.

Each of the 1,648 critical episodes comes with a clip, a freeze frame at the moment of most space, and the same attack as defended by the team with the best observed response (another match, at least five analogues, nothing simulated).

Most teams have 2 to 4 matches, so team scores are a monitoring signal, not a ranking.

## Limits

- Association, not cause, from one league and one season. One SD of better response goes with about 14% lower odds of a shot after a run.
- One frame of defensive geometry does not predict the next shot (Table 1, first row). The signal appears when I judge the response to a whole attack.
- Possession → shot is weaker: it helps in 9 of 20 matches and loses significance without Auckland FC (7 of the 20 matches, p = 0.14). Run → shot holds without them (OR 0.85, p = 0.02).
- About 18% of passes are aerial. I model them with ground-ball geometry, tested two fixes with small gains, and left both out (`CHANGELOG.md`).
- Physical parameters come from the literature; fitting them to pass data made team scores less stable.

## Open source and reuse

MIT licence, `pip install -e .`. The code for X, X̂, R and DRF works on a plain `MatchData` object. Only the loaders (`io.py`), the EPV surface (`value.py`) and the event tables (`events.py`) are SkillCorner-specific, so another provider needs new versions of those three. I have not tried one.

I used only SkillCorner open data (A-League 2024/25) and no proprietary software. The video font (IBM Plex Sans Condensed) is bundled under the SIL OFL.

## Reproduce

Python 3.10 or later (reproduced on 3.13), Git with Git LFS, about 3 GB of disk, ffmpeg for video.

```bash
git clone https://github.com/SkillCorner/opendata.git
cd opendata && git lfs install && git lfs pull && cd ..

git clone https://github.com/Peppone248/analytics_cup_2.0_drs.git
cd analytics_cup_2.0_drs
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements-lock.txt
pip install -e .

# pipeline, validation, placebo, figures, tests (5-15 min, placebo doubles it)
python DRS/drsframe/scripts/reproduce.py --data ../opendata/data/matches --placebo --tests

# clips and freeze frames of the ten top episodes
drsframe video --data ../opendata/data/matches --cache cache --out out/run --top 10
```

Results land in `out/run/`; Figure 1 is the freeze frame `top06_2006229`. Each design choice, with its number, is in `DRS/drsframe/CHANGELOG.md`.

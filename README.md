# FIFA World Cup 2026 Predictor

An end-to-end machine learning pipeline that predicts FIFA World Cup 2026 match outcomes and
simulates the entire tournament — group stage through final — to estimate each of the 48
teams' probability of winning the championship.

## Overview

This project combines historical international football data (1993–2026), a self-computed
**tournament-weighted Elo rating system**, and a **LightGBM** multiclass classifier to predict
match outcomes (home win / draw / away win). These predictions drive a **Monte Carlo simulation**
(10,000 runs) of the full WC2026 bracket — including FIFA's official Round-of-32 fixture
structure — to produce championship probability estimates for every qualified team.

## Approach

**Data sources**
- International match results, 1993–2026 (~28K matches)
- FIFA World Ranking snapshots, 1992–2024

**Feature engineering**
- **Tournament-weighted Elo ratings**: a custom Elo implementation where the K-factor scales
  with match importance (World Cup = 40, continental cups = 30, qualifiers = 15, friendlies =
  10). This was chosen over raw FIFA rankings because FIFA's published rankings were a stale
  snapshot (frozen mid-2024) by the time of the 2026 tournament and didn't reflect teams'
  current form — most notably underrating teams like France whose World Cup performances
  weren't weighted any higher than routine friendlies under a flat Elo.
- **Recent form**: rolling average of points-per-game and goal difference over each team's last
  10 matches.
- **Neutral venue flag**: since WC2026 is co-hosted by the USA, Mexico, and Canada, almost all
  matches are effectively neutral-venue for the other 45 teams.

**Model**
- LightGBM multiclass classifier (`objective="multiclass"`, `num_class=3`)
- Time-based train/test split (train on pre-2018 data, evaluate on 2018+) to avoid leakage and
  get an honest performance estimate
- Final model retrained on all available data before simulation

**Simulation**
- Group stage: round-robin simulation per group, ranked by points (ties broken randomly)
- Knockout qualification: top 2 per group (24 teams) + best 8 of 12 third-placed teams (8 teams)
  = 32 teams
- Round of 32: follows FIFA's official fixed bracket structure
- Knockout rounds simulated until a champion emerges; drawn matches resolved via a
  penalty-shootout proxy weighted by Elo

## Results

Model performance on held-out 2018+ matches:
- **Accuracy**: ~59% (3-class problem; random baseline ≈ 33%)
- **Log loss**: ~0.90

Top championship probabilities (10,000-simulation Monte Carlo run):

| Rank | Team | Win Probability |
|------|------|------------------|
| 1 | Spain | 19.09% |
| 2 | Argentina | 17.73% |
| 3 | France | 12.63% |
| 4 | Brazil | 5.57% |
| 5 | England | 5.14% |
| 6 | Portugal | 5.02% |
| 7 | Morocco | 4.56% |
| 8 | Germany | 4.30% |
| 9 | Netherlands | 4.26% |
| 10 | Japan | 3.09% |

## How to Run

1. Install dependencies:
   ```bash
   pip install pandas numpy lightgbm scikit-learn jupyter
   ```
2. Place the following data files in the project directory:
   - `results.csv` — historical match results
   - `rankings.csv` — FIFA ranking snapshots
3. Open and run `fifa_wc2026_predictor.ipynb` top to bottom in Jupyter.

## Known Limitations & Future Work

- **Round of 32 bracket**: the fixed winner/runner-up pairings follow FIFA's official structure,
  but assignment of specific third-placed teams to the four "best third" bracket slots falls
  back to a random assignment for qualifying combinations not covered by the primary rule set.
- **Group-stage tiebreaks**: ties on points are currently broken randomly rather than by
  simulated goal difference.
- **Elo vs. squad reputation**: results-based ratings can lag behind perceived current squad
  quality during managerial transitions or injury-heavy periods.
- **No head-to-head feature**: omitted due to the computational cost of a row-by-row historical
  lookup across ~28K matches — a candidate for v2.
- **No player-level data**: injuries, suspensions, and squad changes aren't modeled.

## Tech Stack

Python, pandas, NumPy, LightGBM, scikit-learn, Jupyter

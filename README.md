# Poker-hand-tilt

Capstone project on detecting tilt in poker hand histories. Real hand histories do not say when a player is tilting, so this repo has two parts. The first part analyzes 100NL and 200NL hands and checks whether betting looks unusual after big losses or bad beats, and whether a high score is followed by worse results or a shorter session. The second part is a PokerKit simulation where we control tilt, which lets us measure detection accuracy and test warning rules.

## Files

- `parse_poker_tilt.py`: parses a PHH or PHHS hand history file into one row per player-hand. It replays each hand action by action and records position, action counts, total, average, and max bet, bet-to-stack ratio, final pot, whether the hand went to showdown, and hand profit. It also adds history from earlier hands only (previous hand profit, profit over the last 5 and 10 hands, current loss streak), an expanding baseline for each player, and deviations from that baseline. Run it with `python parse_poker_tilt.py hands.phhs -o poker_tilt_cleaned.csv`. Needs Python 3.11+ for `tomllib`, plus numpy and pandas.

- `Poker_Tilt_Preprocessing.ipynb`: turns raw hand histories into the `decisions`, `hands`, and `bets` parquet tables used by the real-data notebooks. Works for 100NL or 200NL by changing `FOLDER` and `TAG` at the top.

- `PokerTilt.ipynb`: main real-data pipeline. It cleans the bets, runs the chronological baseline comparison, builds out-of-fold residuals with players held out, and splits each player's sessions into calibration and test periods. From the calibration period it fits a per-street personal model of bet size and computes anomaly score `s`. It also defines large losses and large wins using a robust z-score from the player's typical hand result (cutoff -2 or 2), and exports `bets_scored{SUFFIX}.parquet` and `decision_scores{SUFFIX}.parquet`. Use `TAG = ''` for 100NL and `'200NL'` for replication.

- `PokerTilt_RealProxy.ipynb`: checks whether a high action + size score on real hands is followed by worse results over the next 10 hands or by the session ending within 10 hands. It compares each player with their own average, controls for a large loss in the last 5 hands, clusters standard errors by session, and plots outcomes by score decile.

- `PokerTilt_PlayerTracking.ipynb`: shows one session hand by hand with the score and flags, and average behavior around large losses.

- `PokerTilt_Continuous.ipynb`: repeats the loss and tilt questions with continuous outcomes, and adds a placebo test that moves losses to random hands within a session.

- `PokerTilt_Wins_BadBeats.ipynb`: standalone 100NL wins and bad-beat analysis. A bad beat is a heads-up all-in called before the river where both hole-card pairs and the full board are known, the loser had at least 70% equity, and lost at least 30 BB. Equity is enumerated exactly for flop and turn runouts and sampled for preflop. It compares `s > 2` flag rates in the next 5 player-hands and writes to `wins_100NL_outputs/` and `badbeat_100NL_outputs/`.

- `Poker_Tilt_Demo (1).ipynb`: presentation demo with four stages: preprocessing columns, next-hand bet size by loss size, bet size for 10 hands after a loss above 30 BB, and bad-beat results. The bad-beat stage has an equity function that enumerates every remaining board with treys.

- `PokerTilt_Simulation.ipynb`: PokerKit simulation with 60 players from TAG, LAG, station, and nit archetypes. Players have a hidden tilt level that rises after losses and bad beats. Used to measure detection accuracy, estimate the cost of tilt, and compare warning rules.

- `PokerTilt_BettingLine_Improvement.ipynb`: tests adding 12 pre-decision betting-line features to the original 10-feature model (V1 vs V2). The new features are in three groups: action counts and calls, aggression history, and financial context. It includes a leakage check that changes the current and future actions to make sure the features do not move.

- `PokerTilt_BettingLine_Ablation.ipynb`: runs 20 configurations, adding and removing each feature group and each individual betting-line feature.

- `PokerTilt_Ablation_Validation.ipynb`: repeats the V1 vs V2 comparison on the recalibrated simulation with a corrected evaluation filter.

- `PokerTilt_Circularity.ipynb`: checks how much the loss-triggered warning depends on tilt always following losses in the simulator, by adding random tilt jumps that are not caused by losses.

- - `PokerTilt_Figures.ipynb`: makes every chart in the final report and the presentation demo (post-loss bet size by loss size, average score around large losses, post-loss fade at both stakes, a single session plot, cost of tilt, and the four demo player trackers). Reads the scored parquet files from `PokerTilt.ipynb`. Set `DATA` and `OUT` in the first cell.

## Requirements

- Python 3.11 or newer for `parse_poker_tilt.py`, which uses `tomllib`.
- Jupyter Notebook or Google Colab to run the `.ipynb` files.
- Python packages used across the project: `numpy`, `pandas`, `pyarrow` (parquet files), `matplotlib` (plots), `scikit-learn` (models and metrics), `pokerkit` (simulation), and `treys` (bad-beat board enumeration).
- No database or external service is required. The raw hand histories and large intermediate data files are not included in the repo.

## Installation and setup

1. Get the repository files into a local folder or a Google Colab session.
2. For a local setup, create a virtual environment and install the packages:

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS or Linux
source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install numpy pandas pyarrow matplotlib scikit-learn pokerkit treys jupyter
```

3. Start Jupyter from the repository folder:

```bash
jupyter notebook
```

4. Put the hand histories or generated parquet/csv files where the notebooks expect them, or update the path variables (`TAG`, `DATA`, `ROOT`, or the Colab Drive path) at the top of each notebook.

Most notebooks use a `TAG` variable to choose the stake: `TAG = ''` for 100NL and `TAG = '200NL'` for replication. Some Colab cells pull a SHA-locked `PokerTilt_Simulation.ipynb` from GitHub so the scoring code stays the same. If you run offline, use a local copy of that same notebook and update the download or path cell.

## Running and using the project

Run notebooks from top to bottom after updating their path settings. A typical order is:

1. **Optional standalone parse:** run `python parse_poker_tilt.py hands.phhs -o poker_tilt_cleaned.csv` to turn one hand-history file into a cleaned player-hand CSV.
2. **Preprocess raw hands:** open `Poker_Tilt_Preprocessing.ipynb`, set `FOLDER` and `TAG` at the top, and run all cells. This creates the `decisions`, `hands`, and `bets` parquet tables for 100NL, and can be repeated for 200NL.
3. **Main real-data pipeline:** open `PokerTilt.ipynb`, set `TAG = ''` for 100NL or `TAG = '200NL'` for replication, and run all cells. It writes `bets_scored{SUFFIX}.parquet` and `decision_scores{SUFFIX}.parquet`.
4. **Real-data analyses:** run the notebooks that match the question: `PokerTilt_RealProxy.ipynb` for next-10-hand results and session end, `PokerTilt_PlayerTracking.ipynb` for single-session tracking, `PokerTilt_Continuous.ipynb` for continuous outcomes and placebo losses, `PokerTilt_Wins_BadBeats.ipynb` for wins and bad beats, and `Poker_Tilt_Demo (1).ipynb` for the presentation demo.
5. **Simulation:** run `PokerTilt_Simulation.ipynb` to produce the simulated decisions, players, and warning-rule results. Then run `PokerTilt_BettingLine_Improvement.ipynb` for V1 vs V2, `PokerTilt_BettingLine_Ablation.ipynb` for the 20 feature configurations, `PokerTilt_Ablation_Validation.ipynb` for recalibrated validation, and `PokerTilt_Circularity.ipynb` for the random-tilt check.

## Data files

Hand histories and the parquet/csv outputs are not in the repo. The notebooks read these files:

- `bets.parquet`, `decisions.parquet` and the `*_200NL.parquet` versions, from preprocessing.
- `bets_scored*.parquet`, `decision_scores*.parquet`, from `PokerTilt.ipynb`, used by the tracking and real proxy notebooks.
- `classified_losses.csv`, `post_event_comparison.csv`, `coverage.csv`, bad-beat outputs used by the demo.
- `sim_decisions.parquet`, `sim_players.csv`, and `sim_decisions_with_line_features.parquet`, simulation outputs used by the betting-line notebooks.

Paths are set at the top of each notebook (`TAG`, `DATA`, `ROOT`, or the Colab Drive path). Change them to where your files are. Most notebooks were run in Google Colab, and some cells pull a SHA-locked `PokerTilt_Simulation.ipynb` from GitHub so the scoring code stays the same.

## Results

- Real 100NL hands: a high action + size score was not followed by worse next-10-hand results (+0.008, p = 0.41). The odds ratio for the session ending within 10 hands was 1.06 (p = 0.26).
- Bad beats, 100NL: 35,816 of 323,464 hands showed both hole-card pairs. 1,098 losses met the criteria, with 116 bad beats and 982 other large all-in losses. In the next five hands, 3 of 83 bets after bad beats were flagged (3.6%) vs 33 of 616 (5.4%) after other large all-in losses. The overall baseline is 3.6%, and one more flagged bet would move the bad-beat rate to 4.8%.
- Betting-line study: AUC was 0.5832 for the 10-feature model and 0.5835 for the 22-feature model on 61,458 held-out bets. No ablation configuration moved AUC by more than 0.001. On the recalibrated simulation, AUC was 0.5968 vs 0.5978 on 38,402 test bets, and at the same 958 flagged bets the 22-feature model caught 2 more tilted bets.

## Notes

- A flag means bet size was unusual for that player, not proof of tilt. Real hands have no tilt labels, so the real-data tests show association only.
- The bad-beat test only covers hands where both hole-card pairs were revealed, and leaves out multiway and river all-ins. The 3.6% bad-beat rate rests on 3 flagged bets.
- Simulation tilt comes from rules, not measured emotions.
- Preflop equity in the bad-beat script is estimated from sampled runouts. Flop and turn runouts are exact.

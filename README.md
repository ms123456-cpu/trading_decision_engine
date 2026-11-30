# Trading Decision Engine

An integrated AI system that decides BUY, SELL or HOLD each day on the KSE100 index. Built for the AI course term project (Fall 2026), Kinnaird College for Women, Lahore.

## Overview
The system combines three algorithms:
- **Fuzzy logic:** scores the market situation from RSI, moving-average crossover and portfolio exposure.
- **Propositional rules:** safety checks that approve or veto the proposed action (cash, shares and exposure limits).
- **Simulated annealing:** tunes the fuzzy settings and thresholds on historical (train) data.

Results are compared against two baselines (a standard RSI rule and buy-and-hold) and an untuned version of the system, using a backtester.

## Dataset
"Pakistan Stock Exchange KSE100 20 Years" by Ali Raza Maher (Kaggle: Aleemaher)
https://www.kaggle.com/datasets/aleemaher/psx-kse100-20-years
Daily KSE100 data, 1 Jan 2004 to 2 Aug 2024. Accessed 8 November 2026.

## Project Structure
- `data/raw/`: original Kaggle file, unchanged
- `data/processed/`: cleaned `train.csv` (2004 to 2019) and `test.csv` (2020 to Aug 2024), with indicators
- `notebooks/`: data cleaning notebook (raw file to `train.csv` and `test.csv`)
- `src/`:
  - `config.py`: backtester rules (starting cash, trade size, fee)
  - `fuzzy_engine.py`: fuzzy sets, 11 rules and score
  - `rules.py`: propositional safety checks
  - `decide.py`: fuzzy score, proposed action, rule check, final action
  - `backtester.py`: day-by-day trading simulation
  - `metrics.py`: return, Sharpe ratio, max drawdown, win rate, trades
  - `baselines.py`: RSI rule and buy-and-hold
  - `annealing.py`: simulated annealing
  - `run_experiments.py`: runs everything
- `results/`: result tables, tuned settings and plots
- `report/`: final report and architecture diagram

## Setup and Run
Tested with Python 3.14.
1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`
3. Make sure `data/processed/train.csv` and `data/processed/test.csv` exist (they are created by the data cleaning notebook).
4. From the project root, run: `python src/run_experiments.py`

The run takes under a minute. It prints the train and test results, and saves them in `results/` (`tables/`, `plots/` and `best_params.json`). Optional: `--steps` (annealing steps, default 300) and `--seed` (default 42).

## Results (test period, 2020 to Aug 2024)
| System | Return | Sharpe | Max drawdown | Trades |
|---|---|---|---|---|
| Buy and hold | 88.95% | 0.875 | -37.00% | 1 |
| RSI rule | 9.48% | 0.231 | -32.17% | 408 |
| Fuzzy + rules (untuned) | 28.17% | 0.606 | -24.90% | 54 |
| Fuzzy + rules + annealing (tuned) | 46.13% | 0.799 | -25.49% | 28 |

See the report for the full analysis and limitations.

## AI Assistance
The code, report and slides were developed with the help of an AI assistant (Claude, by Anthropic). The team ran the code on the real data and checked the outputs.

## Team
- Insha Rukhsar
- Mirha Shakeel
- Noor e Sehr Ali

## Status
Complete

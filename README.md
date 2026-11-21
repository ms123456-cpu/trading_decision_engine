# Trading Decision Engine

An integrated AI system that decides BUY, SELL or HOLD each day on the KSE100 index. Built for the AI course term project (Fall 2026).

## Overview
The system combines three algorithms:
- **Fuzzy logic:** scores the market situation from RSI, moving-average crossover and portfolio exposure.
- **Propositional rules:** safety checks that approve or veto the proposed action (e.g. cash and exposure limits).
- **Simulated annealing:** tunes the fuzzy parameters and thresholds on historical data.

Results are compared against two baselines (a standard RSI rule and buy-and-hold) using a backtester.

## Dataset
"Pakistan Stock Exchange KSE100 20 Years" by Ali Raza Maher (Kaggle: Aleemaher)
https://www.kaggle.com/datasets/aleemaher/psx-kse100-20-years
Daily KSE100 data, 1 Jan 2004 to 2 Aug 2024. Accessed 8 November 2026.

## Project Structure
- `data/raw/`: original Kaggle file, unchanged
- `data/processed/`: cleaned train and test files
- `notebooks/`: data cleaning and experiments
- `src/`: source code (indicators, backtester, fuzzy engine, rules, annealing)
- `results/`: tables and plots
- `report/`: final report and architecture diagram

## Setup
1. Clone the repository.
2. Install dependencies: `pip install -r requirements.txt`
3. [Run instructions to be added once the system is complete]

## Team
- Insha Rukhsar
- Mirha Shakeel
- Noor e Sehr Ali

## Status
Data cleaning complete. [Update as phases finish]

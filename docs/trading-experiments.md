# Trading execution experiments

The experiment asks when an agent should execute the next slice of a larger order. TWAP (time-weighted average price) spreads execution over time. VWAP (volume-weighted average price) uses market volume to guide the schedule. The implementation explores heuristic schedules, supervised execute/hold classification, and a policy trained with proximal policy optimization (PPO).

## Data and evaluation

LOBSTER supplies a message file with market events and a matching order-book file with snapshots. Keep each pair together and retain the original filenames. The AAPL comparison uses nine training days and two held-out days. The repository also includes an AMZN sample pair for exploring the data format.

The baseline runner accepts a data root with `train/` and `test/` directories, or a single directory tree of paired files. The DNN trainer uses its own layout, with `aapl_train/` and `aapl_eval_holdout/` under `DNN/data/`. Check the [trainer](../DNN/train_dnn.py) before arranging files for that run.

## Run the heuristic baselines

From the repository root, using a Python environment with the [baseline dependencies](../Gemini_TWAP_VWAP/requirements.txt) installed:

```bash
python Gemini_TWAP_VWAP/run_baseline_aapl.py \
  --data-dir /path/to/aapl \
  --strategy both
```

Use `--help` for order direction, target quantity, child-order size, and execution horizon. Keep these settings and the held-out days fixed when comparing runs.

## Inspect the trained models

- [Supervised DNN implementation](../DNN/README.md) and [recorded AAPL metrics](../DNN/results/metrics.txt)
- [JaxMARL setup and PPO training](../RL-CPU/JaxMARL-HFT/README.md)
- [Bundled AMZN sample files](../Gemini_TWAP_VWAP/dataset)

The recorded DNN run achieved **94.27% accuracy**, **0.3673 F1**, and **0.3474 PR-AUC** on the AAPL holdout. Precision was **35.19%** and recall was **38.41%** at a decision threshold of **0.45**. The execution-class metrics matter because a model can score well on overall accuracy by predicting the more common hold action. These metrics describe classification performance. Comparing execution quality across policies also requires comparable simulator settings and measures such as slippage and filled quantity.

# Machine Learning Capstone

**Limit-order-book execution and Gemma pretraining on a Cloud TPU**

A team capstone by Jacob Neuer and Eitan Traurig. We built and evaluated trading execution agents using historical order-book data, and separately tested a Gemma 4B pretraining and inference workflow.

## Trading execution

We explored when to execute slices of a larger order using time-weighted average price (TWAP) and volume-weighted average price (VWAP) strategies. The project includes rule-based baselines, JAX/Flax neural networks that predict whether to execute or hold, and a reinforcement learning agent trained with proximal policy optimization (PPO).

My contributions included building the data pipeline and TWAP/VWAP neural models, and aligning the baseline, DNN, and PPO experiments on the same nine-day training and two-day test split for AAPL. That gave the agents a common evaluation window.

Start with the [DNN implementation and setup guide](DNN/README.md), the [baseline runner](Gemini_TWAP_VWAP/run_baseline_aapl.py), or the [reinforcement learning code](RL-CPU/JaxMARL-HFT). Reproducing the AAPL runs requires access to the corresponding LOBSTER message and order-book files.

## Gemma pretraining and inference

I configured an approximately 4-billion-parameter Gemma model for pretraining on C4 with MaxText on a Google Cloud TPU v4-8 VM. I also built an inference wrapper and documented how to convert a training checkpoint into a decode checkpoint. The converted checkpoint generated text end to end. The output was repetitive, so the run demonstrated the checkpoint-to-inference workflow while leaving model quality as an open problem.

See the [inference wrapper](LLM_Training/scripts/run_maxtext_inference.py) for the generate and checkpoint-conversion entry points. The cloud workflow requires a TPU environment and access to compatible checkpoints.

## Experiment guides

- [Trading execution experiments](docs/trading-experiments.md) covers the LOBSTER inputs, baseline runner, and held-out AAPL metrics.
- [Gemma pretraining and inference](docs/gemma-training.md) traces the Cloud TPU setup, checkpoint conversion, and decode results.

## Credits

Jacob Neuer and Eitan Traurig developed this capstone together. The work uses LOBSTER data, JAX/Flax, JAX-LOB, JaxMARL, and MaxText.

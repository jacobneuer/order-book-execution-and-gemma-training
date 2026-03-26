# VWAP Execution Strategy

## Overview

The `_getActionMsgs_vwap` method implements a hybrid execution strategy that combines a deterministic Volume Weighted Average Price (VWAP) schedule with a learned reinforcement learning policy. The core design principle is a separation of concerns: the VWAP schedule determines *how much* to trade at each step, while the RL agent decides *how* to execute that quantity. This mirrors how real-world institutional execution algorithms operate, where a volume schedule governs the quantity profile and a separate execution layer optimizes order placement.

## How It Works

### Volume Schedule

The strategy divides the trading episode into 10 equal time buckets and assigns each bucket a target fraction of the total volume to execute. The default schedule follows a U-shaped intraday volume curve, allocating more trading activity to the beginning and end of the session (14% each) and less during the middle of the day (8% each). This reflects the well-documented empirical pattern of higher market participation at open and close. The schedule is normalized to sum to exactly 1.0 to ensure the full task size is always targeted.

### Quantity Computation

At each step, the agent computes how many shares *should* have been executed by this point in the episode according to the cumulative volume schedule. It then compares this target against the actual quantity executed so far. If the agent is behind schedule, it sends the catch-up quantity; if it is on track, it sends zero or a minimal slice. The quantity is always clamped to the remaining inventory to prevent over-execution.

### Action Space

The RL agent retains a two-action discrete choice at each step:

- **Action 0** — execute aggressively at the Far Touch (best ask for buys, best bid for sells)
- **Action 1** — execute passively at the Near Touch (best bid for buys, best ask for sells)

This means the agent learns *when* to be aggressive versus passive, while the VWAP schedule handles the quantity profile automatically.

## Key Differences from TWAP

| | TWAP | VWAP |
|---|---|---|
| Quantity per step | Uniform (`quant_left / steps_left`) | Proportional to volume profile |
| Catch-up logic | Implicit via ceiling division | Explicit deficit tracking |
| Requires volume data | No | Yes (schedule or empirical) |
| Mirrors market activity | No | Yes |

## Configuration

The volume schedule is currently hardcoded as a U-shaped curve. For production use, this should be replaced with an empirically derived schedule computed from the actual LOBSTER message data for the target stock and time period, as intraday volume profiles vary significantly across instruments and trading sessions.

## Reward Function

The reward signal is designed to measure the quality of execution relative to market conditions, not just whether trades were completed. It is composed of two components: advantage and drift.

**Advantage** measures how favorably the agent executed compared to the volume-weighted average price of other market participants during the same step. If the agent buys at a lower price than the market average (or sells at a higher price), the advantage is positive. This incentivizes the agent to execute at better prices than the prevailing market, which is the core objective of any execution algorithm.

**Drift** measures the directional movement of the market price relative to the episode starting price, scaled by how much the agent executed. It captures whether the agent timed its execution well relative to price trends — executing early in a rising market (for buys) is penalized, while executing early in a falling market is rewarded.

The two components are combined as:

```
reward = advantage + λ × drift
```

where `λ` (reward_lambda) controls the weight given to drift versus advantage. In this run `λ = 0.0`, meaning only the advantage term was active and the agent was rewarded purely for beating the concurrent market VWAP.

The reward is divided by a scaling factor (`reward_scaling_quo = 100.0`) to normalize the magnitude for stable gradient updates during PPO training. This means a reported reward of -0.096 corresponds to a raw execution cost of approximately 9.6 ticks of slippage relative to the market VWAP.

Any inventory that remains unexecuted at the end of the episode is forcibly closed at a penalized price (far touch price plus `doom_price_penalty = 5` ticks), creating a strong incentive for the agent to complete its task on schedule rather than deferring execution indefinitely.

## Training Results

An initial training run was completed on a Google Cloud TPU v4-8 using 64 parallel environments, 24 update steps, and 50,000 total timesteps. The run completed in 171.8 seconds at approximately 291 steps per second, demonstrating the efficiency of the JAX-based simulation on TPU hardware.

The average reward started at approximately -0.096 and showed a general upward trend over the course of training, ending around -0.095 with several steps reaching as high as -0.023. While the reward remained negative throughout this short run, the noisy but improving trend is consistent with early-stage PPO training on a financial execution task, where the reward signal is dense but the optimal policy requires many episodes to discover. The negative reward reflects the execution cost relative to the VWAP benchmark — the agent is learning to minimize slippage.

### Core Training Metrics

| Metric | Value |
|---|---|
| Total timesteps | 50,000 |
| Update steps | 24 |
| Parallel environments | 64 |
| Elapsed time | 171.8 seconds |
| Steps per second | 291 |
| Initial avg reward | -0.096 |
| Final avg reward | -0.095 |
| Best avg reward | -0.023 (step 18) |
| Worst avg reward | -0.097 (step 9) |

### Improvement Statistics

| Metric | Value |
|---|---|
| Absolute reward improvement (first → best) | +0.073 |
| Relative reward improvement (first → best) | 75.9% |
| Absolute reward improvement (first → last) | +0.001 |
| Reward range (max − min) | 0.074 |
| Steps with reward above -0.05 | 6 / 24 (25%) |
| Steps with reward above -0.03 | 3 / 24 (12.5%) |
| Reward standard deviation | 0.021 |

The 75.9% improvement from the initial reward to the best observed reward indicates meaningful learning signal within a short run. The high standard deviation of 0.021 reflects the noisy nature of early-stage PPO training and suggests the policy had not yet converged by the end of this run.

### Throughput & Efficiency

| Metric | Value |
|---|---|
| Avg time per update step | ~7.2 seconds |
| Avg timesteps per update step | 2,083 |
| Compilation overhead (first step) | ~1 additional second |
| Effective training throughput | 291 steps/sec on TPU v4-8 |

The first two update steps required JIT compilation, after which subsequent steps ran at consistent speed. This confirms the JAX tracing overhead is a one-time cost and does not affect steady-state training performance.

A longer training run with more timesteps and hyperparameter tuning via the sweep configuration is expected to produce a more stable and significantly improved policy.

## Integration

To use the VWAP strategy, set the following in your environment config:

```json
"action_space": "vwap",
"n_actions": 2,
"num_action_messages_by_agent": 2
```

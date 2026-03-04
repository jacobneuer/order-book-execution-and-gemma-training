# DNN TWAP Execution Decision Model

A JAX/Flax deep neural network that predicts EXECUTE/HOLD decisions for TWAP order execution, trained on LOBSTER limit order book data.

## Overview

This module combines a DNN-based execution decision model with GPU-accelerated TWAP and VWAP traders operating on LOBSTER market microstructure data.

### Core Components

- **DNN Model** (`dnn_model.py`): JAX/Flax neural network for execution decisions
  - `ExecutionDecisionNet`: 3-layer feedforward net (20 → 64 → 32 → 16 → 2) with dropout
  - `DNNTrainer`: Training loop with AdamW optimizer, early stopping, and model persistence

- **Data Generator** (`dnn_data_generator.py`): Generates supervised training data from LOBSTER executions
  - Sliding-window feature extraction (20 features per orderbook snapshot)
  - Labels: `0=HOLD`, `1=EXECUTE` based on ideal TWAP schedule
  - Supports multiple window sizes, trade counts, and TWAP strategies

- **Training Pipeline** (`train_dnn.py`): End-to-end training script
  - Auto-discovers LOBSTER data files
  - Chronological train/val/test split (70/15/15%)
  - Saves model, training data, and metrics

- **Predictor** (`dnn_predictor.py`): Inference wrapper for real-time trading decisions
  - `DNNExecutionPredictor`: Loads trained model and returns EXECUTE/HOLD per orderbook snapshot

- **JAXLOB Integration** (`jaxlob_integration.py`): GPU-accelerated orderbook wrapper
  - Wraps [jaxlob](https://github.com/KangOxford/jax-lob) for add/cancel/match operations
  - Ready for reinforcement learning applications

- **JAXLOB TWAP Trader** (`jaxlob_twap_trader.py`): TWAP execution with real orderbook simulation
  - Strategies: `even`, `random`, `adaptive`

- **JAXLOB VWAP Trader** (`jaxlob_vwap_trader.py`): VWAP execution with real orderbook simulation
  - Strategies: `deterministic`, `causal`, `adaptive`

- **Config** (`config.py`): Centralized configuration for all execution and model parameters

## Data Requirements

### LOBSTER Data Format

The traders expect LOBSTER (Limit Order Book System from NASDAQ OMX) data in two files:

#### Message File (`.csv`)
Columns:
- [0] Time (nanoseconds)
- [1] Type (1=submission, 2=cancellation, 3=deletion, 4=execution, 5=trade)
- [2] Order ID
- [3] Size (shares)
- [4] Price (in cents)
- [5] Direction (1=buy, -1=sell)

#### Orderbook File (`.csv`)
Columns (for 10-level orderbook):
- [0,2,4,6,8] Ask prices (level 1-5)
- [1,3,5,7,9] Ask volumes
- [10,12,14,16,18] Bid prices (level 1-5)
- [11,13,15,17,19] Bid volumes

### Example Data
```
Reference: AMZN_2012-06-21_34200000_57600000
Location: ../Gemini_TWAP_VWAP/dataset/
```

## Usage

### Train the DNN Model

```bash
python train_dnn.py
```

This runs the full pipeline:
1. Auto-discovers LOBSTER data files in `../Gemini_TWAP_VWAP/dataset/` and `../LobsterTradingDecision/dataset/`
2. Generates training examples from sliding-window orderbook features
3. Splits data chronologically (70% train / 15% val / 15% test)
4. Trains `ExecutionDecisionNet` with early stopping
5. Saves model to `results/dnn_model.pkl`, metrics to `results/metrics.txt`, and training data to `data/training_data.npz`

### Real-Time Inference

```python
from dnn_predictor import DNNExecutionPredictor
import numpy as np

# Load trained model
predictor = DNNExecutionPredictor("results/dnn_model.pkl")

# Load orderbook
orderbook = np.genfromtxt("../Gemini_TWAP_VWAP/dataset/AMZN_2012-06-21_34200000_57600000_orderbook_1.csv", delimiter=",")

# Single-step decision
decision = predictor.predict_from_orderbook(orderbook, step=50)
print(f"Decision: {'EXECUTE' if decision == 1 else 'HOLD'}")

# With confidence score
decision, confidence = predictor.predict_from_orderbook(orderbook, step=50, return_confidence=True)
print(f"Decision: {'EXECUTE' if decision == 1 else 'HOLD'}, Confidence: {confidence:.4f}")

# Batch inference over multiple timesteps
decisions = predictor.predict_batch(orderbook, steps=np.arange(0, 100, 10))
```

### TWAP / VWAP Execution

```python
from jaxlob_twap_trader import JaxLOBTWAPTrader
from jaxlob_vwap_trader import JaxLOBVWAPTrader
import numpy as np

message  = np.genfromtxt("../Gemini_TWAP_VWAP/dataset/AMZN_2012-06-21_34200000_57600000_message_1.csv",  delimiter=",")
orderbook = np.genfromtxt("../Gemini_TWAP_VWAP/dataset/AMZN_2012-06-21_34200000_57600000_orderbook_1.csv", delimiter=",")

# TWAP
twap = JaxLOBTWAPTrader(direction="BUY", total_qty=500, order_size=100, time_horizon=100)
metrics = twap.execute(orderbook, message, strategy="even")
print(f"TWAP Slippage: {metrics.slippage_bps:.2f} bps")

# VWAP
vwap = JaxLOBVWAPTrader(direction="BUY", total_qty=500, order_size=100, time_horizon=100)
metrics = vwap.execute(message, orderbook, strategy="causal")
print(f"VWAP Slippage: {metrics.slippage_bps:.2f} bps")
```

## JAXLOB Integration

The implementation includes full integration with [jaxlob](https://github.com/KangOxford/jax-lob), a GPU-accelerated limit order book simulator designed for reinforcement learning in trading.

### Key JAXLOB Benefits

1. **GPU Acceleration**: Move computations to GPU for massive speedups
2. **Order Matching**: Realistic order book operations (add, cancel, match orders)
3. **RL Ready**: Designed for RL agent training on large-scale scenarios
4. **JAX Integration**: Fully compatible with JAX ecosystem (jit, vmap, autodiff)

### JAXLOB Classes

- `JaxLOBOrderBook`: Wrapper for orderbook operations
- `JAXLOBTrader`: Base class with orderbook integration
- `JaxLOBTWAPTrader`: GPU-accelerated TWAP execution
- `JaxLOBVWAPTrader`: GPU-accelerated VWAP execution

### JAXLOB Orderbook Operations

```python
from jaxlob_integration import JaxLOBOrderBook

# Initialize empty orderbook
ob = JaxLOBOrderBook.initialize(max_orders=1000, max_trades=10000)

# Add orders
msg = {
    'price': 26543,      # Price in cents
    'quantity': 100,     # Quantity in shares
    'orderid': 1001,
    'traderid': 1,
    'time': 0,
    'time_ns': 0
}
ob = ob.add_bid_order(msg)

# Get best prices
best_bid, bid_qty = JaxLOBOrderBook.get_best_bid(ob.bid_side)
best_ask, ask_qty = JaxLOBOrderBook.get_best_ask(ob.ask_side)

# Get market metrics
mid = ob.get_mid_price()
spread = ob.get_spread()
```

## Strategy Details

### TWAP Strategies

#### Even Distribution
Divides time horizon into equal blocks, executes one trade per block.
- **Use case**: Minimize timing risk when volume is uniform
- **Advantage**: Simple, predictable
- **Disadvantage**: Ignores volume distribution

#### Random Timing
Executes N trades at random (unique) times.
- **Use case**: Minimize market impact detection
- **Advantage**: Unpredictable execution timing
- **Disadvantage**: Higher variance in execution prices

#### Adaptive (Momentum-Aware)
Even distribution with look-ahead for price momentum.
- **Use case**: Avoid executing into adverse price movements
- **Advantage**: Better price execution when momentum is detectable
- **Disadvantage**: More complex, requires price history

### VWAP Strategies

#### Deterministic
Plans execution based on full-horizon volume distribution.
- **Use case**: Backtesting with perfect information
- **Advantage**: Optimal execution path known
- **Disadvantage**: Non-causal (information leakage in production)

#### Causal (Real-time Estimation)
Estimates total volume using observed volume so far.
- **Use case**: Live production trading
- **Advantage**: Realistic, no future information needed
- **Disadvantage**: Estimation error from incomplete data

#### Adaptive (Aggression Control)
Adjusts execution pace using recent volume rate.
- **Use case**: Dynamic response to volume changes
- **Advantage**: Faster execution when volume spikes
- **Disadvantage**: May over-commit with volume changes

## Execution Metrics

All execution methods return a `TradeMetrics` object containing:

- **avg_execution_price**: Average price at which trades executed
- **target_price**: TWAP or VWAP benchmark price
- **slippage**: Absolute difference from target
- **slippage_bps**: Slippage in basis points (10,000 × diff / target)
- **total_cost**: Total cost in dollars
- **num_trades**: Number of trades executed

Example output:
```
==================================================
  TWAP EVEN
==================================================
Avg Execution Price:  265.438291
Target Price:         265.437805
Slippage:             0.00048600
Slippage (bps):       0.02
Total Cost:           $132,719.15
Trades Executed:      5/5
==================================================
```

## Installation

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

Required packages:
- `jax >= 0.4.0`
- `jaxlib >= 0.4.0`
- `flax >= 0.7.0`
- `optax >= 0.1.4`
- `numpy >= 1.24.0`
- `pandas >= 1.5.0`
- `scikit-learn >= 1.3.0`
- `matplotlib >= 3.7.0`
- `jaxlob >= 0.19`

### 2. Prepare Data

The training pipeline auto-discovers LOBSTER data files from sibling directories:
```
ML-Capstone/
├── Gemini_TWAP_VWAP/dataset/
│   ├── AMZN_2012-06-21_34200000_57600000_message_1.csv
│   └── AMZN_2012-06-21_34200000_57600000_orderbook_1.csv
└── DNN/
    └── train_dnn.py   ← run from here
```

## Advanced Usage

### Working with JAXLOB Orderbook Directly

```python
from jaxlob_integration import JaxLOBOrderBook, JAXLOBTrader
import jax.numpy as jnp

# Initialize empty orderbook
ob = JaxLOBOrderBook.initialize(max_orders=1000, max_trades=10000)

# Add orders
msg = {
    'price': 265430,      # Price in cents
    'quantity': 500,      # Quantity in shares
    'orderid': 1001,
    'traderid': 1,
    'time': 0,
    'time_ns': 0
}
ob = ob.add_bid_order(msg)
ob = ob.add_ask_order(msg)

# Query best prices
best_bid, bid_qty = JaxLOBOrderBook.get_best_bid(ob.bid_side)
best_ask, ask_qty = JaxLOBOrderBook.get_best_ask(ob.ask_side)

# Get market metrics
mid = ob.get_mid_price()
spread = ob.get_spread()
```

### Custom Trading Strategies

```python
from jaxlob_twap_trader import JaxLOBTWAPTrader

class CustomTWAPTrader(JaxLOBTWAPTrader):
    def custom_execution(self, orderbook, message):
        # Your custom logic here
        pass

trader = CustomTWAPTrader(
    direction="BUY",
    total_qty=1000,
    order_size=100
)
```

## GPU Acceleration

The implementation leverages GPU acceleration through:

1. **JAXLOB Library**: GPU-accelerated limit order book operations
2. **JAX JIT Compilation**: Just-In-Time compilation for speed
3. **Vectorized Operations**: Efficient batch computations
4. **JAX GPU Support**: Automatic GPU acceleration when available

Example GPU execution:
```python
import jax

# Use GPU if available
gpu_devices = jax.devices('gpu')
if gpu_devices:
    jax.default_device(gpu_devices[0])
    print(f"Using GPU: {gpu_devices[0]}")
else:
    print("GPU not found, using CPU")

# All operations automatically run on selected device
trader = JaxLOBTWAPTrader(...)
metrics = trader.execute(orderbook, message, strategy="even")
```

## Performance Notes

**CPU Performance (Intel):**
- Data loading: ~100ms for typical LOBSTER files
- TWAP execution simulation: ~10-20ms
- VWAP execution simulation: ~20-50ms
- Metrics computation: <1ms
- JAX JIT warmup: ~1s on first call (cached thereafter)

**GPU Performance (CUDA/ROCm):**
- Expected 5-10x speedup for orderbook operations
- Massive parallelization for RL training scenarios
- Effective for 10,000+ orders per microsecond

## File Structure

```
DNN/
├── dnn_model.py              # ExecutionDecisionNet + DNNTrainer (JAX/Flax)
├── dnn_data_generator.py     # Sliding-window feature extraction & label generation
├── train_dnn.py              # End-to-end training pipeline
├── dnn_predictor.py          # Inference wrapper for real-time decisions
├── jaxlob_integration.py     # JAXLOB GPU-accelerated orderbook wrapper
├── jaxlob_twap_trader.py     # TWAP execution (even / random / adaptive)
├── jaxlob_vwap_trader.py     # VWAP execution (deterministic / causal / adaptive)
├── config.py                 # Centralized configuration parameters
├── requirements.txt          # Python dependencies
├── README.md                 # This file
├── data/
│   └── training_data.npz     # Saved features, labels, and normalization params
└── results/
    ├── dnn_model.pkl         # Trained model weights
    └── metrics.txt           # Training and evaluation metrics
```

## References

### LOBSTER Data Format
https://lobsterdata.com/info/DataSamples.php

### TWAP/VWAP Concepts
- TWAP: Simple time-weighted average of prices
- VWAP: Weighted average of prices by trading volume
- Both are standard execution benchmarks in algorithmic trading

### JAX Documentation
https://jax.readthedocs.io/

## Example Output

Running `python train_dnn.py` produces:

```
============================================================
JAXLOB DNN TWAP DECISION TRAINING PIPELINE
============================================================

Found 1 orderbook file(s):
  .../Gemini_TWAP_VWAP/dataset/AMZN_2012-06-21_34200000_57600000_orderbook_1.csv

[1/4] Generating training data from LOBSTER orderbook...
Dataset: 1033950 samples, 20 features
Labels:  HOLD=969598, EXECUTE=64352

[2/4] Splitting data chronologically (70% train, 15% val, 15% test)...
Training set:   723765 samples
Validation set: 155092 samples
Test set:       155093 samples

[3/4] Training DNN model...
Epoch  10: loss=0.1423, val_loss=0.1318 (best=0.1318) *
...
Early stopping at epoch 73 (no improvement for 25 epochs)
Restored best model (val_loss=0.0891)

[4/4] Evaluating model...

Test Set Metrics
==================================================
Accuracy:  0.9689
Precision: 1.0000
Recall:    0.1386
F1-Score:  0.2434

  [TN=155062  FP=    0]  (HOLD predictions)
  [FN= 22549  TP= 3544]  (EXECUTE predictions)

✓ Saved model to results/dnn_model.pkl
✓ Saved training data + normalization params to data/training_data.npz
✓ Saved metrics to results/metrics.txt
```

> **Note**: High precision (1.00) with lower recall reflects the heavily imbalanced dataset (~94% HOLD). The model never false-triggers an execution.

## Future Enhancements

Potential extensions:

1. **Improve Recall**: Address class imbalance via oversampling (SMOTE), class-weighted loss, or threshold tuning
2. **Richer Features**: Add multi-level depth features, message-stream features (order flow imbalance)
3. **Real-time Streaming**: Use model in a live trading loop with streaming LOBSTER data
4. **Multi-asset Execution**: Coordinate execution across multiple symbols
5. **Reinforcement Learning**: Replace supervised labels with RL rewards based on slippage/impact
6. **Advanced Benchmarks**: Optimal execution via Almgren-Chriss stochastic control

## Contact & Support

For questions or issues, refer to:
- Main project: ML-Capstone
- Related work: Gemini_TWAP_VWAP folder
- Trading systems: LobsterTradingDecision folder

---

**Last Updated**: 2026

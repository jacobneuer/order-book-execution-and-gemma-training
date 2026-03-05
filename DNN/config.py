"""
Configuration parameters for JAX LOBSTER traders.

Modify these settings to customize trader behavior for different
scenarios and market conditions.
"""

# ========================
# Data Configuration
# ========================

# LOBSTER data file paths (relative to script location)
MESSAGE_FILE = "../Gemini_TWAP_VWAP/dataset/AMZN_2012-06-21_34200000_57600000_message_1.csv"
ORDERBOOK_FILE = "../Gemini_TWAP_VWAP/dataset/AMZN_2012-06-21_34200000_57600000_orderbook_1.csv"

# LOBSTER orderbook configuration
ORDERBOOK_LEVELS = 10  # Number of price levels in orderbook
BEST_ASK_COL = 0       # Column index for best ask price
BEST_BID_COL = 10      # Column index for best bid price (1-level + 5 ask + 5 bid = 11, so col 10)

# ========================
# Execution Parameters
# ========================

# Trade direction
DIRECTION = "BUY"  # "BUY" or "SELL"

# Order sizing
TARGET_QUANTITY = 500        # Total shares to execute
ORDER_SIZE = 100             # Shares per order (TARGET_QUANTITY / ORDER_SIZE = num trades)

# Time parameters
TIME_HORIZON = 100           # Use first N timesteps
BACKTEST_START = 0           # Start timestep for analysis
BACKTEST_END = 100           # End timestep for analysis

# ========================
# TWAP Configuration
# ========================

# TWAP-specific parameters
TWAP_EXECUTION_STYLES = ["even", "random", "adaptive"]
TWAP_DEFAULT_STRATEGY = "even"

# Adaptive TWAP momentum detection
TWAP_MOMENTUM_THRESHOLD = 0.001  # Price change % to trigger adaptive behavior
TWAP_LOOKAHEAD_STEPS = 1         # Steps to look ahead for momentum

# ========================
# VWAP Configuration
# ========================

# VWAP-specific parameters
VWAP_EXECUTION_STYLES = ["deterministic", "causal", "adaptive"]
VWAP_DEFAULT_STRATEGY = "causal"  # Use causal for realistic simulation

# Causal volume estimation
VWAP_VOLUME_LOOKBACK = 10         # Window for recent volume averaging
VWAP_AGGRESSION_FACTOR = 1.0      # 1.0 = benchmark, >1.0 = faster, <1.0 = slower

# ========================
# Logging & Output
# ========================

# Verbosity
VERBOSE = False              # Print detailed execution logs
PRINT_MARKET_ANALYSIS = True # Print market condition statistics
PRINT_SUMMARY_REPORT = True  # Print comparison summary

# Output formatting
DECIMAL_PRECISION = 6        # Decimal places for price output
BPS_PRECISION = 2            # Decimal places for basis points
CURRENCY_SYMBOL = "$"        # Currency symbol for output

# ========================
# Strategy Comparison
# ========================

# Which strategies to run in comparisons
COMPARE_TWAP_STRATEGIES = True
COMPARE_VWAP_STRATEGIES = True

# Performance benchmarking
MEASURE_EXECUTION_TIME = True
WARMUP_JAX = True             # JIT compile JAX functions before timing

# ========================
# JAX Configuration
# ========================

# JAX settings for optimization
JAX_DEVICE = "gpu"   # "cpu", "gpu", or "tpu"
JAX_ENABLE_JIT = True
JAX_PARALLEL_WORKERS = 4

# ========================
# Output Formatting
# ========================

# Table widths
TABLE_COL_WIDTH = 20
TABLE_STRATEGY_WIDTH = 15
TABLE_PRICE_WIDTH = 15
TABLE_METRIC_WIDTH = 12

# ========================
# Advanced Parameters (Experimental)
# ========================

# Market impact estimation (for future use)
ESTIMATE_MARKET_IMPACT = False
MARKET_IMPACT_COEFFICIENT = 0.1  # bps per 1000 shares

# Transaction costs
INCLUDE_TRANSACTION_COSTS = False
TRANSACTION_COST_BPS = 1.0  # Basis points per trade

# Slippage modeling
INCLUDE_SLIPPAGE = False
SLIPPAGE_MULTIPLIER = 1.0  # Multiply bid-ask spread by this factor

# ========================
# Validation & Error Handling
# ========================

# Data validation
VALIDATE_DATA = True
MIN_ORDERBOOK_ROWS = 100
MIN_MESSAGE_ROWS = 100

# Error handling
CONTINUE_ON_ERROR = False  # Continue demo if error occurs
MAX_RETRIES = 3

# ========================
# Performance Optimization
# ========================

# Optimize for different scenarios
OPTIMIZE_FOR = "latency"  # "latency", "accuracy", or "memory"

# Chunking for large datasets
CHUNK_SIZE = 1000  # Process data in chunks
LAZY_LOADING = True  # Load data on-demand

# ========================
# Random Seed (Reproducibility)
# ========================

RANDOM_SEED = 42


# ========================
# Helper Functions
# ========================

def get_config_dict():
    """Return all configuration parameters as dictionary."""
    config = {}
    for key, value in globals().items():
        if not key.startswith('_') and key.isupper():
            config[key] = value
    return config


def print_config(show_experimental: bool = False):
    """Print current configuration."""
    print("\n" + "="*70)
    print("CONFIGURATION SETTINGS")
    print("="*70)

    section_configs = {
        "Data Configuration": ["MESSAGE_FILE", "ORDERBOOK_FILE", "ORDERBOOK_LEVELS"],
        "Execution Parameters": ["DIRECTION", "TARGET_QUANTITY", "ORDER_SIZE", "TIME_HORIZON"],
        "TWAP Configuration": ["TWAP_DEFAULT_STRATEGY", "TWAP_MOMENTUM_THRESHOLD"],
        "VWAP Configuration": ["VWAP_DEFAULT_STRATEGY", "VWAP_VOLUME_LOOKBACK", "VWAP_AGGRESSION_FACTOR"],
        "Logging & Output": ["VERBOSE", "PRINT_MARKET_ANALYSIS"],
    }

    if show_experimental:
        section_configs["Advanced Parameters"] = [
            "ESTIMATE_MARKET_IMPACT", "INCLUDE_TRANSACTION_COSTS", "INCLUDE_SLIPPAGE"
        ]

    for section, keys in section_configs.items():
        print(f"\n{section}:")
        for key in keys:
            if key in globals():
                value = globals()[key]
                if isinstance(value, str) and len(value) > 50:
                    print(f"  {key:<30} {value[:50]}...")
                else:
                    print(f"  {key:<30} {value}")


if __name__ == "__main__":
    print_config(show_experimental=True)

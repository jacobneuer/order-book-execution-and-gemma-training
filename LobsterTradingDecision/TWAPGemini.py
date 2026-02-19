"""Compute TWAP from LOBSTER data using JAX (and jax-lob if available).

TWAP (Time-Weighted Average Price) is the average of mid-prices weighted by time.
This implementation uses the orderbook snapshots to compute the mid-price
at each event, then averages across time windows.

Usage examples:
  python TWAPGemini.py --orderbook dataset/AMZN_2012-06-21_34200000_57600000_orderbook_1.csv --message dataset/AMZN_2012-06-21_34200000_57600000_message_1.csv
  python TWAPGemini.py --orderbook dataset/AMZN_2012-06-21_34200000_57600000_orderbook_1.csv --message dataset/AMZN_2012-06-21_34200000_57600000_message_1.csv --window 60

The orderbook file provides bid/ask prices at each event timestamp.
TWAP is computed as the time-weighted average of mid-prices: (bid + ask) / 2.
"""
from __future__ import annotations

import argparse
from typing import Optional

import numpy as np

import jax
import jax.numpy as jnp


def load_files(message_path: str, orderbook_path: str):
    """Load LOBSTER message and orderbook files.
    
    Message file columns:
      0: time (seconds after midnight)
      1: event type
      2: order id
      3: size
      4: price (integer, price * 10000)
      5: direction (1=buy, -1=sell)
    
    Orderbook file columns (Level 1):
      0: ask price (integer, price * 10000)
      1: ask size
      2: bid price (integer, price * 10000)
      3: bid size
    """
    message = np.loadtxt(message_path, delimiter=",")
    orderbook = np.loadtxt(orderbook_path, delimiter=",")
    return message, orderbook


def compute_twap_jax(
    times: jnp.ndarray,
    bid_prices: jnp.ndarray,
    ask_prices: jnp.ndarray,
    window: Optional[float] = None,
):
    """Compute TWAP (Time-Weighted Average Price).
    
    If window is None, return overall TWAP scalar.
    If window is a positive float, compute TWAP per fixed interval of
    length `window` seconds (aligned to the first timestamp).
    
    Returns (bins, twap) where bins is an array of bin start times (seconds)
    and twap the per-bin TWAP (NaN for bins with no data).
    """
    
    # Compute mid-prices in dollars
    mid_prices = (bid_prices / 10000.0 + ask_prices / 10000.0) / 2.0
    
    if window is None:
        # Simple average of mid-prices
        twap = jnp.mean(mid_prices)
        return None, twap
    
    # Windowed TWAP: compute average mid-price in each time window
    t0 = times[0]
    bin_ids = jnp.floor((times - t0) / window).astype(jnp.int32)
    num_bins = int(jnp.max(bin_ids)) + 1
    
    # Sum mid-prices per bin and count entries per bin
    sum_prices = jax.segment_sum(mid_prices, bin_ids, num_bins=num_bins)
    count = jax.segment_sum(jnp.ones_like(mid_prices), bin_ids, num_bins=num_bins)
    
    # Average price per bin
    twap = sum_prices / count
    
    # Create bin start times
    bins = t0 + (jnp.arange(num_bins) * window)
    
    # Mark empty bins with NaN
    twap = jnp.where(count > 0, twap, jnp.nan)
    
    return bins, twap


def main(argv: Optional[list[str]] = None) -> int:
    # Hardcoded LOBSTER data paths
    MESSAGE_FILE = "dataset/AMZN_2012-06-21_34200000_57600000_message_1.csv"
    ORDERBOOK_FILE = "dataset/AMZN_2012-06-21_34200000_57600000_orderbook_1.csv"
    
    p = argparse.ArgumentParser(description="Compute TWAP from LOBSTER data using JAX")
    p.add_argument("--window", type=float, default=None, help="Window size in seconds for per-window TWAP")
    p.add_argument("--max-bins", type=int, default=1000, help="Max number of windows to display")
    
    args = p.parse_args(argv)
    
    message, orderbook = load_files(MESSAGE_FILE, ORDERBOOK_FILE)
    
    times = jnp.array(message[:, 0])
    bid_prices = jnp.array(orderbook[:, 2]).astype(jnp.float32)
    ask_prices = jnp.array(orderbook[:, 0]).astype(jnp.float32)
    
    if args.window is None:
        _, twap = compute_twap_jax(times, bid_prices, ask_prices, window=None)
        print(f"Overall TWAP: ${float(twap):.6f}")
        return 0
    
    bins, twap_series = compute_twap_jax(times, bid_prices, ask_prices, window=args.window)
    
    # Bring back to host for printing
    bins_np = np.array(bins)
    twap_np = np.array(twap_series)
    
    n_print = min(len(bins_np), args.max_bins)
    print(f"Per-window TWAP (window={args.window}s). Showing first {n_print} bins:")
    for i in range(n_print):
        start = bins_np[i]
        t = twap_np[i]
        if np.isnan(t):
            print(f"  {start:.2f}s - no data")
        else:
            print(f"  {start:.2f}s - TWAP ${t:.6f}")
    
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

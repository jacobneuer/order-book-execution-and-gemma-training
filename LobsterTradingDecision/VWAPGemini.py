"""Compute VWAP from LOBSTER data using JAX (and jax-lob if available).

Usage examples:
  python VWAPGemini.py --window 60

The script looks for trade events (event types 4 and 5) and computes VWAP
as sum(price * size) / sum(size). Prices in LOBSTER are stored as
integer price * 10000, and are converted back to dollars.
"""
from __future__ import annotations

import argparse
import sys
from typing import Optional

import numpy as np

import jax
import jax.numpy as jnp



def load_message_file(path: str):
    # LOBSTER message file layout (expected):
    # 0: time (seconds after midnight)
    # 1: event type
    # 2: order id
    # 3: size
    # 4: price (integer, price * 10000)
    # 5: direction (1=buy, -1=sell)
    data = np.loadtxt(path, delimiter=",")
    return data


def compute_vwap_jax(
    times: jnp.ndarray,
    event_types: jnp.ndarray,
    sizes: jnp.ndarray,
    prices: jnp.ndarray,
    window: Optional[float] = None,
):
    """Compute VWAP. If window is None, return overall VWAP scalar.
    If window is a positive float, compute VWAP per fixed interval of
    length `window` seconds (aligned to the first timestamp).
    Returns (bins, vwap) where bins is an array of bin start times (seconds)
    and vwap the per-bin VWAP (NaN for bins with zero volume).
    """

    # Select trade events: LOBSTER uses event types 4 and 5 for executions
    is_trade = (event_types == 4) | (event_types == 5)

    times_t = times[is_trade]
    sizes_t = sizes[is_trade]
    prices_t = prices[is_trade] / 10000.0  # convert to dollars

    if window is None:
        pv = jnp.sum(prices_t * sizes_t)
        v = jnp.sum(sizes_t)
        vwap = pv / v
        return None, vwap

    # windowed VWAP
    t0 = times_t[0]
    bin_ids = jnp.floor((times_t - t0) / window).astype(jnp.int32)
    num_bins = int(jnp.max(bin_ids)) + 1

    pv = prices_t * sizes_t

    sum_pv = jnp.zeros(num_bins).at[bin_ids].add(pv)
    sum_v = jnp.zeros(num_bins).at[bin_ids].add(sizes_t)

    vwap = sum_pv / sum_v

    # create bin start times
    bins = t0 + (jnp.arange(num_bins) * window)
    # where sum_v == 0, result will be inf/nan; make explicit NaN
    vwap = jnp.where(sum_v > 0, vwap, jnp.nan)

    return bins, vwap


def main(argv: Optional[list[str]] = None) -> int:
    # Hardcoded LOBSTER data paths
    LosterData = "dataset/AMZN_2012-06-21_34200000_57600000_message_1.csv"
    
    p = argparse.ArgumentParser(description="Compute VWAP from LOBSTER data using JAX")
    p.add_argument("--window", type=float, default=None, help="Window size in seconds for per-window VWAP")
    p.add_argument("--max-bins", type=int, default=1000, help="Max number of windows to display")

    args = p.parse_args(argv)

    data = load_message_file(LosterData)

    times = jnp.array(data[:, 0])
    event_types = jnp.array(data[:, 1]).astype(jnp.int32)
    sizes = jnp.array(data[:, 3])
    prices = jnp.array(data[:, 4]).astype(jnp.float32)

    if args.window is None:
        _, vwap = compute_vwap_jax(times, event_types, sizes, prices, window=None)
        print(f"Overall VWAP: {float(vwap):.6f} $")
        return 0

    bins, vwap_series = compute_vwap_jax(times, event_types, sizes, prices, window=args.window)

    # bring back to host for printing
    bins_np = np.array(bins)
    vwap_np = np.array(vwap_series)

    n_print = min(len(bins_np), args.max_bins)
    print(f"Per-window VWAP (window={args.window}s). Showing first {n_print} bins:")
    for i in range(n_print):
        start = bins_np[i]
        v = vwap_np[i]
        if np.isnan(v):
            print(f"  {start:.2f}s - no volume")
        else:
            print(f"  {start:.2f}s - VWAP ${v:.6f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

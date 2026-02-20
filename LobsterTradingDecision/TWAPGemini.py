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

import os
import json
import numpy as np

import jax.numpy as jnp
 

from gemini_decision import ask_gemini_for_trade


def _segment_sum(values, segment_ids, num_bins):
    """Sum `values` into `num_bins` according to integer `segment_ids`.

    This uses JAX indexed-add when available, otherwise falls back to a
    NumPy implementation so the script can run without JAX installed.
    """
    try:
        # Prefer JAX-style indexed add when possible (works with jnp arrays).
        return jnp.zeros(num_bins).at[segment_ids].add(values)
    except Exception:
        vals = np.array(values)
        ids = np.array(segment_ids).astype(int)
        out = np.zeros(num_bins, dtype=vals.dtype)
        for idx, v in zip(ids, vals):
            out[int(idx)] += v
        return out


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
    
    # Sum mid-prices per bin and count entries per bin (portable _segment_sum handles JAX or NumPy)
    sum_prices = _segment_sum(mid_prices, bin_ids, num_bins)
    count = _segment_sum(jnp.ones_like(mid_prices), bin_ids, num_bins)

    # Average price per bin (handle empty bins later)
    twap = sum_prices / count
    
    # Create bin start times
    bins = t0 + (jnp.arange(num_bins) * window)
    
    # Mark empty bins with NaN
    twap = jnp.where(count > 0, twap, jnp.nan)
    
    return bins, twap


def _build_schedule(total_shares: int, num_orders: int, order_size: int) -> list[dict]:
    """Create an order schedule (list of dicts) that sums to total_shares.

    The last order will absorb any remainder if total_shares is not an exact
    multiple of (num_orders * order_size).
    """
    schedule = []
    remaining = total_shares
    for i in range(num_orders):
        if i < num_orders - 1:
            size = min(order_size, remaining)
        else:
            size = remaining
        schedule.append({"order_index": i + 1, "size": int(size), "delay_seconds": 0.0})
        remaining -= size
    return schedule


def _extract_trade_summary(message: np.ndarray, start_time: float, end_time: float) -> dict:
    """Return executed buy/sell volumes and counts in [start_time, end_time)."""
    times = message[:, 0]
    event_types = message[:, 1]
    sizes = message[:, 3]
    directions = message[:, 5]

    time_mask = (times >= start_time) & (times < end_time)
    is_trade = ((event_types == 4) | (event_types == 5)) & time_mask

    buy_mask = is_trade & (directions == 1)
    sell_mask = is_trade & (directions == -1)

    buy_volume = float(np.sum(sizes[buy_mask]))
    sell_volume = float(np.sum(sizes[sell_mask]))
    buy_count = int(np.count_nonzero(buy_mask))
    sell_count = int(np.count_nonzero(sell_mask))

    return {
        "buy_volume": buy_volume,
        "sell_volume": sell_volume,
        "buy_count": buy_count,
        "sell_count": sell_count,
        "total_volume": buy_volume + sell_volume,
        "dominant_side": "BUY" if buy_volume > sell_volume else ("SELL" if sell_volume > buy_volume else "NONE"),
    }


def main(argv: Optional[list[str]] = None) -> int:
    # Hardcoded LOBSTER data paths
    MESSAGE_FILE = "dataset/AMZN_2012-06-21_34200000_57600000_message_1.csv"
    ORDERBOOK_FILE = "dataset/AMZN_2012-06-21_34200000_57600000_orderbook_1.csv"

    p = argparse.ArgumentParser(description="Compute TWAP from LOBSTER data and ask Gemini for a trade decision")
    p.add_argument("--window", type=float, default=None, help="Window size in seconds for per-window TWAP")
    p.add_argument("--max-bins", type=int, default=1000, help="Max number of windows to display")

    # Trade parameters
    p.add_argument("--side", choices=["buy", "sell"], required=True, help="Intended side for the (hypothetical) trade")
    p.add_argument("--total-shares", type=int, required=True, help="Total shares to execute (N)")
    p.add_argument("--num-orders", type=int, default=None, help="Number of child orders (n)")
    p.add_argument("--order-size", type=int, default=None, help="Child order size (m). If not provided it will be inferred from total-shares/num-orders")
    p.add_argument("--use-gemini", action="store_true", help="Call Gemini API for the trading decision (requires GEMINI_API_KEY in .env)")
    p.add_argument("--bin-index", type=int, default=None, help="Which TWAP bin to use when --window is set (default: random non-empty bin if omitted)")

    args = p.parse_args(argv)

    message, orderbook = load_files(MESSAGE_FILE, ORDERBOOK_FILE)

    times = jnp.array(message[:, 0])
    bid_prices = jnp.array(orderbook[:, 2]).astype(jnp.float32)
    ask_prices = jnp.array(orderbook[:, 0]).astype(jnp.float32)

    # Compute TWAP (overall or per-window)
    if args.window is None:
        _, twap = compute_twap_jax(times, bid_prices, ask_prices, window=None)
        target_twap = float(twap)
        compare_start = float(times[0])
        compare_end = float(times[-1])
    else:
        bins, twap_series = compute_twap_jax(times, bid_prices, ask_prices, window=args.window)
        bins_np = np.array(bins)
        twap_np = np.array(twap_series)

        # Identify non-empty (non-NaN) bins
        non_nan_bins = np.where(~np.isnan(twap_np))[0]
        if len(non_nan_bins) == 0:
            print("No TWAP data available in the provided windows")
            return 1

        # If user omitted --bin-index, pick a random non-empty bin
        if args.bin_index is None:
            bin_idx = int(np.random.choice(non_nan_bins))
            print(f"No bin_index provided — selected random bin {bin_idx}")
        else:
            # Validate provided index and snap to nearest non-empty bin if needed
            if args.bin_index < 0 or args.bin_index >= len(twap_np):
                print(f"Requested bin_index {args.bin_index} out of range (only {len(twap_np)} bins); selecting nearest non-empty bin")
                # clamp then find nearest non-empty
                clamped = max(0, min(args.bin_index, len(twap_np) - 1))
                bin_idx = int(non_nan_bins[np.argmin(np.abs(non_nan_bins - clamped))])
            elif np.isnan(twap_np[args.bin_index]):
                # map to nearest non-empty bin
                bin_idx = int(non_nan_bins[np.argmin(np.abs(non_nan_bins - args.bin_index))])
                print(f"Requested bin {args.bin_index} is empty — using nearest non-empty bin {bin_idx}")
            else:
                bin_idx = int(args.bin_index)

        target_twap = float(twap_np[bin_idx])
        compare_start = float(bins_np[bin_idx])
        compare_end = float(compare_start + args.window)

    print(f"Using TWAP={target_twap:.6f} for time window {compare_start:.2f}s - {compare_end:.2f}s")

    # Normalize/validate trade sizing parameters
    total_shares = int(args.total_shares)
    num_orders = args.num_orders
    order_size = args.order_size

    if num_orders is None and order_size is None:
        num_orders = 1
        order_size = total_shares
    elif num_orders is None:
        num_orders = max(1, total_shares // order_size)
    elif order_size is None:
        order_size = max(1, total_shares // num_orders)

    # Build schedule (last order absorbs remainder)
    schedule = _build_schedule(total_shares, num_orders, order_size)

    # Ask Gemini (or simulate) for a decision
    gemini_response = None
    if args.use_gemini or os.getenv("GEMINI_API_KEY"):
        try:
            gemini_response = ask_gemini_for_trade(
                target_twap, args.side, total_shares, num_orders, order_size, args.window
            )
        except Exception as exc:  # pragma: no cover - runtime env dependent
            gemini_response = {"raw": str(exc)}
    else:
        # Simple heuristic fallback when Gemini key is not present
        gemini_response = {
            "decision": "EXECUTE",
            "action": args.side.upper(),
            "explanation": "heuristic: execute as requested",
            "order_schedule": schedule,
        }

    print("\n=== Gemini / decision output ===")
    try:
        print(json.dumps(gemini_response, indent=2))
    except Exception:
        print(str(gemini_response))

    # Extract actual trades inside the comparison window
    actual = _extract_trade_summary(message, compare_start, compare_end)

    print("\n=== Actual executed trades in window ===")
    print(f"  buy_volume={actual['buy_volume']:.0f}, sell_volume={actual['sell_volume']:.0f}, total={actual['total_volume']:.0f}, dominant={actual['dominant_side']}")

    # Comparison
    print("\n=== Comparison ===")
    gem_action = None
    gem_decision = None
    gem_total_recommended = None
    if isinstance(gemini_response, dict):
        gem_action = gemini_response.get("action")
        gem_decision = gemini_response.get("decision")
        order_schedule = gemini_response.get("order_schedule") or []
        try:
            gem_total_recommended = sum(int(o.get("size", 0)) for o in order_schedule)
        except Exception:
            gem_total_recommended = None

    print(f"  Requested trade: {args.side.upper()} {total_shares} shares in {num_orders} orders (size ≈ {order_size})")
    print(f"  Gemini decision: {gem_decision} / action: {gem_action}")
    if gem_total_recommended is not None:
        print(f"  Gemini recommended total_shares: {gem_total_recommended}")
    print(f"  Actual dominant side in market window: {actual['dominant_side']}")
    print(f"  Side match with actual trades: {str(gem_action == actual['dominant_side'])}")
    if gem_total_recommended is not None:
        print(f"  Volume difference (recommended - actual): {gem_total_recommended - actual['total_volume']:.0f} shares")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from baseline_agent import (
    ACTION_HOLD,
    ACTION_LIMIT_BUY,
    ACTION_LIMIT_SELL,
    ACTION_MARKET_BUY,
    ACTION_MARKET_SELL,
    BaselineAgent,
)


EXECUTE_ACTIONS = {
    ACTION_MARKET_BUY,
    ACTION_MARKET_SELL,
    ACTION_LIMIT_BUY,
    ACTION_LIMIT_SELL,
}

# LOBSTER event types
EVENT_TYPE_VISIBLE_EXECUTION = 4
EVENT_TYPE_HIDDEN_EXECUTION = 5
EXECUTION_EVENT_TYPES = {
    EVENT_TYPE_VISIBLE_EXECUTION,
    EVENT_TYPE_HIDDEN_EXECUTION,
}


@dataclass
class DayPair:
    date: str
    message_path: Path
    orderbook_path: Path


def parse_date_from_name(file_name: str) -> Optional[str]:
    parts = file_name.split("_")
    if len(parts) < 2:
        return None
    date_candidate = parts[1]
    if len(date_candidate) == 10 and date_candidate[4] == "-" and date_candidate[7] == "-":
        return date_candidate
    return None


def discover_day_pairs(data_dir: Path) -> List[DayPair]:
    message_files = sorted(data_dir.rglob("*_message_*.csv"))
    pairs: List[DayPair] = []

    for message_path in message_files:
        orderbook_name = message_path.name.replace("_message_", "_orderbook_")
        orderbook_path = message_path.with_name(orderbook_name)
        if not orderbook_path.exists():
            continue

        date = parse_date_from_name(message_path.name) or "unknown-date"
        pairs.append(
            DayPair(
                date=date,
                message_path=message_path,
                orderbook_path=orderbook_path,
            )
        )

    pairs.sort(key=lambda p: (p.date, str(p.message_path)))
    return pairs


def discover_split_day_pairs(data_dir: Path) -> Dict[str, List[DayPair]]:
    train_dir = data_dir / "train"
    test_dir = data_dir / "test"

    if train_dir.exists() and test_dir.exists():
        return {
            "train": discover_day_pairs(train_dir),
            "test": discover_day_pairs(test_dir),
        }

    return {"all": discover_day_pairs(data_dir)}


def load_csvs(message_path: Path, orderbook_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    message = np.loadtxt(str(message_path), delimiter=",")
    orderbook = np.loadtxt(str(orderbook_path), delimiter=",")
    return message, orderbook


def compute_mid_prices(orderbook: np.ndarray) -> np.ndarray:
    ask = orderbook[:, 0]
    bid = orderbook[:, 2]
    return (ask + bid) / 2.0


def compute_twap_target(orderbook: np.ndarray, horizon: int) -> float:
    mids = compute_mid_prices(orderbook)[:horizon]
    if len(mids) == 0:
        return float("nan")
    return float(np.mean(mids))


def is_execution_event(event_type: float) -> bool:
    return int(event_type) in EXECUTION_EVENT_TYPES


def extract_execution_rows(message: np.ndarray, horizon: int) -> np.ndarray:
    truncated = message[:horizon]
    if len(truncated) == 0:
        return truncated

    event_types = truncated[:, 1]
    exec_mask = np.isin(event_types.astype(int), list(EXECUTION_EVENT_TYPES))
    return truncated[exec_mask]


def compute_vwap_target(message: np.ndarray, horizon: int) -> float:
    exec_rows = extract_execution_rows(message, horizon)

    if len(exec_rows) == 0:
        return float("nan")

    sizes = exec_rows[:, 3]
    prices = exec_rows[:, 4]

    total_volume = float(np.sum(sizes))
    if total_volume <= 0:
        return float("nan")

    return float(np.sum(prices * sizes) / total_volume)


def get_execution_price(orderbook: np.ndarray, step: int, direction: str) -> float:
    if direction == "buy":
        return float(orderbook[step, 0])  # best ask
    return float(orderbook[step, 2])  # best bid


def simulate_day(
    pair: DayPair,
    strategy: str,
    direction: str,
    target_qty: int,
    order_size: int,
    horizon: int,
    use_limit_orders: bool,
    aggression_factor: float,
) -> Dict[str, float]:
    message, orderbook = load_csvs(pair.message_path, pair.orderbook_path)
    n_steps = min(horizon, len(orderbook), len(message))
    if n_steps <= 0:
        raise ValueError(f"Empty day data for {pair.message_path}")

    if strategy == "time":
        benchmark = compute_twap_target(orderbook, n_steps)
        benchmark_name = "TWAP"
    else:
        benchmark = compute_vwap_target(message, n_steps)
        benchmark_name = "VWAP"

    agent = BaselineAgent(
        strategy=strategy,
        total_qty=target_qty,
        batch_size=order_size,
        total_steps=n_steps,
        use_limit_orders=use_limit_orders,
        aggression_factor=aggression_factor,
        verbose=False,
    )

    remaining_qty = target_qty
    notional = 0.0
    executed_qty = 0
    cumulative_market_volume = 0.0

    for step in range(n_steps):
        if remaining_qty <= 0:
            break

        # For VWAP-style pacing, market volume should mean executed market volume only.
        if is_execution_event(message[step, 1]):
            cumulative_market_volume += float(message[step, 3])

        time_remaining_pct = (n_steps - step) / n_steps

        action, _ = agent.get_action(
            features={},
            remaining_qty=remaining_qty,
            time_remaining_pct=float(time_remaining_pct),
            direction=direction,
            market_volume=int(cumulative_market_volume),
        )

        if action in EXECUTE_ACTIONS:
            fill_qty = min(order_size, remaining_qty)
            px = get_execution_price(orderbook, step, direction=direction)
            notional += px * fill_qty
            executed_qty += fill_qty
            remaining_qty -= fill_qty

    if executed_qty <= 0 or np.isnan(benchmark):
        avg_exec = float("nan")
        bps = float("nan")
    else:
        avg_exec = notional / executed_qty
        # Positive bps means worse execution relative to benchmark.
        bps = 10000.0 * ((avg_exec - benchmark) / benchmark)
        if direction == "sell":
            # For sells, lower execution than benchmark is worse.
            bps = -bps

    return {
        "benchmark": benchmark,
        "avg_exec": avg_exec,
        "bps": bps,
        "abs_bps": abs(bps) if not np.isnan(bps) else float("nan"),
        "executed_qty": float(executed_qty),
        "target_qty": float(target_qty),
        "fill_ratio": float(executed_qty) / float(target_qty),
        "benchmark_name": benchmark_name,
        "n_steps": float(n_steps),
        "n_exec_events": float(len(extract_execution_rows(message, n_steps))),
    }


def print_summary(title: str, rows: List[Dict[str, float]]) -> None:
    bps_vals = np.array([r["bps"] for r in rows], dtype=float)
    abs_bps_vals = np.array([r["abs_bps"] for r in rows], dtype=float)
    fill_vals = np.array([r["fill_ratio"] for r in rows], dtype=float)

    mean_bps = float(np.nanmean(bps_vals))
    std_bps = float(np.nanstd(bps_vals))
    mean_abs_bps = float(np.nanmean(abs_bps_vals))
    std_abs_bps = float(np.nanstd(abs_bps_vals))
    mean_fill = float(np.nanmean(fill_vals))

    print(f"\n{title}")
    print(f"Days: {len(rows)}")
    print(f"Mean bps:       {mean_bps:.2f}")
    print(f"Std bps:        {std_bps:.2f}")
    print(f"Mean |bps|:     {mean_abs_bps:.2f}")
    print(f"Std |bps|:      {std_abs_bps:.2f}")
    print(f"Mean fill ratio: {mean_fill:.2%}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run TWAP/VWAP heuristic baseline agent across AAPL day files."
    )
    parser.add_argument(
        "--data-dir",
        default="data/rawLOBSTER/AAPL",
        help=(
            "Data root. Supports either direct day folders or train/test subfolders "
            "containing day folders."
        ),
    )
    parser.add_argument(
        "--strategy",
        choices=["twap", "vwap", "both"],
        default="both",
        help="Which baseline strategy to run.",
    )
    parser.add_argument("--direction", choices=["buy", "sell"], default="buy")
    parser.add_argument("--target-qty", type=int, default=500)
    parser.add_argument("--order-size", type=int, default=100)
    parser.add_argument("--horizon", type=int, default=100)
    parser.add_argument("--use-limit-orders", action="store_true")
    parser.add_argument("--aggression-factor", type=float, default=1.0)
    parser.add_argument(
        "--expected-days",
        type=int,
        default=11,
        help="Warn if discovered days do not match this number.",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir).expanduser().resolve()
    if not data_dir.exists():
        raise FileNotFoundError(f"Data dir does not exist: {data_dir}")

    split_pairs = discover_split_day_pairs(data_dir)
    total_pairs = sum(len(pairs) for pairs in split_pairs.values())
    if total_pairs == 0:
        raise FileNotFoundError(
            f"No *_message_*.csv / *_orderbook_*.csv pairs found under: {data_dir}"
        )

    split_info = ", ".join(
        f"{split_name}={len(pairs)}" for split_name, pairs in split_pairs.items()
    )
    print(f"Discovered {total_pairs} paired day files under {data_dir} ({split_info})")
    if args.expected_days > 0 and total_pairs != args.expected_days:
        print(
            f"WARNING: expected {args.expected_days} days, but found {total_pairs} pairs."
        )

    run_specs: List[Tuple[str, str]]
    if args.strategy == "both":
        run_specs = [("TWAP", "time"), ("VWAP", "volume")]
    elif args.strategy == "twap":
        run_specs = [("TWAP", "time")]
    else:
        run_specs = [("VWAP", "volume")]

    for label, strategy_key in run_specs:
        print(f"\n=== Running {label} baseline ===")
        aggregate_rows: List[Dict[str, float]] = []

        for split_name, pairs in split_pairs.items():
            if not pairs:
                print(f"\n[{label} | {split_name}] No paired files found, skipping.")
                continue

            rows: List[Dict[str, float]] = []
            print(f"\n[{label} | {split_name}]")
            for pair in pairs:
                result = simulate_day(
                    pair=pair,
                    strategy=strategy_key,
                    direction=args.direction,
                    target_qty=args.target_qty,
                    order_size=args.order_size,
                    horizon=args.horizon,
                    use_limit_orders=args.use_limit_orders,
                    aggression_factor=args.aggression_factor,
                )
                rows.append(result)
                aggregate_rows.append(result)

                print(
                    f"{pair.date} | avg_exec={result['avg_exec']:.4f} | "
                    f"{result['benchmark_name']}={result['benchmark']:.4f} | "
                    f"bps={result['bps']:.2f} | "
                    f"|bps|={result['abs_bps']:.2f} | "
                    f"fill={result['fill_ratio']:.2%} | "
                    f"exec_events={int(result['n_exec_events'])}"
                )

            print_summary(f"{label} {split_name} aggregate", rows)

        if len(split_pairs) > 1 and aggregate_rows:
            print_summary(f"{label} all-splits aggregate", aggregate_rows)


if __name__ == "__main__":
    main()
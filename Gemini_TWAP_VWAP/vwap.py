import numpy as np
import os
from google import genai
from dotenv import load_dotenv

MESSAGE_FILE = "dataset/AMZN_2012-06-21_34200000_57600000_message_1.csv"

DIRECTION = "BUY"
TARGET_QTY = 500            # total shares to execute
ORDER_SIZE = 100            # shares per trade
TIME_HORIZON = 100          # first N timesteps only

NUM_TRADES = TARGET_QTY // ORDER_SIZE


STEP_INTERVAL = 5000  # how often we ask Gemini during the day

MODEL_NAME = "gemini-3-flash-preview"


# -----------------------
# Setup
# -----------------------
load_dotenv()
if not os.getenv("GEMINI_API_KEY"):
    raise RuntimeError("GEMINI_API_KEY missing in environment.")

client = genai.Client()


# -----------------------
# Data helpers
# -----------------------
def load_message_file(path=MESSAGE_FILE):
    data = np.loadtxt(path, delimiter=",")
    return data


def compute_vwap_from_messages(message):
    # message layout: time, event type, order id, size, price(int*10000), direction
    event_types = message[:, 1].astype(int)
    is_trade = (event_types == 4) | (event_types == 5)

    trades = message[is_trade]
    if len(trades) == 0:
        raise RuntimeError("No trade events found in message file.")

    sizes = trades[:, 3]
    prices = trades[:, 4] / 10000.0

    pv = np.sum(prices * sizes)
    v = np.sum(sizes)
    vwap = float(pv / v)

    # also return per-trade prices and times for simulation
    times = trades[:, 0].astype(float)
    trade_prices = prices.astype(float)
    trade_sizes = sizes.astype(float)

    return vwap, times, trade_prices, trade_sizes


def simulate_baseline_even_vwap(trade_prices, num_trades):
    n = len(trade_prices)
    steps = np.linspace(0, n - 1, num_trades, dtype=int)
    executed_prices = [float(trade_prices[s]) for s in steps]
    return executed_prices, steps


def simulate_baseline_random_vwap(trade_prices, num_trades, seed=0):
    n = len(trade_prices)
    rng = np.random.default_rng(seed)
    steps = np.sort(rng.choice(n, size=num_trades, replace=False))
    executed_prices = [float(trade_prices[s]) for s in steps]
    return executed_prices, steps


def simulate_oracle_closest_to_vwap(trade_prices, num_trades, vwap):
    diffs = np.abs(trade_prices - vwap)
    steps = np.argsort(diffs)[:num_trades]
    steps = np.sort(steps)
    executed_prices = [float(trade_prices[s]) for s in steps]
    return executed_prices, steps


def summarize_execution(name, executed_prices, target):
    avg_exec = float(np.mean(executed_prices))
    diff = avg_exec - target
    abs_diff = abs(diff)

    bps = 10000.0 * (diff / target)

    print(f"\n{name}")
    print(f"Avg execution: {avg_exec:.4f}")
    print(f"Target:        {target:.4f}")
    print(f"Diff:          {diff:.6f}")
    print(f"Abs diff:      {abs_diff:.6f}")
    print(f"Slippage (bps): {bps:.2f}")

    return {"avg_exec": avg_exec, "diff": diff, "abs_diff": abs_diff, "bps": bps}


# -----------------------
# Gemini decision
# -----------------------
def build_vwap_prompt(
    step: int,
    total_steps: int,
    current_price: float,
    target_vwap: float,
    orders_done: int,
    avg_exec_price: float | None,
):
    remaining = NUM_TRADES - orders_done
    progress = step / max(total_steps - 1, 1)

    exec_str = "None" if avg_exec_price is None else f"{avg_exec_price:.4f}"
    dev_str = (
        "None"
        if avg_exec_price is None
        else f"{(avg_exec_price - target_vwap):.4f}"
    )

    return f"""
You are executing a {DIRECTION} program to match the market VWAP as closely as possible.

Rules:
- Each time you EXECUTE, you trade exactly {ORDER_SIZE} shares.
- You may also HOLD (do nothing).
- You must finish the day having executed exactly {NUM_TRADES} trades total.
- You do NOT know the future. Decide only from the current state.

State (current time step):
- step: {step} / {total_steps - 1}
- day_progress: {progress:.3f}  (0=start, 1=end)
- current_trade_price: {current_price:.4f}
- target_VWAP (full-day benchmark): {target_vwap:.4f}

Execution so far:
- trades_done: {orders_done}
- trades_remaining: {remaining}
- avg_execution_price_so_far: {exec_str}
- deviation_from_target_so_far (avg_exec - VWAP): {dev_str}

Decision:
Respond with exactly one word: EXECUTE or HOLD.
""".strip()


def ask_gemini_vwap(
    step: int,
    total_steps: int,
    current_price: float,
    target_vwap: float,
    orders_done: int,
    avg_exec_price: float | None,
):
    prompt = build_vwap_prompt(
        step=step,
        total_steps=total_steps,
        current_price=current_price,
        target_vwap=target_vwap,
        orders_done=orders_done,
        avg_exec_price=avg_exec_price,
    )

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
        )
        decision = (response.text or "").strip().upper()
    except Exception as e:
        print("Gemini error, defaulting to HOLD:", e)
        decision = "HOLD"

    if decision not in {"EXECUTE", "HOLD"}:
        decision = "HOLD"

    return decision


# -----------------------
# Simulation loop (VWAP)
# -----------------------
def simulate_vwap(trade_prices, target_vwap):
    total_steps = len(trade_prices)

    executed_prices = []
    orders_done = 0

    for step in range(0, total_steps, STEP_INTERVAL):
        current_price = float(trade_prices[step])

        avg_exec_price = float(np.mean(executed_prices)) if executed_prices else None

        decision = ask_gemini_vwap(
            step=step,
            total_steps=total_steps,
            current_price=current_price,
            target_vwap=target_vwap,
            orders_done=orders_done,
            avg_exec_price=avg_exec_price,
        )

        steps_left = total_steps - step
        decision_points_left = max(1, steps_left // STEP_INTERVAL)
        remaining = NUM_TRADES - orders_done

        must_execute_rate = remaining >= decision_points_left

        if orders_done >= NUM_TRADES:
            break

        if decision == "EXECUTE" or must_execute_rate:
            executed_prices.append(current_price)
            orders_done += 1
            print(f"[{step:>7}] EXECUTE @ {current_price:.4f} (trade {orders_done}/{NUM_TRADES})")
        else:
            print(f"[{step:>7}] HOLD")

        if orders_done >= NUM_TRADES:
            break

    # force remaining at last trade price if needed
    while orders_done < NUM_TRADES:
        executed_prices.append(float(trade_prices[-1]))
        orders_done += 1
        print(f"[CLOSE] Forced EXECUTE @ {trade_prices[-1]:.4f} (trade {orders_done}/{NUM_TRADES})")

    return executed_prices


def main():
    print("Loading data...")
    message = load_message_file(MESSAGE_FILE)

    print("Computing VWAP benchmark...")
    vwap, times, trade_prices, trade_sizes = compute_vwap_from_messages(message)

    print(f"VWAP: {vwap:.6f}")

    NUM_TRIALS = 3

    results = {
        "Gemini": [],
        "Even_VWAP": [],
        "Random": [],
    }

    print("\nRunning experiments...\n")

    for trial in range(NUM_TRIALS):
        print(f"--- Trial {trial+1}/{NUM_TRIALS} ---")

        rand_prices, _ = simulate_baseline_random_vwap(trade_prices, NUM_TRADES, seed=trial)
        rand_stats = summarize_execution("Random", rand_prices, vwap)
        results["Random"].append(rand_stats["bps"])

        baseline_prices, _ = simulate_baseline_even_vwap(trade_prices, NUM_TRADES)
        baseline_stats = summarize_execution("Even VWAP", baseline_prices, vwap)
        results["Even_VWAP"].append(baseline_stats["bps"])

        executed_prices_gemini = simulate_vwap(trade_prices, vwap)
        gemini_stats = summarize_execution("Gemini VWAP", executed_prices_gemini, vwap)
        results["Gemini"].append(gemini_stats["bps"])

        print()

    print("\n============================")
    print("FINAL SUMMARY (VWAP, bps)")
    print("============================")

    summary_stats = {}

    for name, values in results.items():
        mean_bps = np.mean(values)
        std_bps = np.std(values)

        summary_stats[name] = {"mean": mean_bps, "std": std_bps}

        print(f"{name:12s} | Mean: {mean_bps:8.2f} bps | Std: {std_bps:6.2f}")

    ranking = sorted(summary_stats.items(), key=lambda x: abs(x[1]["mean"]))

    print("\n--- Ranking by Mean Absolute Slippage ---")
    for i, (name, stats) in enumerate(ranking, 1):
        print(f"{i}. {name:12s} | Mean: {stats['mean']:.2f} bps")

    if abs(summary_stats["Gemini"]["mean"]) < abs(summary_stats["Even_VWAP"]["mean"]):
        print("\nGemini beats deterministic VWAP baseline on average.")
    else:
        print("\nGemini does NOT beat deterministic VWAP baseline on average.")


if __name__ == "__main__":
    main()

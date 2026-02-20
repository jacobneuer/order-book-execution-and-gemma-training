import numpy as np
import os
from google import genai
from dotenv import load_dotenv

MESSAGE_FILE = "dataset/AMZN_2012-06-21_34200000_57600000_message_1.csv"
ORDERBOOK_FILE = "dataset/AMZN_2012-06-21_34200000_57600000_orderbook_1.csv"

DIRECTION = "BUY"
TARGET_QTY = 500
ORDER_SIZE = 100
TIME_HORIZON = 100

NUM_TRADES = TARGET_QTY // ORDER_SIZE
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
def load_data():
    message = np.loadtxt(MESSAGE_FILE, delimiter=",")
    orderbook = np.loadtxt(ORDERBOOK_FILE, delimiter=",")
    return message, orderbook


def get_execution_price(orderbook, step):
    if DIRECTION == "BUY":
        return float(orderbook[step, 0])  # best ask
    else:
        return float(orderbook[step, 2])  # best bid


# -----------------------
# Volume + VWAP
# -----------------------
def compute_volume_per_step(message):
    truncated = message[:TIME_HORIZON]
    return truncated[:, 3]


def compute_vwap_target(message):
    truncated = message[:TIME_HORIZON]
    sizes = truncated[:, 3]
    prices = truncated[:, 4]

    total_volume = np.sum(sizes)
    if total_volume == 0:
        return float(np.mean(prices))

    return float(np.sum(prices * sizes) / total_volume)


# -----------------------
# Deterministic VWAP baseline
# -----------------------
def simulate_baseline_vwap(message, orderbook):

    print("\n=== Deterministic VWAP Baseline ===")

    volume_per_step = compute_volume_per_step(message)
    total_volume = np.sum(volume_per_step)

    cumulative_volume = 0
    executed_prices = []
    orders_done = 0

    for step in range(TIME_HORIZON):

        if orders_done >= NUM_TRADES:
            break

        cumulative_volume += volume_per_step[step]
        volume_progress = cumulative_volume / total_volume
        ideal_trades = int(volume_progress * NUM_TRADES)

        if orders_done < ideal_trades:
            execution_price = get_execution_price(orderbook, step)
            executed_prices.append(execution_price)
            orders_done += 1

    return executed_prices


# -----------------------
# Random baseline
# -----------------------
def simulate_baseline_random(orderbook, seed=42):

    print("\n=== Random Baseline ===")

    rng = np.random.default_rng(seed)
    steps = np.sort(rng.choice(TIME_HORIZON, size=NUM_TRADES, replace=False))

    print(f"Random execution steps: {steps}")

    executed_prices = []

    for s in steps:
        price = get_execution_price(orderbook, s)
        executed_prices.append(price)

    return executed_prices


# -----------------------
# Gemini VWAP (Causal)
# -----------------------
def build_vwap_prompt(step, orders_done, cumulative_volume):

    expected_fraction_elapsed = (step + 1) / TIME_HORIZON

    # Estimate total volume dynamically (causal)
    estimated_total_volume = cumulative_volume / max(expected_fraction_elapsed, 1e-6)

    volume_progress = cumulative_volume / estimated_total_volume
    ideal_completed = int(volume_progress * NUM_TRADES)

    return f"""
You are executing a REAL-TIME VWAP strategy.

You do NOT know future market volume.
You must estimate total volume using observed volume so far.

At this step:
- Cumulative volume so far: {cumulative_volume}
- Estimated total volume: {estimated_total_volume:.2f}
- Trades completed: {orders_done}
- Total trades required: {NUM_TRADES}
- Ideal trades by now: {ideal_completed}

Rule:
If trades_completed < ideal_trades_completed → EXECUTE
Otherwise → HOLD

Respond with exactly:
EXECUTE or HOLD
""".strip()


def ask_gemini_vwap(step, orders_done, cumulative_volume):

    prompt = build_vwap_prompt(
        step, orders_done, cumulative_volume
    )

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
        )
        decision = (response.text or "").strip().upper()
    except Exception:
        decision = "HOLD"

    if decision not in {"EXECUTE", "HOLD"}:
        decision = "HOLD"

    return decision


def simulate_gemini_vwap(message, orderbook):

    print("\n=== Gemini VWAP ===")

    volume_per_step = compute_volume_per_step(message)
    total_volume = np.sum(volume_per_step)

    cumulative_volume = 0
    executed_prices = []
    orders_done = 0

    for step in range(TIME_HORIZON):

        if orders_done >= NUM_TRADES:
            break

        cumulative_volume += volume_per_step[step]
        volume_progress = cumulative_volume / total_volume
        ideal_trades = int(volume_progress * NUM_TRADES)

        decision = ask_gemini_vwap(
            step,
            orders_done,
            cumulative_volume,
        )

        print(
            f"[{step:3d}] "
            f"VolProg={volume_progress:.3f} "
            f"Ideal={ideal_trades} "
            f"Done={orders_done} "
            f"Decision={decision}"
        )

        remaining_trades = NUM_TRADES - orders_done
        remaining_steps = TIME_HORIZON - step
        must_execute = remaining_trades >= remaining_steps

        if decision == "EXECUTE" or must_execute:
            execution_price = get_execution_price(orderbook, step)
            executed_prices.append(execution_price)
            orders_done += 1

            print(
                f"[{step:3d}] EXECUTE @ {execution_price:.4f} "
                f"(trade {orders_done}/{NUM_TRADES})"
            )
        else:
            print(f"[{step:3d}] HOLD")

    return executed_prices


# -----------------------
# Summary
# -----------------------
def summarize_execution(name, executed_prices, target):

    avg_exec = float(np.mean(executed_prices))
    diff = avg_exec - target
    abs_diff = abs(diff)
    bps = 10000.0 * (diff / target)

    print(f"\n{name}")
    print(f"Avg execution: {avg_exec:.4f}")
    print(f"Target:        {target:.4f}")
    print(f"Abs diff:      {abs_diff:.6f}")
    print(f"Slippage (bps): {bps:.2f}")

    return {"mean": bps}


# -----------------------
# Main
# -----------------------
def main():

    print("Loading data...")
    message, orderbook = load_data()

    vwap_target = compute_vwap_target(message)
    print(f"\nVWAP target (first {TIME_HORIZON} steps): {vwap_target:.4f}")

    results = {}

    rand_prices = simulate_baseline_random(orderbook)
    results["Random"] = summarize_execution(
        "Random", rand_prices, vwap_target
    )

    baseline_prices = simulate_baseline_vwap(message, orderbook)
    results["Deterministic_VWAP"] = summarize_execution(
        "Deterministic VWAP", baseline_prices, vwap_target
    )

    gemini_prices = simulate_gemini_vwap(message, orderbook)
    results["Gemini_VWAP"] = summarize_execution(
        "Gemini VWAP", gemini_prices, vwap_target
    )

    print("\n==============================")
    print("FINAL SUMMARY (VWAP, bps)")
    print("==============================")

    ranking = sorted(results.items(), key=lambda x: abs(x[1]["mean"]))

    for i, (name, stats) in enumerate(ranking, 1):
        print(f"{i}. {name:20s} | Mean Slippage: {stats['mean']:.2f} bps")


if __name__ == "__main__":
    main()
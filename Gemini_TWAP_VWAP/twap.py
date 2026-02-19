import numpy as np
import os
from google import genai
from dotenv import load_dotenv

MESSAGE_FILE = "dataset/AMZN_2012-06-21_34200000_57600000_message_1.csv"
ORDERBOOK_FILE = "dataset/AMZN_2012-06-21_34200000_57600000_orderbook_1.csv"

TOTAL_SHARES = 10_000
NUM_TRADES = 10
ORDER_SIZE = TOTAL_SHARES // NUM_TRADES

DIRECTION = "BUY"  # or "SELL"

STEP_INTERVAL = 500  # how often we ask Gemini during the day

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


def compute_mid_prices(orderbook):
    # LOBSTER orderbook: best ask typically col 0, best bid typically col 2
    ask = orderbook[:, 0]
    bid = orderbook[:, 2]
    return (ask + bid) / 2


def compute_twap(mid_prices):
    return float(np.mean(mid_prices))

# -----------------------
# Gemini decision
# -----------------------
def build_twap_prompt(
    step: int,
    total_steps: int,
    current_price: float,
    target_twap: float,
    orders_done: int,
    avg_exec_price: float | None,
):
    remaining = NUM_TRADES - orders_done
    progress = step / max(total_steps - 1, 1)

    # Deviation from target based on avg execution so far
    exec_str = "None" if avg_exec_price is None else f"{avg_exec_price:.4f}"
    dev_str = (
        "None"
        if avg_exec_price is None
        else f"{(avg_exec_price - target_twap):.4f}"
    )

    # Keep the output space simple: EXECUTE or HOLD
    return f"""
You are executing a {DIRECTION} program to match the market TWAP as closely as possible.

Rules:
- Each time you EXECUTE, you trade exactly {ORDER_SIZE} shares.
- You may also HOLD (do nothing).
- You must finish the day having executed exactly {NUM_TRADES} trades total.
- You do NOT know the future. Decide only from the current state.

State (current time step):
- step: {step} / {total_steps - 1}
- day_progress: {progress:.3f}  (0=start, 1=end)
- current_mid_price: {current_price:.4f}
- target_TWAP (full-day benchmark): {target_twap:.4f}

Execution so far:
- trades_done: {orders_done}
- trades_remaining: {remaining}
- avg_execution_price_so_far: {exec_str}
- deviation_from_target_so_far (avg_exec - TWAP): {dev_str}

Decision:
Respond with exactly one word: EXECUTE or HOLD.
""".strip()


def ask_gemini_twap(
    step: int,
    total_steps: int,
    current_price: float,
    target_twap: float,
    orders_done: int,
    avg_exec_price: float | None,
):
    prompt = build_twap_prompt(
        step=step,
        total_steps=total_steps,
        current_price=current_price,
        target_twap=target_twap,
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
# Simulation loop (TWAP)
# -----------------------
def simulate_twap(orderbook, target_twap):
    mid_prices = compute_mid_prices(orderbook)
    total_steps = len(mid_prices)

    executed_prices = []
    orders_done = 0

    # main loop: call Gemini periodically across the day
    for step in range(0, total_steps, STEP_INTERVAL):
        current_price = float(mid_prices[step])

        avg_exec_price = float(np.mean(executed_prices)) if executed_prices else None

        decision = ask_gemini_twap(
            step=step,
            total_steps=total_steps,
            current_price=current_price,
            target_twap=target_twap,
            orders_done=orders_done,
            avg_exec_price=avg_exec_price,
        )

        # If we are running out of time, start forcing executes.
        # This prevents "HOLD forever" and ensures we end with NUM_TRADES.
        steps_left = total_steps - step
        decision_points_left = max(1, steps_left // STEP_INTERVAL)
        remaining = NUM_TRADES - orders_done

        must_execute_rate = remaining >= decision_points_left  # need to execute basically every remaining prompt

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

    # If still not done (maybe interval too large), force remaining at the close
    while orders_done < NUM_TRADES:
        executed_prices.append(float(mid_prices[-1]))
        orders_done += 1
        print(f"[CLOSE] Forced EXECUTE @ {mid_prices[-1]:.4f} (trade {orders_done}/{NUM_TRADES})")

    return executed_prices


def main():
    print("Loading data...")
    message, orderbook = load_data()

    print("Computing benchmarks...")
    mid_prices = compute_mid_prices(orderbook)
    twap = compute_twap(mid_prices)

    print(f"TWAP: {twap:.4f}")

    print("\nSimulating TWAP execution...")
    executed_prices = simulate_twap(orderbook, twap)

    avg_exec = float(np.mean(executed_prices))
    print("\nExecution Summary (TWAP)")
    print(f"Avg execution price: {avg_exec:.4f}")
    print(f"Target TWAP:         {twap:.4f}")
    print(f"Difference:          {avg_exec - twap:.6f}")


if __name__ == "__main__":
    main()

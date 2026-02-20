import numpy as np
import os
from google import genai
from dotenv import load_dotenv

MESSAGE_FILE = "dataset/AMZN_2012-06-21_34200000_57600000_message_1.csv"
ORDERBOOK_FILE = "dataset/AMZN_2012-06-21_34200000_57600000_orderbook_1.csv"

DIRECTION = "BUY"
TARGET_QTY = 500            # total shares to execute
ORDER_SIZE = 100            # shares per trade
TIME_HORIZON = 100          # first N timesteps only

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


def compute_mid_prices(orderbook):
    # LOBSTER orderbook: best ask typically col 0, best bid typically col 2
    ask = orderbook[:, 0]
    bid = orderbook[:, 2]
    return (ask + bid) / 2

def get_execution_price(orderbook, step):
    if DIRECTION == "BUY":
        return float(orderbook[step, 0])  # best ask
    else:
        return float(orderbook[step, 2])  # best bid


def compute_twap(mid_prices):
    return float(np.mean(mid_prices))


def simulate_baseline_even_twap(orderbook):

    n = TIME_HORIZON
    block_size = n // NUM_TRADES

    steps = []

    for i in range(NUM_TRADES):
        # End of each block
        step = min((i + 1) * block_size - 1, n - 1)
        steps.append(step)

    executed_prices = [
        get_execution_price(orderbook, s) for s in steps
    ]

    return executed_prices



def simulate_baseline_random(orderbook, seed=42):
    """
    Random baseline:
    Execute num_trades trades at random (unique) times.
    """
    mid_prices = compute_mid_prices(orderbook)[:TIME_HORIZON]
    n = len(mid_prices)

    rng = np.random.default_rng(seed)
    steps = np.sort(rng.choice(n, size=NUM_TRADES, replace=False))

    executed_prices = [get_execution_price(orderbook, s) for s in steps]
    return executed_prices, steps


def summarize_execution(name, executed_prices, target):
    avg_exec = float(np.mean(executed_prices))
    diff = avg_exec - target
    abs_diff = abs(diff)

    # basis points = 10,000 * (diff / target)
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
def build_twap_prompt(
    step: int,
    total_steps: int,
    orders_done: int,
):
    progress = (step + 1) / total_steps

    ideal_completed = int(progress * NUM_TRADES)

    return f"""
        You are executing a STRICT TWAP strategy.
        
        STRICT TWAP RULE:
        The number of trades completed must match the proportion of time elapsed.
        
        At any time step:
        ideal_trades_completed = floor((current_step + 1) / total_steps * total_trades)
        
        You MUST execute if trades_completed < ideal_trades_completed.
        Otherwise, you must HOLD.
        
        There is NO discretion based on price.
        Ignore the current price when deciding.
        Follow TWAP pacing EXACTLY. OTHERWISE, YOU WILL BE PENALIZED.
        
        Execution parameters:
        - Total timesteps: {total_steps}
        - Total trades required: {NUM_TRADES}
        - Shares per trade: {ORDER_SIZE}
        - Current step: {step}
        - Trades completed so far: {orders_done}
        
        Time progress:
        - Fraction of horizon elapsed: {progress:.3f}
        - Ideal trades completed by now: {ideal_completed}
        
        Constraints:
        - You must finish with exactly {NUM_TRADES} trades.
        - Each EXECUTE performs exactly one trade.
        
        Decision:
        Respond with exactly one word:
        EXECUTE or HOLD.
        """.strip()




def ask_gemini_twap(
    step: int,
    total_steps: int,
    orders_done: int,
):
    prompt = build_twap_prompt(
        step=step,
        total_steps=total_steps,
        orders_done=orders_done,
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


# Simulation loop (TWAP)
def simulate_twap(orderbook):
    """
    Simulate TWAP execution over the first TIME_HORIZON steps.

    - Decision is based on mid-price.
    - Execution price is best ask (BUY) or best bid (SELL).
    - Must complete exactly NUM_TRADES within horizon.
    """

    # Restrict to horizon
    mid_prices = compute_mid_prices(orderbook)[:TIME_HORIZON]
    total_steps = len(mid_prices)

    executed_prices = []
    orders_done = 0

    for step in range(total_steps):

        # Stop if finished
        if orders_done >= NUM_TRADES:
            break

        execution_price = get_execution_price(orderbook, step)

        remaining_trades = NUM_TRADES - orders_done
        remaining_steps = total_steps - step

        # Force execution if running out of time
        must_execute = remaining_trades >= remaining_steps

        decision = ask_gemini_twap(
            step=step,
            total_steps=total_steps,
            orders_done=orders_done,
        )

        if decision == "EXECUTE" or must_execute:
            executed_prices.append(execution_price)
            orders_done += 1

            print(
                f"[{step:3d}] EXECUTE @ {execution_price:.4f} "
                f"(trade {orders_done}/{NUM_TRADES})"
            )
        else:
            print(f"[{step:3d}] HOLD")

    # Safety: if still incomplete (should rarely happen), force at last step
    while orders_done < NUM_TRADES:
        final_step = total_steps - 1

        if DIRECTION == "BUY":
            final_price = float(orderbook[final_step, 0])
        else:
            final_price = float(orderbook[final_step, 2])

        executed_prices.append(final_price)
        orders_done += 1

        print(
            f"[FORCED CLOSE] EXECUTE @ {final_price:.4f} "
            f"(trade {orders_done}/{NUM_TRADES})"
        )

    return executed_prices


def main():
    print("Loading data...")
    message, orderbook = load_data()

    mid_prices_full = compute_mid_prices(orderbook)
    mid_prices = mid_prices_full[:TIME_HORIZON]
    twap = compute_twap(mid_prices)

    print(f"\nTWAP over first {TIME_HORIZON} steps: {twap:.4f}")

    NUM_TRIALS = 1

    results = {
        "Gemini": [],
        "Even_TWAP": [],
        "Random": [],
    }

    print("\nRunning experiments...\n")

    for trial in range(NUM_TRIALS):
        print(f"--- Trial {trial+1}/{NUM_TRIALS} ---")

        # ---- Random baseline ----
        rand_prices, _ = simulate_baseline_random(orderbook, seed=trial)
        rand_stats = summarize_execution("Random", rand_prices, twap)
        results["Random"].append(rand_stats["bps"])

        # ---- Even TWAP baseline ----
        baseline_prices = simulate_baseline_even_twap(orderbook)
        baseline_stats = summarize_execution("Even TWAP", baseline_prices, twap)
        results["Even_TWAP"].append(baseline_stats["bps"])

        # ---- Gemini ----
        gemini_prices = simulate_twap(orderbook)
        gemini_stats = summarize_execution("Gemini", gemini_prices, twap)
        results["Gemini"].append(gemini_stats["bps"])

        print()

    # ---- Final Summary ----
    print("\n============================")
    print("FINAL SUMMARY (TWAP, bps)")
    print("============================")

    summary_stats = {}

    for name, values in results.items():
        mean_bps = np.mean(values)
        std_bps = np.std(values)

        summary_stats[name] = {
            "mean": mean_bps,
            "std": std_bps
        }

        print(f"{name:12s} | Mean: {mean_bps:8.2f} bps | Std: {std_bps:6.2f}")

    # ---- Ranking ----
    ranking = sorted(summary_stats.items(), key=lambda x: abs(x[1]["mean"]))

    print("\n--- Ranking by Mean Absolute Slippage ---")
    for i, (name, stats) in enumerate(ranking, 1):
        print(f"{i}. {name:12s} | Mean: {stats['mean']:.2f} bps")

    if abs(summary_stats["Gemini"]["mean"]) < abs(summary_stats["Even_TWAP"]["mean"]):
        print("\nGemini beats deterministic TWAP baseline on average.")
    else:
        print("\nGemini does NOT beat deterministic TWAP baseline on average.")

if __name__ == "__main__":
    main()

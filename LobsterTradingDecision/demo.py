import numpy as np

from lobster_snapshot import describe_snapshot
from gemini_decision import ask_gemini_for_decision

MESSAGE_FILE = "dataset/AMZN_2012-06-21_34200000_57600000_message_1.csv"
ORDERBOOK_FILE = "dataset/AMZN_2012-06-21_34200000_57600000_orderbook_1.csv"

def main():
    # Load LOBSTER data
    message = np.loadtxt(MESSAGE_FILE, delimiter=",")
    orderbook = np.loadtxt(ORDERBOOK_FILE, delimiter=",")

    # Select a random snapshot
    idx = np.random.randint(0, len(orderbook))

    # Create a human-readable snapshot description
    snapshot_description = describe_snapshot(message, orderbook, idx)

    print("=== LOBSTER Snapshot ===")
    print(snapshot_description)

    # Ask Gemini for a trading decision
    decision = ask_gemini_for_decision(snapshot_description)

    print("\n=== Gemini Trading Decision ===")
    print(decision)

if __name__ == "__main__":
    main()

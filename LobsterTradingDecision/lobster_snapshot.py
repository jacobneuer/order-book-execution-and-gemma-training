import numpy as np

# Mapping from LOBSTER event codes to descriptions
EVENT_TYPE_MAP = {
    1: "New limit order submission",
    2: "Partial cancellation",
    3: "Total deletion",
    4: "Execution of visible limit order",
    5: "Execution of hidden limit order",
    7: "Trading halt"
}

def describe_snapshot(message, orderbook, idx):
    """
    Returns a human-readable description of a single LOBSTER snapshot.
    Assumes Level 1 order book data.
    """

    # --- Message data ---
    time_sec = message[idx, 0]
    event_type = int(message[idx, 1])
    event_desc = EVENT_TYPE_MAP.get(event_type, "Unknown event")

    # --- Order book data (Level 1) ---
    ask_price = orderbook[idx, 0] / 10000.0
    ask_size = int(orderbook[idx, 1])
    bid_price = orderbook[idx, 2] / 10000.0
    bid_size = int(orderbook[idx, 3])

    spread = ask_price - bid_price

    description = (
        f"At time {time_sec:.2f} seconds after midnight, following a "
        f"{event_desc}, the best bid is ${bid_price:.2f} (size {bid_size}) "
        f"and the best ask is ${ask_price:.2f} (size {ask_size}), "
        f"resulting in a bid-ask spread of ${spread:.4f}."
    )

    return description

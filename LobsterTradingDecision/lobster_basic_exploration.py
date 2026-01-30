import numpy as np

# File paths (Level 1 LOB)
MESSAGE_FILE = "dataset/AMZN_2012-06-21_34200000_57600000_message_1.csv"
ORDERBOOK_FILE = "dataset/AMZN_2012-06-21_34200000_57600000_orderbook_1.csv"

# Load data
message = np.loadtxt(MESSAGE_FILE, delimiter=",")
orderbook = np.loadtxt(ORDERBOOK_FILE, delimiter=",")

print("Message file shape:", message.shape)
print("Orderbook file shape:", orderbook.shape)

# Basic message file exploration
timestamps = message[:, 0]
event_types = message[:, 1]
sizes = message[:, 3]
prices = message[:, 4]
directions = message[:, 5]

print("\nMessage file summary:")
print("Time range (seconds after midnight):")
print("  Start:", timestamps.min())
print("  End:  ", timestamps.max())

EVENT_TYPE_MAP = {
    1: "New limit order submission",
    2: "Partial cancellation",
    3: "Total deletion",
    4: "Execution of visible limit order",
    5: "Execution of hidden limit order",
    7: "Trading halt"
}

print("\nEvent type counts:")
for event, description in EVENT_TYPE_MAP.items():
    count = np.sum(event_types == event)
    print(f"  Event type {event} ({description}): {count}")

print("\nAverage order size:", sizes.mean())

# Convert prices to dollars (LOBSTER uses price * 10000)
valid_prices = prices[prices > 0]
print("Average trade price ($):", (valid_prices / 10000).mean())

# Basic order book exploration (Level 1)

# Column layout for level 1:
# Ask Price, Ask Size, Bid Price, Bid Size
ask_prices = orderbook[:, 0] / 10000
ask_sizes = orderbook[:, 1]
bid_prices = orderbook[:, 2] / 10000
bid_sizes = orderbook[:, 3]

# Filter out dummy values
valid_asks = ask_prices[ask_prices < 1e8]
valid_bids = bid_prices[bid_prices > 0]

print("\nOrder book summary (Level 1):")
print("Average best ask price ($):", valid_asks.mean())
print("Average best bid price ($):", valid_bids.mean())
print("Average bid-ask spread ($):", (valid_asks - valid_bids).mean())

# Show a single random snapshot
idx = np.random.randint(0, len(orderbook))

print("\nRandom snapshot:")
print("Time (sec after midnight):", timestamps[idx])
print("Best Bid:", bid_prices[idx], "Size:", bid_sizes[idx])
print("Best Ask:", ask_prices[idx], "Size:", ask_sizes[idx])
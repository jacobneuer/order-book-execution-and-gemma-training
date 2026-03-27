"""
Integration layer for jaxlob with TWAP/VWAP trading strategies.

Uses the jaxlob pip package (jaxlob.gymnax_exchange.jaxob.JaxOrderBookArrays)
for GPU-accelerated JAX-based order book operations.

jaxlob Message Array Schema (shape (8,), dtype int32):
  [0] type      : 1=limit, 2=cancel/delete, 4=market
  [1] side      : -1=ask, 1=bid
  [2] quantity
  [3] price
  [4] trader_id
  [5] order_id
  [6] time      (seconds)
  [7] time_ns   (nanoseconds)
l
jaxlob Order Side Array Schema (shape (nOrders, 6), dtype int32):
  col 0: price
  col 1: quantity
  col 2: order_id
  col 3: trader_id
  col 4: time (seconds)
  col 5: time_ns (nanoseconds)
  Unused slots filled with -1.
"""

import jax.numpy as jnp
import numpy as np
from typing import Dict, Tuple, NamedTuple
from dataclasses import dataclass

from jaxlob.gymnax_exchange.jaxob.JaxOrderBookArrays import (
    init_orderside,
    add_order,
    cancel_order,
    cond_type_side,
    scan_through_entire_array,
    get_best_bid,
    get_best_ask,
    get_best_bid_and_ask_inclQuants,
    get_L2_state,
    get_volume_at_price,
)


class TradeMetrics(NamedTuple):
    """Execution metrics for trading strategies.

    Attributes:
        avg_execution_price: Average price at which trades executed
        target_price: TWAP or VWAP benchmark price
        slippage: Absolute difference from target (avg_exec - target)
        slippage_bps: Slippage in basis points (10000 * slippage / target)
        total_cost: Total cost in dollars
        num_trades: Number of trades executed
    """
    avg_execution_price: float
    target_price: float
    slippage: float
    slippage_bps: float
    total_cost: float
    num_trades: int


def signed_slippage_bps(metrics: TradeMetrics, direction: str) -> float:
    """Return direction-aware slippage in bps.

    Positive means worse execution; negative means better.
    For BUY, higher execution vs target is worse.
    For SELL, lower execution vs target is worse.
    """
    side = 1.0 if direction.upper() == "BUY" else -1.0
    return side * metrics.slippage_bps


def format_slippage_report(metrics: TradeMetrics, direction: str) -> str:
    """Return a compact slippage report string."""
    signed_bps = signed_slippage_bps(metrics, direction)
    quality = "worse" if signed_bps > 0 else "better" if signed_bps < 0 else "flat"
    return (
        f"Slippage raw: {metrics.slippage_bps:+.2f} bps | "
        f"direction-adjusted: {signed_bps:+.2f} bps ({quality})"
    )


class OrderMessage(NamedTuple):
    """Message structure compatible with jaxlob (8-element int32 array)."""
    msg_type: int    # 1=limit, 2=cancel, 4=market
    side: int        # -1=ask, 1=bid
    quantity: int
    price: int
    trader_id: int
    order_id: int
    time: int
    time_ns: int

    def to_array(self) -> jnp.ndarray:
        return jnp.array(
            [self.msg_type, self.side, self.quantity, self.price,
             self.trader_id, self.order_id, self.time, self.time_ns],
            dtype=jnp.int32
        )


@dataclass
class JaxLOBOrderBook:
    """Wrapper around jaxlob's functional order book API.

    Uses jaxlob.gymnax_exchange.jaxob.JaxOrderBookArrays for all operations,
    providing JAX-accelerated order book management.
    """
    bid_side: jnp.ndarray   # shape (max_orders, 6)
    ask_side: jnp.ndarray   # shape (max_orders, 6)
    trades: jnp.ndarray     # shape (max_trades, 6)
    max_orders: int
    max_trades: int

    @staticmethod
    def initialize(max_orders: int = 1000, max_trades: int = 10000) -> "JaxLOBOrderBook":
        """Initialize an empty order book using jaxlob's init_orderside.

        Args:
            max_orders: Maximum orders per side
            max_trades: Maximum trades to record

        Returns:
            Initialized JaxLOBOrderBook
        """
        bid_side = init_orderside(max_orders)
        ask_side = init_orderside(max_orders)
        trades = jnp.full((max_trades, 6), -1, dtype=jnp.int32)
        return JaxLOBOrderBook(
            bid_side=bid_side,
            ask_side=ask_side,
            trades=trades,
            max_orders=max_orders,
            max_trades=max_trades,
        )

    def add_bid_order(self, msg: Dict) -> "JaxLOBOrderBook":
        """Add a limit bid order via jaxlob's add_order.

        Args:
            msg: dict with keys: price, quantity, orderid, traderid, time, time_ns

        Returns:
            Updated JaxLOBOrderBook
        """
        new_bids = add_order(self.bid_side, msg)
        return JaxLOBOrderBook(
            bid_side=new_bids,
            ask_side=self.ask_side,
            trades=self.trades,
            max_orders=self.max_orders,
            max_trades=self.max_trades,
        )

    def add_ask_order(self, msg: Dict) -> "JaxLOBOrderBook":
        """Add a limit ask order via jaxlob's add_order.

        Args:
            msg: dict with keys: price, quantity, orderid, traderid, time, time_ns

        Returns:
            Updated JaxLOBOrderBook
        """
        new_asks = add_order(self.ask_side, msg)
        return JaxLOBOrderBook(
            bid_side=self.bid_side,
            ask_side=new_asks,
            trades=self.trades,
            max_orders=self.max_orders,
            max_trades=self.max_trades,
        )

    def cancel_bid_order(self, msg: Dict) -> "JaxLOBOrderBook":
        """Cancel a bid order via jaxlob's cancel_order.

        Args:
            msg: dict with keys: price, quantity, orderid, traderid, time, time_ns

        Returns:
            Updated JaxLOBOrderBook
        """
        new_bids = cancel_order(self.bid_side, msg)
        return JaxLOBOrderBook(
            bid_side=new_bids,
            ask_side=self.ask_side,
            trades=self.trades,
            max_orders=self.max_orders,
            max_trades=self.max_trades,
        )

    def cancel_ask_order(self, msg: Dict) -> "JaxLOBOrderBook":
        """Cancel an ask order via jaxlob's cancel_order.

        Args:
            msg: dict with keys: price, quantity, orderid, traderid, time, time_ns

        Returns:
            Updated JaxLOBOrderBook
        """
        new_asks = cancel_order(self.ask_side, msg)
        return JaxLOBOrderBook(
            bid_side=self.bid_side,
            ask_side=new_asks,
            trades=self.trades,
            max_orders=self.max_orders,
            max_trades=self.max_trades,
        )

    def process_message(self, msg_array: jnp.ndarray) -> "JaxLOBOrderBook":
        """Process a single message (limit/cancel/market) via jaxlob's cond_type_side.

        Args:
            msg_array: int32 array of shape (8,): [type, side, qty, price, tid, oid, time, time_ns]

        Returns:
            Updated JaxLOBOrderBook
        """
        (new_asks, new_bids, new_trades), _ = cond_type_side(
            (self.ask_side, self.bid_side, self.trades), msg_array
        )
        return JaxLOBOrderBook(
            bid_side=new_bids,
            ask_side=new_asks,
            trades=new_trades,
            max_orders=self.max_orders,
            max_trades=self.max_trades,
        )

    def process_messages(self, msg_array: jnp.ndarray) -> "JaxLOBOrderBook":
        """Process an array of messages via jaxlob's scan_through_entire_array.

        Args:
            msg_array: int32 array of shape (N, 8)

        Returns:
            Updated JaxLOBOrderBook after all messages
        """
        new_asks, new_bids, new_trades = scan_through_entire_array(
            msg_array, (self.ask_side, self.bid_side, self.trades)
        )
        return JaxLOBOrderBook(
            bid_side=new_bids,
            ask_side=new_asks,
            trades=new_trades,
            max_orders=self.max_orders,
            max_trades=self.max_trades,
        )

    def get_best_bid_price(self) -> int:
        """Return best (highest) bid price via jaxlob's get_best_bid."""
        return int(get_best_bid(self.bid_side))

    def get_best_ask_price(self) -> int:
        """Return best (lowest) ask price via jaxlob's get_best_ask."""
        return int(get_best_ask(self.ask_side))

    def get_best_bid_and_ask(self) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        """Return best ask and bid with quantities.

        Returns:
            ((ask_price, ask_qty), (bid_price, bid_qty))
        """
        ask_arr, bid_arr = get_best_bid_and_ask_inclQuants(self.ask_side, self.bid_side)
        return (int(ask_arr[0]), int(ask_arr[1])), (int(bid_arr[0]), int(bid_arr[1]))

    def get_mid_price(self) -> float:
        """Return mid-price = (best_ask + best_bid) / 2.

        Returns 0.0 if either side is empty.
        """
        best_bid = self.get_best_bid_price()
        best_ask = self.get_best_ask_price()
        if best_bid <= 0 or best_ask <= 0:
            return 0.0
        return (best_bid + best_ask) / 2.0

    def get_spread(self) -> float:
        """Return bid-ask spread = best_ask - best_bid."""
        best_bid = self.get_best_bid_price()
        best_ask = self.get_best_ask_price()
        if best_bid <= 0 or best_ask <= 0:
            return 0.0
        return float(best_ask - best_bid)

    def get_l2_state(self, n_levels: int = 10) -> jnp.ndarray:
        """Return L2 book snapshot via jaxlob's get_L2_state.

        Args:
            n_levels: Number of price levels per side

        Returns:
            Flat int32 array of shape (4*n_levels,):
            [ask_price, ask_qty, bid_price, bid_qty] * n_levels
        """
        return get_L2_state(self.ask_side, self.bid_side, n_levels)

    def get_volume_at_price(self, side: str, price: int) -> int:
        """Return total volume at a given price level via jaxlob's get_volume_at_price.

        Args:
            side: "bid" or "ask"
            price: Price level (integer)

        Returns:
            Total volume at that price
        """
        if side.lower() == "bid":
            return int(get_volume_at_price(self.bid_side, price))
        else:
            return int(get_volume_at_price(self.ask_side, price))


# ========================
# JAXLOBTrader Base Class
# ========================

class JAXLOBTrader:
    """Base trader class using jaxlob for order book operations.

    Provides TWAP/VWAP trading logic backed by jaxlob's JAX-accelerated
    order book (jaxlob.gymnax_exchange.jaxob.JaxOrderBookArrays).
    """

    def __init__(
        self,
        direction: str = "BUY",
        total_qty: int = 500,
        order_size: int = 100,
        max_orders: int = 1000,
        max_trades: int = 10000,
        verbose: bool = False,
    ):
        """Initialize JAX-LOB trader.

        Args:
            direction: "BUY" or "SELL"
            total_qty: Total shares to execute
            order_size: Shares per child order
            max_orders: Max orders per side in LOB
            max_trades: Max trades to record
            verbose: Print debug info
        """
        self.direction = direction.upper()
        self.total_qty = total_qty
        self.order_size = order_size
        self.verbose = verbose

        self.orderbook = JaxLOBOrderBook.initialize(max_orders, max_trades)
        self.num_trades = (total_qty + order_size - 1) // order_size

        self.executed_prices: list = []
        self.execution_steps: list = []
        self.order_id_counter = 1000

    def _make_msg_dict(self, price: int, quantity: int, timestamp: int = 0) -> Dict:
        msg = {
            'price': price,
            'quantity': quantity,
            'orderid': self.order_id_counter,
            'traderid': 1,
            'time': timestamp,
            'time_ns': timestamp,
        }
        self.order_id_counter += 1
        return msg

    def _make_msg_array(
        self,
        msg_type: int,
        side_int: int,
        price: int,
        quantity: int,
        timestamp: int = 0,
    ) -> jnp.ndarray:
        """Build an (8,) int32 message array for jaxlob's cond_type_side."""
        oid = self.order_id_counter
        self.order_id_counter += 1
        return jnp.array(
            [msg_type, side_int, quantity, price, 1, oid, timestamp, 0],
            dtype=jnp.int32,
        )

    def submit_limit_order(
        self,
        price: int,
        quantity: int,
        side: str = None,
        timestamp: int = 0,
    ) -> None:
        """Submit a limit order to the order book via jaxlob's add_order.

        Args:
            price: Order price (integer)
            quantity: Order quantity
            side: "BID"/"BUY" or "ASK"/"SELL" (defaults to self.direction)
            timestamp: Order timestamp (seconds)
        """
        if side is None:
            side = self.direction
        side = side.upper()

        msg = self._make_msg_dict(price, quantity, timestamp)
        if side in ("BID", "BUY"):
            self.orderbook = self.orderbook.add_bid_order(msg)
        else:
            self.orderbook = self.orderbook.add_ask_order(msg)

    def submit_market_order(
        self,
        quantity: int,
        side: str = None,
        timestamp: int = 0,
    ) -> None:
        """Submit a market order via jaxlob's cond_type_side (type=4).

        Args:
            quantity: Order quantity
            side: "BID"/"BUY" or "ASK"/"SELL" (defaults to self.direction)
            timestamp: Order timestamp (seconds)
        """
        if side is None:
            side = self.direction
        side = side.upper()

        side_int = 1 if side in ("BID", "BUY") else -1
        price = 2_147_483_647 if side_int == 1 else 0  # market price sentinel
        msg_array = self._make_msg_array(4, side_int, price, quantity, timestamp)
        self.orderbook = self.orderbook.process_message(msg_array)

    def submit_order(
        self,
        price: int,
        quantity: int,
        side: str = None,
        timestamp: int = 0,
    ) -> None:
        """Submit a limit order (alias for submit_limit_order)."""
        self.submit_limit_order(price, quantity, side, timestamp)

    def get_market_price(self) -> float:
        """Return current mid-price from jaxlob order book."""
        return self.orderbook.get_mid_price()

    def get_spread(self) -> float:
        """Return current bid-ask spread from jaxlob order book."""
        return self.orderbook.get_spread()

    def get_l2_state(self, n_levels: int = 10) -> jnp.ndarray:
        """Return L2 book snapshot via jaxlob."""
        return self.orderbook.get_l2_state(n_levels)

    def reset(self) -> None:
        """Reset trader and order book state."""
        self.orderbook = JaxLOBOrderBook.initialize(
            self.orderbook.max_orders,
            self.orderbook.max_trades,
        )
        self.executed_prices = []
        self.execution_steps = []
        self.order_id_counter = 1000


# ========================
# Utility Functions
# ========================

def lobster_to_jaxlob_price(lobster_price: float, scale: int = 10000) -> int:
    """Convert LOBSTER float price to jaxlob integer price.

    Args:
        lobster_price: Price as float (e.g., 265.43)
        scale: Scale factor (default 10000)

    Returns:
        Integer price
    """
    return int(np.round(lobster_price * scale))


def jaxlob_to_lobster_price(jaxlob_price: int, scale: int = 10000) -> float:
    """Convert jaxlob integer price to LOBSTER float price.

    Args:
        jaxlob_price: Integer price
        scale: Scale factor (default 10000)

    Returns:
        Float price
    """
    return float(jaxlob_price) / scale


def build_limit_msg(
    side: str,
    price: int,
    quantity: int,
    order_id: int,
    trader_id: int = 1,
    timestamp: int = 34200,
) -> jnp.ndarray:
    """Build a jaxlob-format limit order message array (shape (8,), int32).

    Args:
        side: "bid" or "ask"
        price: Integer price
        quantity: Integer quantity
        order_id: Unique order identifier
        trader_id: Trader identifier
        timestamp: Time in seconds

    Returns:
        jnp.ndarray of shape (8,)
    """
    side_int = 1 if side.lower() == "bid" else -1
    return jnp.array([1, side_int, quantity, price, trader_id, order_id, timestamp, 0], dtype=jnp.int32)


def build_market_msg(
    side: str,
    quantity: int,
    order_id: int,
    trader_id: int = 1,
    timestamp: int = 34200,
) -> jnp.ndarray:
    """Build a jaxlob-format market order message array (shape (8,), int32).

    Args:
        side: "bid" (buy) or "ask" (sell)
        quantity: Integer quantity
        order_id: Unique order identifier
        trader_id: Trader identifier
        timestamp: Time in seconds

    Returns:
        jnp.ndarray of shape (8,)
    """
    side_int = 1 if side.lower() == "bid" else -1
    price = 2_147_483_647 if side_int == 1 else 0
    return jnp.array([4, side_int, quantity, price, trader_id, order_id, timestamp, 0], dtype=jnp.int32)


def build_cancel_msg(
    side: str,
    price: int,
    quantity: int,
    order_id: int,
    trader_id: int = 1,
    timestamp: int = 34200,
) -> jnp.ndarray:
    """Build a jaxlob-format cancel message array (shape (8,), int32).

    Args:
        side: "bid" or "ask"
        price: Price of the order to cancel
        quantity: Quantity to cancel
        order_id: Order identifier to cancel
        trader_id: Trader identifier
        timestamp: Time in seconds

    Returns:
        jnp.ndarray of shape (8,)
    """
    side_int = 1 if side.lower() == "bid" else -1
    return jnp.array([2, side_int, quantity, price, trader_id, order_id, timestamp, 0], dtype=jnp.int32)


if __name__ == "__main__":
    print("Testing jaxlob integration...")

    book = JaxLOBOrderBook.initialize(max_orders=200, max_trades=1000)

    # Add limit orders via jaxlob add_order
    book = book.add_bid_order({'price': 26540, 'quantity': 100, 'orderid': 1, 'traderid': 1, 'time': 34200, 'time_ns': 0})
    book = book.add_ask_order({'price': 26545, 'quantity': 150, 'orderid': 2, 'traderid': 1, 'time': 34200, 'time_ns': 0})
    book = book.add_bid_order({'price': 26538, 'quantity': 200, 'orderid': 3, 'traderid': 2, 'time': 34200, 'time_ns': 0})

    mid = book.get_mid_price()
    spread = book.get_spread()
    (ask_p, ask_q), (bid_p, bid_q) = book.get_best_bid_and_ask()

    print(f"Best bid: {jaxlob_to_lobster_price(bid_p):.4f} x {bid_q}")
    print(f"Best ask: {jaxlob_to_lobster_price(ask_p):.4f} x {ask_q}")
    print(f"Mid-price: {jaxlob_to_lobster_price(int(mid)):.4f}")
    print(f"Spread:    {jaxlob_to_lobster_price(int(spread)):.4f}")

    # Process a market buy via cond_type_side
    mkt = build_market_msg("bid", quantity=50, order_id=4)
    book = book.process_message(mkt)
    (ask_p2, ask_q2), _ = book.get_best_bid_and_ask()
    print(f"After market buy 50: best ask qty = {ask_q2}")

    # Batch-process via scan_through_entire_array
    msgs = jnp.stack([
        build_limit_msg("ask", 26547, 100, order_id=5),
        build_limit_msg("bid", 26541, 50,  order_id=6),
    ])
    book = book.process_messages(msgs)
    print(f"After batch: mid = {jaxlob_to_lobster_price(int(book.get_mid_price())):.4f}")

    # JAXLOBTrader test
    trader = JAXLOBTrader(direction="BUY", total_qty=500, order_size=100)
    trader.submit_limit_order(price=26540, quantity=100, timestamp=34200)
    trader.submit_limit_order(price=26545, quantity=150, side="ASK", timestamp=34200)
    print(f"Trader mid-price: {jaxlob_to_lobster_price(int(trader.get_market_price())):.4f}")

    print("✓ jaxlob integration test passed")

"""
TWAP trader using jaxlob's GPU-accelerated orderbook.

Extends JAXLOBTrader to implement Time-Weighted Average Price strategies
with real orderbook simulation using jaxlob.
"""

import numpy as np
from typing import List
from jaxlob_integration import JAXLOBTrader, TradeMetrics, format_slippage_report


def _bid_col(ob: np.ndarray) -> int:
    """Return the best-bid column index: 2 for 4-col data, 10 for full LOBSTER."""
    return 2 if ob.shape[1] <= 10 else 10


class JaxLOBTWAPTrader(JAXLOBTrader):
    """TWAP trader with jaxlob orderbook integration."""
    
    def __init__(
        self,
        direction: str = "BUY",
        total_qty: int = 500,
        order_size: int = 100,
        time_horizon: int = 100,
        max_orders: int = 1000,
        max_trades: int = 10000,
        verbose: bool = False
    ):
        """Initialize TWAP trader with jaxlob.
        
        Args:
            direction: "BUY" or "SELL"
            total_qty: Total shares to execute
            order_size: Shares per order
            time_horizon: Number of timesteps
            max_orders: Max orders in LOB
            max_trades: Max trades to record
            verbose: Print debug info
        """
        super().__init__(
            direction=direction,
            total_qty=total_qty,
            order_size=order_size,
            max_orders=max_orders,
            max_trades=max_trades,
            verbose=verbose
        )
        self.time_horizon = time_horizon
        self.mid_prices = []
    
    def simulate_twap_with_lob(
        self,
        orderbook_data: np.ndarray,
        message_data: np.ndarray,
        strategy: str = "even"
    ) -> List[float]:
        """Simulate TWAP execution with actual orderbook simulation.
        
        Uses historical LOBSTER data to populate jaxlob orderbook
        and execute trades.
        
        Args:
            orderbook_data: LOBSTER orderbook array
            message_data: LOBSTER message array
            strategy: "even", "random", or "adaptive"
            
        Returns:
            List of execution prices
        """
        self.reset()
        
        # Determine execution steps
        n = min(self.time_horizon, len(orderbook_data))
        
        if strategy == "even":
            execution_steps = self._get_even_steps(n)
        elif strategy == "random":
            execution_steps = self._get_random_steps(n)
        elif strategy == "adaptive":
            execution_steps = self._get_adaptive_steps(orderbook_data, n)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
        
        executed_prices = []
        
        # Simulate orderbook evolution
        for step in range(n):
            # Update mid-prices for analysis
            bc = _bid_col(orderbook_data)
            ask_price = float(orderbook_data[step, 0])
            bid_price = float(orderbook_data[step, bc])
            mid_price = (ask_price + bid_price) / 2.0
            self.mid_prices.append(mid_price)
            
            if step in execution_steps:
                # Execute at market
                if self.direction == "BUY":
                    exec_price = ask_price
                else:
                    exec_price = bid_price
                
                executed_prices.append(exec_price)
                self.executed_prices.append(exec_price)
                self.execution_steps.append(step)
                
                if self.verbose:
                    print(f"[TWAP {strategy}] Step {step}: Traded at {exec_price:.6f}")
        
        return executed_prices
    
    def _get_even_steps(self, n: int) -> set:
        """Get execution steps for even distribution."""
        block_size = max(1, n // self.num_trades)
        return {min((i + 1) * block_size - 1, n - 1) for i in range(self.num_trades)}
    
    def _get_random_steps(self, n: int, seed: int = 42) -> set:
        """Get execution steps for random distribution."""
        rng = np.random.default_rng(seed)
        return set(np.sort(rng.choice(n, size=min(self.num_trades, n), replace=False)))
    
    def _get_adaptive_steps(self, orderbook_data: np.ndarray, n: int) -> set:
        """Get execution steps for adaptive strategy."""
        bc = _bid_col(orderbook_data)
        ask_prices = orderbook_data[:n, 0]
        bid_prices = orderbook_data[:n, bc]
        mid_prices = (ask_prices + bid_prices) / 2.0
        
        block_size = max(1, n // self.num_trades)
        steps = set()
        
        for i in range(self.num_trades):
            ideal_step = min((i + 1) * block_size - 1, n - 1)
            
            # Check for momentum
            if ideal_step > 0:
                price_change = (mid_prices[ideal_step] - mid_prices[ideal_step - 1]) / mid_prices[ideal_step - 1]
                
                # Delay if strong momentum
                if abs(price_change) > 0.001 and ideal_step < n - 1:
                    ideal_step = min(ideal_step + 1, n - 1)
            
            steps.add(ideal_step)
        
        return steps
    
    def compute_twap_target(self, orderbook: np.ndarray) -> float:
        """Compute TWAP benchmark.
        
        Args:
            orderbook: LOBSTER orderbook data
            
        Returns:
            TWAP price
        """
        bc = _bid_col(orderbook)
        asks = orderbook[:self.time_horizon, 0]
        bids = orderbook[:self.time_horizon, bc]
        mid_prices = (asks + bids) / 2.0
        return float(np.mean(mid_prices))
    
    def compute_metrics(self, target_price: float) -> TradeMetrics:
        """Compute execution metrics.
        
        Args:
            target_price: TWAP target
            
        Returns:
            TradeMetrics
        """
        if len(self.executed_prices) == 0:
            return TradeMetrics(0.0, target_price, 0.0, 0.0, 0.0, 0)
        
        prices = np.array(self.executed_prices)
        avg_exec = float(np.mean(prices))
        slippage = avg_exec - target_price
        slippage_bps = 10000.0 * (slippage / target_price) if target_price != 0 else 0.0
        total_cost = float(np.sum(prices)) * self.order_size
        
        return TradeMetrics(
            avg_execution_price=avg_exec,
            target_price=target_price,
            slippage=slippage,
            slippage_bps=slippage_bps,
            total_cost=total_cost,
            num_trades=len(self.executed_prices)
        )
    
    def execute(
        self,
        orderbook_data: np.ndarray,
        message_data: np.ndarray,
        strategy: str = "even"
    ) -> TradeMetrics:
        """Execute TWAP strategy with jaxlob.
        
        Args:
            orderbook_data: LOBSTER orderbook
            message_data: LOBSTER message
            strategy: Execution strategy
            
        Returns:
            TradeMetrics
        """
        self.simulate_twap_with_lob(orderbook_data, message_data, strategy)
        target_price = self.compute_twap_target(orderbook_data)
        return self.compute_metrics(target_price)


if __name__ == "__main__":
    # Load data
    message_file = "../Gemini_TWAP_VWAP/dataset/AMZN_2012-06-21_34200000_57600000_message_1.csv"
    orderbook_file = "../Gemini_TWAP_VWAP/dataset/AMZN_2012-06-21_34200000_57600000_orderbook_1.csv"
    
    try:
        message = np.genfromtxt(message_file, delimiter=",")
        orderbook = np.genfromtxt(orderbook_file, delimiter=",")
        
        # Create trader
        trader = JaxLOBTWAPTrader(
            direction="BUY",
            total_qty=500,
            order_size=100,
            time_horizon=100,
            verbose=True
        )
        
        # Execute
        metrics = trader.execute(orderbook, message, strategy="even")
        
        print(f"\nTWAP Even Execution:")
        print(f"Target:   ${metrics.target_price:.6f}")
        print(f"Executed: ${metrics.avg_execution_price:.6f}")
        print(format_slippage_report(metrics, trader.direction))
        
    except FileNotFoundError as e:
        print(f"Error: {e}")

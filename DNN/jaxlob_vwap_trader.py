"""
VWAP trader using jaxlob's GPU-accelerated orderbook.

Extends JAXLOBTrader to implement Volume-Weighted Average Price strategies
with real orderbook simulation using jaxlob.
"""

import numpy as np
from typing import List, Dict
from jaxlob_integration import JAXLOBTrader, TradeMetrics, format_slippage_report


def _bid_col(ob: np.ndarray) -> int:
    """Return the best-bid column index: 2 for 4-col data, 10 for full LOBSTER."""
    return 2 if ob.shape[1] <= 10 else 10


class JaxLOBVWAPTrader(JAXLOBTrader):
    """VWAP trader with jaxlob orderbook integration."""
    
    def __init__(
        self,
        direction: str = "BUY",
        total_qty: int = 500,
        order_size: int = 100,
        time_horizon: int = 100,
        volume_lookback: int = 10,
        max_orders: int = 1000,
        max_trades: int = 10000,
        verbose: bool = False
    ):
        """Initialize VWAP trader with jaxlob.
        
        Args:
            direction: "BUY" or "SELL"
            total_qty: Total shares to execute
            order_size: Shares per order
            time_horizon: Number of timesteps
            volume_lookback: Window for volume estimation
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
        self.volume_lookback = volume_lookback
        self.volume_history = []
    
    def simulate_vwap_with_lob(
        self,
        message_data: np.ndarray,
        orderbook_data: np.ndarray,
        strategy: str = "causal"
    ) -> List[float]:
        """Simulate VWAP execution with actual orderbook simulation.
        
        Uses historical LOBSTER data to populate jaxlob orderbook
        and execute trades proportional to volume.
        
        Args:
            message_data: LOBSTER message array (contains volume)
            orderbook_data: LOBSTER orderbook array
            strategy: "deterministic", "causal", or "adaptive"
            
        Returns:
            List of execution prices
        """
        self.reset()
        
        # Extract volumes
        volumes = message_data[:self.time_horizon, 3]
        total_volume = np.sum(volumes)
        
        n = min(self.time_horizon, len(orderbook_data))
        cumulative_volume = 0.0
        executed_prices = []
        orders_done = 0
        
        for step in range(n):
            if orders_done >= self.num_trades:
                break
            
            cumulative_volume += volumes[step]
            self.volume_history.append(volumes[step])
            
            # Get execution price
            if self.direction == "BUY":
                exec_price = float(orderbook_data[step, 0])  # Best ask
            else:
                exec_price = float(orderbook_data[step, _bid_col(orderbook_data)])
            
            # Determine if should execute based on strategy
            should_execute = False
            
            if strategy == "deterministic":
                # Non-causal: know total volume
                volume_progress = cumulative_volume / total_volume
                ideal_trades = int(np.round(volume_progress * self.num_trades))
                should_execute = orders_done < ideal_trades
                
            elif strategy == "causal":
                # Causal: estimate total from observed + time
                time_fraction = (step + 1) / self.time_horizon
                estimated_total = cumulative_volume / max(time_fraction, 1e-6)
                volume_progress = cumulative_volume / estimated_total if estimated_total > 0 else 0.0
                ideal_trades = int(np.round(volume_progress * self.num_trades))
                should_execute = orders_done < ideal_trades
                
            elif strategy == "adaptive":
                # Adaptive: use recent volume rate
                lookback_start = max(0, step - self.volume_lookback)
                recent_volumes = volumes[lookback_start:step+1]
                avg_volume = np.mean(recent_volumes) if len(recent_volumes) > 0 else 0
                
                steps_remaining = self.time_horizon - step
                estimated_remaining = avg_volume * max(1, steps_remaining)
                estimated_total = cumulative_volume + estimated_remaining
                
                volume_progress = cumulative_volume / estimated_total if estimated_total > 0 else 0.0
                ideal_trades = int(np.round(volume_progress * self.num_trades))
                should_execute = orders_done < ideal_trades
            
            if should_execute:
                executed_prices.append(exec_price)
                self.executed_prices.append(exec_price)
                self.execution_steps.append(step)
                orders_done += 1
                
                if self.verbose:
                    print(f"[VWAP {strategy}] Step {step}: VolProg {volume_progress:.3f}, "
                          f"Traded at {exec_price:.6f}")
        
        return executed_prices
    
    def compute_vwap_target(self, message_data: np.ndarray) -> float:
        """Compute VWAP benchmark.
        
        VWAP = sum(price * volume) / sum(volume)
        
        Args:
            message_data: LOBSTER message data
            
        Returns:
            VWAP price
        """
        volumes = message_data[:self.time_horizon, 3]
        prices = message_data[:self.time_horizon, 4]
        
        total_volume = np.sum(volumes)
        if total_volume == 0:
            return float(np.mean(prices))
        
        return float(np.sum(prices * volumes) / total_volume)
    
    def compute_metrics(self, target_price: float) -> TradeMetrics:
        """Compute execution metrics.
        
        Args:
            target_price: VWAP target
            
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
        message_data: np.ndarray,
        orderbook_data: np.ndarray,
        strategy: str = "causal"
    ) -> TradeMetrics:
        """Execute VWAP strategy with jaxlob.
        
        Args:
            message_data: LOBSTER message data
            orderbook_data: LOBSTER orderbook data
            strategy: Execution strategy
            
        Returns:
            TradeMetrics
        """
        self.simulate_vwap_with_lob(message_data, orderbook_data, strategy)
        target_price = self.compute_vwap_target(message_data)
        return self.compute_metrics(target_price)
    
    def compare_strategies(
        self,
        message_data: np.ndarray,
        orderbook_data: np.ndarray
    ) -> Dict[str, TradeMetrics]:
        """Compare multiple VWAP strategies.
        
        Args:
            message_data: LOBSTER message data
            orderbook_data: LOBSTER orderbook data
            
        Returns:
            Dictionary of strategy results
        """
        results = {}
        
        for strategy in ["deterministic", "causal", "adaptive"]:
            metrics = self.execute(message_data, orderbook_data, strategy)
            results[strategy] = metrics
            print(f"\nVWAP {strategy.upper()}: {format_slippage_report(metrics, self.direction)}")
        
        return results


if __name__ == "__main__":
    # Load data
    message_file = "../Gemini_TWAP_VWAP/dataset/AMZN_2012-06-21_34200000_57600000_message_1.csv"
    orderbook_file = "../Gemini_TWAP_VWAP/dataset/AMZN_2012-06-21_34200000_57600000_orderbook_1.csv"
    
    try:
        message = np.genfromtxt(message_file, delimiter=",")
        orderbook = np.genfromtxt(orderbook_file, delimiter=",")
        
        # Create trader
        trader = JaxLOBVWAPTrader(
            direction="BUY",
            total_qty=500,
            order_size=100,
            time_horizon=100,
            verbose=True
        )
        
        # Execute
        metrics = trader.execute(message, orderbook, strategy="causal")
        
        print(f"\nVWAP Causal Execution:")
        print(f"Target:   ${metrics.target_price:.6f}")
        print(f"Executed: ${metrics.avg_execution_price:.6f}")
        print(format_slippage_report(metrics, trader.direction))
        
    except FileNotFoundError as e:
        print(f"Error: {e}")

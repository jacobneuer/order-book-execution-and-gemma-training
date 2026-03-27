"""
Wrapper for using trained DNN model for real-time trading decisions.
"""

import numpy as np
import os
from dnn_model import DNNTrainer
from dnn_data_generator import JaxLOBDataGenerator
from jaxlob_integration import TradeMetrics, format_slippage_report


def _bid_col(ob: np.ndarray) -> int:
    """Return the best-bid column index: 2 for 4-col data, 10 for full LOBSTER."""
    return 2 if ob.shape[1] <= 10 else 10


class DNNExecutionPredictor:
    """Use trained DNN to predict EXECUTE/HOLD decisions."""
    
    def __init__(
        self,
        model_path: str = "results/dnn_model.pkl",
        stats_path: str = "data/training_data.npz"
    ):
        self.model_path = model_path
        self.stats_path = stats_path
        self.trainer = None
        self.generator = JaxLOBDataGenerator()
        self.feat_mean = None
        self.feat_std = None
        self.decision_threshold = 0.5
        
        if os.path.exists(model_path):
            self.load(model_path)
        else:
            raise FileNotFoundError(f"Model not found at {model_path}")
    
    def load(self, model_path: str):
        """Load trained model."""
        self.trainer = DNNTrainer()
        self.trainer.load(model_path)
        if os.path.exists(self.stats_path):
            stats = np.load(self.stats_path)
            self.feat_mean = stats["feat_mean"]
            self.feat_std = stats["feat_std"]
            if "decision_threshold" in stats:
                self.decision_threshold = float(stats["decision_threshold"])
        print(f"✓ Loaded model from {model_path}")
        if self.feat_mean is not None and self.feat_std is not None:
            print(f"✓ Loaded normalization stats from {self.stats_path}")
        print(f"✓ Using decision threshold: {self.decision_threshold:.2f}")
    
    def _normalize_features(self, features: np.ndarray) -> np.ndarray:
        """Apply training-set normalization when stats are available."""
        if self.feat_mean is None or self.feat_std is None:
            return features
        return (features - self.feat_mean) / self.feat_std
    
    def predict_from_orderbook(
        self,
        orderbook: np.ndarray,
        step: int,
        orders_done: int = 0,
        threshold: float = None,
        return_confidence: bool = False,
        message: np.ndarray = None,
    ):
        """Predict decision from orderbook snapshot.
        
        Args:
            orderbook: LOBSTER orderbook array
            step: Current timestep
            orders_done: Number of orders completed
            threshold: Probability threshold for EXECUTE
            return_confidence: Also return confidence
            message: LOBSTER message array (needed for volume features)
            
        Returns:
            Decision (0=HOLD, 1=EXECUTE) or (decision, confidence)
        """
        features = self.generator.extract_orderbook_features(orderbook, step, message=message)
        features = self._normalize_features(features).reshape(1, -1)
        
        confidence = float(self.trainer.predict_proba(features)[0])
        use_threshold = self.decision_threshold if threshold is None else threshold
        decision = int(confidence >= use_threshold)
        
        if return_confidence:
            return decision, confidence
        
        return decision
    
    def predict_batch(
        self,
        orderbook: np.ndarray,
        steps: np.ndarray,
        threshold: float = None,
        return_confidence: bool = False,
        message: np.ndarray = None,
    ) -> np.ndarray:
        """Batch predict for multiple timesteps.
        
        Args:
            orderbook: LOBSTER orderbook
            steps: Array of timestep indices
            threshold: Probability threshold for EXECUTE
            return_confidence: Also return confidences
            message: LOBSTER message array (needed for volume features)
            
        Returns:
            (n_steps,) array of decisions
        """
        features_list = []
        for step in steps:
            features = self.generator.extract_orderbook_features(orderbook, step, message=message)
            features_list.append(features)
        
        features = self._normalize_features(np.array(features_list))
        confidences = np.array(self.trainer.predict_proba(features))
        use_threshold = self.decision_threshold if threshold is None else threshold
        decisions = (confidences >= use_threshold).astype(np.int32)
        
        if return_confidence:
            return decisions, confidences
        
        return decisions
    
    def compute_twap_target(self, orderbook: np.ndarray, time_horizon: int = None) -> float:
        """Compute the TWAP benchmark used for DNN execution reporting."""
        horizon = min(time_horizon or len(orderbook), len(orderbook))
        bc = _bid_col(orderbook)
        asks = orderbook[:horizon, 0]
        bids = orderbook[:horizon, bc]
        mid_prices = (asks + bids) / 2.0
        return float(np.mean(mid_prices))

    def compute_vwap_target(
        self, message: np.ndarray, time_horizon: int, fallback_price: float
    ) -> float:
        """Compute VWAP target from message data (volume-weighted trade price)."""
        if message is None or message.ndim < 2 or message.shape[1] <= 4:
            return float(fallback_price)

        n = min(time_horizon, len(message))
        vols = message[:n, 3].astype(np.float64, copy=False)
        prices = message[:n, 4].astype(np.float64, copy=False)

        total_vol = float(np.sum(vols))
        if total_vol <= 0:
            return float(np.mean(prices)) if len(prices) else float(fallback_price)
        return float(np.sum(prices * vols) / total_vol)
    
    def compute_execution_metrics(
        self,
        executed_prices: list[float],
        target_price: float,
        order_size: int
    ) -> TradeMetrics:
        """Convert executed DNN trades into a slippage report."""
        if len(executed_prices) == 0:
            return TradeMetrics(0.0, target_price, 0.0, 0.0, 0.0, 0)
        
        prices = np.array(executed_prices, dtype=np.float64)
        avg_exec = float(np.mean(prices))
        slippage = avg_exec - target_price
        slippage_bps = 10000.0 * (slippage / target_price) if target_price != 0 else 0.0
        total_cost = float(np.sum(prices)) * order_size
        
        return TradeMetrics(
            avg_execution_price=avg_exec,
            target_price=target_price,
            slippage=slippage,
            slippage_bps=slippage_bps,
            total_cost=total_cost,
            num_trades=len(executed_prices)
        )
    
    def run_execution(
        self,
        orderbook: np.ndarray,
        direction: str = "BUY",
        time_horizon: int = 100,
        total_qty: int = 500,
        order_size: int = 100,
        verbose: bool = False,
        message: np.ndarray = None,
        benchmark: str = "vwap",
    ) -> TradeMetrics:
        """Run a DNN-guided execution schedule and report end-of-run slippage.

        Precomputes window-relative features to match training conditions:
        features [14] (time_progress), [15] (urgency), [27] (cum_vol_frac),
        and [29] (vol_progress - time_progress) are recomputed per-window.
        """
        n = min(time_horizon, len(orderbook))
        max_trades = max(1, total_qty // order_size)

        ob_window = orderbook[:n]
        msg_window = None
        if message is not None:
            msg_n = min(n, len(message))
            msg_window = message[:msg_n]

        feats = self.generator._precompute_orderbook_features(ob_window, msg_window).copy()

        # Recompute window-relative time & volume features
        for i in range(n):
            feats[i, 14] = i / max(1, n - 1)  # time_progress 0→1

        if msg_window is not None and msg_window.ndim > 1 and msg_window.shape[1] > 3:
            win_vols = msg_window[:, 3].copy()
        else:
            win_vols = np.ones(n, dtype=np.float64)
        if len(win_vols) < n:
            win_vols = np.pad(win_vols, (0, n - len(win_vols)), constant_values=1.0)

        total_vol = np.sum(win_vols)
        if total_vol <= 0:
            total_vol = 1.0
        cum_vol = np.cumsum(win_vols)
        cum_vol_frac = cum_vol / total_vol
        feats[:, 27] = cum_vol_frac[:n]
        feats[:, 29] = cum_vol_frac[:n] - feats[:, 14]

        executed_prices = []
        executed_steps = []
        orders_done = 0

        bc = _bid_col(orderbook)
        for step in range(n):
            if orders_done >= max_trades:
                break

            steps_remaining = n - step
            orders_remaining = max_trades - orders_done
            feats[step, 15] = orders_remaining / max(1, steps_remaining)

            x = self._normalize_features(feats[step:step + 1])
            confidence = float(self.trainer.predict_proba(x)[0])
            decision = int(confidence >= self.decision_threshold)

            if decision != 1:
                continue

            if direction.upper() == "BUY":
                exec_price = float(orderbook[step, 0])
            else:
                exec_price = float(orderbook[step, bc])

            executed_prices.append(exec_price)
            executed_steps.append(step)
            orders_done += 1

            if verbose:
                print(f"[DNN] Step {step}: EXECUTE at {exec_price:.6f} "
                      f"(conf={confidence:.4f})")

        twap_mid = self.compute_twap_target(orderbook, time_horizon=n)
        if benchmark.lower() == "vwap":
            target_price = self.compute_vwap_target(
                msg_window, time_horizon=n, fallback_price=twap_mid
            )
        else:
            target_price = twap_mid
        metrics = self.compute_execution_metrics(executed_prices, target_price, order_size)
        
        print("\nDNN Execution Summary:")
        print(f"Direction: {direction.upper()}")
        print(f"Trades:    {metrics.num_trades}/{max_trades}")
        if executed_steps:
            print(f"Steps:     {executed_steps}")
        print(f"Target:    ${metrics.target_price:.6f} ({benchmark.upper()})")
        print(f"Executed:  ${metrics.avg_execution_price:.6f}")
        print(format_slippage_report(metrics, direction))
        
        return metrics


def run_vwap_baseline(orderbook, message, time_horizon, direction="BUY",
                      total_qty=500, order_size=100):
    """Run deterministic VWAP baseline for comparison."""
    from jaxlob_vwap_trader import JaxLOBVWAPTrader
    trader = JaxLOBVWAPTrader(
        direction=direction,
        total_qty=total_qty,
        order_size=order_size,
        time_horizon=time_horizon,
        verbose=False,
    )
    prices = trader.simulate_vwap_with_lob(message, orderbook, strategy="deterministic")
    target = trader.compute_vwap_target(message)
    metrics = trader.compute_metrics(target)
    return metrics, trader.execution_steps


def run_comparison(ob_file, msg_file, predictor, horizons=None, subsample=10):
    """Run DNN vs VWAP on one data file and print side-by-side results."""
    if horizons is None:
        horizons = [500, 1000, 2000]

    orderbook = np.loadtxt(ob_file, delimiter=",")
    message = np.loadtxt(msg_file, delimiter=",")
    if orderbook.ndim == 1:
        orderbook = orderbook.reshape(1, -1)
    if message.ndim == 1:
        message = message.reshape(1, -1)

    if subsample > 1:
        orderbook = orderbook[::subsample]
        message = message[::subsample]

    fname = os.path.basename(ob_file)
    print(f"\n{'='*60}")
    print(f"  {fname}  ({len(orderbook):,} rows)")
    print(f"{'='*60}")

    for horizon in horizons:
        if horizon > len(orderbook):
            continue

        print(f"\n  --- Horizon: {horizon} steps ---")

        dnn_metrics = predictor.run_execution(
            orderbook, direction="BUY", time_horizon=horizon,
            total_qty=500, order_size=100, verbose=False, message=message,
            benchmark="vwap",
        )

        vwap_metrics, vwap_steps = run_vwap_baseline(
            orderbook, message, time_horizon=horizon,
        )

        print(f"  {'':20s} {'DNN':>12s}   {'VWAP':>12s}")
        print(f"  {'Trades':20s} {dnn_metrics.num_trades:>12d}   {vwap_metrics.num_trades:>12d}")
        print(f"  {'Avg Price':20s} {dnn_metrics.avg_execution_price:>12.2f}   {vwap_metrics.avg_execution_price:>12.2f}")
        print(f"  {'Target (VWAP)':20s} {dnn_metrics.target_price:>12.2f}   {vwap_metrics.target_price:>12.2f}")
        print(f"  {'Slippage (bps)':20s} {dnn_metrics.slippage_bps:>+12.2f}   {vwap_metrics.slippage_bps:>+12.2f}")

        if dnn_metrics.num_trades > 0 and vwap_metrics.num_trades > 0:
            diff = dnn_metrics.slippage_bps - vwap_metrics.slippage_bps
            print(f"  {'DNN vs VWAP':20s} {diff:>+12.2f} bps")


if __name__ == "__main__":
    import os
    from train_dnn import discover_data_root

    print("\n" + "=" * 60)
    print("DNN vs VWAP SLIPPAGE COMPARISON")
    print("=" * 60)

    try:
        predictor = DNNExecutionPredictor("results/dnn_model.pkl")
    except FileNotFoundError:
        print("Model not trained yet. Run: python train_dnn.py")
        raise SystemExit(1)

    splits = discover_data_root("data/rawLOBSTER")
    eval_key = None
    for key in splits:
        lower = key.lower()
        if "eval" in lower or "holdout" in lower or "test" in lower:
            eval_key = key
            break

    if eval_key is None:
        print("No eval/holdout data found under data/rawLOBSTER/")
        raise SystemExit(1)

    eval_msgs, eval_obs = splits[eval_key]
    print(f"\nEval data ({eval_key}): {len(eval_obs)} day(s)")

    for msg_f, ob_f in zip(eval_msgs, eval_obs):
        run_comparison(ob_f, msg_f, predictor, horizons=[500, 1000, 2000])

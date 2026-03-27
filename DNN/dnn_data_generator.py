"""
Generate training data from JAXLOB trader executions.
Creates synthetic dataset of orderbook states and optimal TWAP decisions.
"""

import numpy as np
from typing import Tuple, List, Dict
from dataclasses import dataclass
import os



@dataclass
class TrainingExample:
    """Single training example: orderbook state → decision"""
    features: np.ndarray          # (N_FEATURES,) orderbook features
    label: int                     # 0=HOLD, 1=EXECUTE
    step: int
    orders_done: int
    ideal_orders: int
    metadata: Dict


class JaxLOBDataGenerator:
    """Generate training data from JAXLOB executions."""
    
    def __init__(
        self,
        total_trades: int = 5,
        order_size: float = 100.0,
        time_horizon: int = 100,
        verbose: bool = False
    ):
        self.total_trades = total_trades
        self.order_size = order_size
        self.time_horizon = time_horizon
        self.verbose = verbose
        self.examples: List[TrainingExample] = []
    
    N_FEATURES = 30

    def _precompute_orderbook_features(self, orderbook: np.ndarray, message: np.ndarray = None) -> np.ndarray:
        """Vectorized feature extraction for the entire orderbook at once.

        Returns:
            (n_rows, N_FEATURES) array of features for every row.
            Features [14] (time_progress) and [15] (urgency) are placeholders
            and get overridden per-window in generate_from_orderbook.
        """
        n = len(orderbook)
        n_cols = orderbook.shape[1] if orderbook.ndim > 1 else 4

        ask_price = orderbook[:, 0]
        ask_vol = orderbook[:, 1]
        bid_price = orderbook[:, 2]
        bid_vol = orderbook[:, 3] if n_cols > 3 else np.zeros(n)

        mid_price = (ask_price + bid_price) / 2.0
        spread = ask_price - bid_price
        total_vol = ask_vol + bid_vol

        global_mid = np.mean(mid_price[:min(100, n)])

        mid_shift1 = np.roll(mid_price, 1);  mid_shift1[0] = mid_price[0]
        mid_shift5 = np.roll(mid_price, 5);  mid_shift5[:5] = mid_price[0]
        mid_shift10 = np.roll(mid_price, 10); mid_shift10[:10] = mid_price[0]
        mid_shift20 = np.roll(mid_price, 20); mid_shift20[:20] = mid_price[0]

        ret1 = (mid_price - mid_shift1) / (mid_shift1 + 1e-8)
        ret5 = (mid_price - mid_shift5) / (mid_shift5 + 1e-8)
        ret10 = (mid_price - mid_shift10) / (mid_shift10 + 1e-8)
        ret20 = (mid_price - mid_shift20) / (mid_shift20 + 1e-8)

        vol_imbalance = np.where(total_vol > 0, (bid_vol - ask_vol) / total_vol, 0.0)

        spread_shift1 = np.roll(spread, 1); spread_shift1[0] = spread[0]
        spread_chg = spread - spread_shift1

        ask_vol_shift1 = np.roll(ask_vol, 1); ask_vol_shift1[0] = ask_vol[0]
        bid_vol_shift1 = np.roll(bid_vol, 1); bid_vol_shift1[0] = bid_vol[0]
        ask_vol_chg = ask_vol - ask_vol_shift1
        bid_vol_chg = bid_vol - bid_vol_shift1

        # Order flow imbalance (OFI): net aggressive volume change
        ofi = bid_vol_chg - ask_vol_chg
        kernel5 = np.ones(5) / 5.0
        ofi_ma5 = np.convolve(ofi, kernel5, mode="same")

        def rolling_std(arr, window=10):
            cs = np.cumsum(arr)
            cs2 = np.cumsum(arr ** 2)
            cs = np.insert(cs, 0, 0.0)
            cs2 = np.insert(cs2, 0, 0.0)
            result = np.zeros(n)
            for i in range(1, n):
                w = min(i, window)
                s = cs[i + 1] - cs[i + 1 - w]
                s2 = cs2[i + 1] - cs2[i + 1 - w]
                mean = s / w
                var = s2 / w - mean ** 2
                result[i] = np.sqrt(max(var, 0.0))
            return result

        raw_ret = np.diff(mid_price) / (mid_price[:-1] + 1e-8)
        raw_ret = np.insert(raw_ret, 0, 0.0)
        price_vol = rolling_std(raw_ret, 10)

        vol_vol = rolling_std(ask_vol, 10) / (np.maximum(
            np.convolve(ask_vol, np.ones(10) / 10, mode="same"), 1e-8))

        kernel20 = np.ones(20) / 20.0
        avg_ask_vol = np.convolve(ask_vol, kernel20, mode="same")
        avg_bid_vol = np.convolve(bid_vol, kernel20, mode="same") if n_cols > 3 else np.full(n, 1e-8)
        ask_pressure = ask_vol / (avg_ask_vol + 1e-8)
        bid_pressure = bid_vol / (avg_bid_vol + 1e-8)

        norm_ask = ask_price / (global_mid + 1e-8) - 1.0
        norm_bid = bid_price / (global_mid + 1e-8) - 1.0
        safe_mid = np.maximum(mid_price, 1e-8)
        norm_mid = np.log(safe_mid) - np.log(max(global_mid, 1e-8))
        spread_frac = spread / safe_mid
        time_progress = np.arange(n, dtype=np.float32) / max(1, n - 1)

        # Rolling spread percentile (where current spread sits in last 50 steps)
        def rolling_percentile(arr, window=50):
            result = np.full(n, 0.5, dtype=np.float32)
            for i in range(1, n):
                w = min(i, window)
                window_vals = arr[i - w:i + 1]
                result[i] = np.mean(window_vals <= arr[i])
            return result

        spread_pctl = rolling_percentile(spread, 50)

        # Depth ratio: total bid depth / total ask depth (log scale)
        depth_ratio = np.log1p(np.maximum(bid_vol, 0)) - np.log1p(np.maximum(ask_vol, 0))

        # Microprice: volume-weighted mid
        microprice_raw = np.where(
            total_vol > 0,
            (ask_price * bid_vol + bid_price * ask_vol) / total_vol,
            mid_price,
        )
        microprice = (microprice_raw - mid_price) / (safe_mid + 1e-8) * 10000

        # --- Volume features from message data ---
        if message is not None and message.ndim > 1 and message.shape[1] > 3:
            msg_n = min(n, len(message))
            trade_vol = np.zeros(n, dtype=np.float64)
            trade_vol[:msg_n] = message[:msg_n, 3]
        else:
            trade_vol = np.ones(n, dtype=np.float64)

        log_trade_vol = np.log1p(np.maximum(trade_vol, 0))

        # Cumulative volume fraction (how much of total volume has occurred)
        cum_vol = np.cumsum(trade_vol)
        total_trade_vol = cum_vol[-1] if cum_vol[-1] > 0 else 1.0
        cum_vol_frac = cum_vol / total_trade_vol

        # Rolling average trade volume (10-step)
        kernel10 = np.ones(10) / 10.0
        avg_trade_vol = np.convolve(trade_vol, kernel10, mode="same")
        trade_vol_ratio = trade_vol / (avg_trade_vol + 1e-8)

        features = np.column_stack([
            norm_ask,                                                    # [0]
            norm_bid,                                                    # [1]
            np.log1p(np.maximum(ask_vol, 0)),                            # [2]
            np.log1p(np.maximum(bid_vol, 0)),                            # [3]
            spread / (global_mid + 1e-8),                                # [4]
            ret1 * 1000,                                                 # [5]
            ret5 * 1000,                                                 # [6]
            ret10 * 1000,                                                # [7]
            vol_imbalance,                                               # [8]
            spread_chg / (global_mid + 1e-8),                            # [9]
            np.sign(ask_vol_chg) * np.log1p(np.abs(ask_vol_chg)),       # [10]
            np.sign(bid_vol_chg) * np.log1p(np.abs(bid_vol_chg)),       # [11]
            price_vol * 1000,                                            # [12]
            vol_vol,                                                     # [13]
            time_progress,                                               # [14] placeholder
            np.zeros(n),                                                 # [15] placeholder
            norm_mid,                                                    # [16]
            spread_frac,                                                 # [17]
            ask_pressure,                                                # [18]
            bid_pressure,                                                # [19]
            ret20 * 1000,                                                # [20]
            ofi / (total_vol + 1e-8),                                    # [21]
            ofi_ma5 / (total_vol + 1e-8),                                # [22]
            spread_pctl,                                                 # [23]
            depth_ratio,                                                 # [24]
            microprice,                                                  # [25]
            log_trade_vol,                                               # [26] trade volume (log)
            cum_vol_frac,                                                # [27] cumulative volume fraction
            trade_vol_ratio,                                             # [28] volume vs rolling avg
            cum_vol_frac - time_progress,                                # [29] vol progress minus time progress
        ]).astype(np.float32)

        return features

    def extract_orderbook_features(
        self, orderbook: np.ndarray, step: int, message: np.ndarray = None
    ) -> np.ndarray:
        """Extract feature vector for a single step (slow path).

        For bulk extraction, use _precompute_orderbook_features() instead.
        """
        cache_key = (id(orderbook), id(message))
        if not hasattr(self, '_cached_features') or self._cache_key != cache_key:
            self._cached_features = self._precompute_orderbook_features(orderbook, message)
            self._cache_key = cache_key
        step = max(0, min(step, len(orderbook) - 1))
        return self._cached_features[step].copy()
    
    def generate_from_orderbook(
        self,
        orderbook: np.ndarray,
        message: np.ndarray,
        strategy: str = "even",
        start_step: int = 0,
        window_size: int = None,
        total_trades: int = None,
        precomputed_features: np.ndarray = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate training feature/label arrays from a single orderbook window.

        Labels emulate a causal VWAP strategy: EXECUTE=1 when cumulative
        volume progress (estimated causally from observed data) indicates
        we should have completed more trades than we have so far.

        Returns:
            (features_array, labels_array) as numpy arrays instead of objects
        """
        n_trades = total_trades if total_trades is not None else self.total_trades
        horizon = window_size if window_size is not None else self.time_horizon
        total_steps = min(len(orderbook) - start_step, horizon)

        if total_steps < 10:
            return np.empty((0, self.N_FEATURES), dtype=np.float32), np.empty(0, dtype=np.int32)

        if precomputed_features is not None:
            feats = precomputed_features[start_step:start_step + total_steps].copy()
        else:
            feats = self._precompute_orderbook_features(orderbook, message)[start_step:start_step + total_steps].copy()

        # --- Deterministic VWAP labels ---
        # Use actual total volume over the window so labels reflect real
        # volume distribution.  The model learns to recognise orderbook
        # conditions that coincide with high-volume periods.
        msg_start = min(start_step, len(message))
        msg_end = min(start_step + total_steps, len(message))
        if message.ndim > 1 and message.shape[1] > 3:
            volumes = message[msg_start:msg_end, 3].copy()
        else:
            volumes = np.ones(msg_end - msg_start, dtype=np.float64)

        if len(volumes) < total_steps:
            volumes = np.pad(volumes, (0, total_steps - len(volumes)), constant_values=1.0)

        total_volume = np.sum(volumes)
        if total_volume <= 0:
            total_volume = 1.0

        labels = np.zeros(total_steps, dtype=np.int32)
        cumulative_volume = 0.0
        orders_done = 0

        # Recompute window-relative volume features so they match the labels
        window_cum_vol = np.cumsum(volumes[:total_steps])
        window_total_vol = window_cum_vol[-1] if window_cum_vol[-1] > 0 else 1.0
        window_cum_vol_frac = window_cum_vol / window_total_vol

        for i in range(total_steps):
            if orders_done >= n_trades:
                break

            cumulative_volume += volumes[i]

            # Deterministic VWAP: use known total volume
            volume_progress = cumulative_volume / total_volume
            ideal_trades = int(np.round(volume_progress * n_trades))

            if orders_done < ideal_trades:
                labels[i] = 1
                orders_done += 1

            time_prog = i / max(1, total_steps - 1)
            steps_remaining = total_steps - i
            orders_remaining = n_trades - orders_done
            feats[i, 14] = time_prog
            feats[i, 15] = orders_remaining / max(1, steps_remaining)
            feats[i, 27] = window_cum_vol_frac[i]
            feats[i, 29] = window_cum_vol_frac[i] - time_prog

        return feats, labels
    
    def generate_dataset(
        self,
        message_files: List[str],
        orderbook_files: List[str],
        strategies: List[str] = None,
        window_sizes: List[int] = None,
        trade_counts: List[int] = None,
        stride: int = None,
        subsample: int = 1,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate complete dataset from multiple LOBSTER files using sliding windows.
        
        Args:
            message_files: List of message file paths
            orderbook_files: List of orderbook file paths
            strategies: List of strategies to use
            window_sizes: Different time horizons for diversity
            trade_counts: Different total_trades values for diversity
            stride: Step between sliding windows (default: window_size // 2)
            subsample: Keep every Nth row from raw data (reduces memory)
            
        Returns:
            (features_array, labels_array)
        """
        if strategies is None:
            strategies = ["even"]
        if window_sizes is None:
            window_sizes = [50, 100, 200, 500]
        if trade_counts is None:
            trade_counts = [3, 5, 8, 10]
        
        all_features = []
        all_labels = []
        
        for msg_file, ob_file in zip(message_files, orderbook_files):
            if not os.path.exists(msg_file) or not os.path.exists(ob_file):
                if self.verbose:
                    print(f"Skipping missing files: {msg_file}, {ob_file}")
                continue
            
            try:
                orderbook = np.loadtxt(ob_file, delimiter=",")
                message = np.loadtxt(msg_file, delimiter=",")
                
                if orderbook.ndim == 1:
                    orderbook = orderbook.reshape(1, -1)
                if message.ndim == 1:
                    message = message.reshape(1, -1)

                if subsample > 1:
                    orderbook = orderbook[::subsample]
                    message = message[::subsample]
                
                if self.verbose:
                    print(f"Loaded {ob_file}: {orderbook.shape}"
                          + (f" (subsampled {subsample}x)" if subsample > 1 else ""))
                
                if self.verbose:
                    print("  Precomputing features (vectorized)...")
                precomputed = self._precompute_orderbook_features(orderbook, message)
                
                total_windows = 0
                for ws in window_sizes:
                    step_size = stride if stride is not None else max(1, ws // 2)
                    for tc in trade_counts:
                        for start in range(0, len(orderbook) - ws, step_size):
                            feats, labs = self.generate_from_orderbook(
                                orderbook, message, strategies[0],
                                start_step=start,
                                window_size=ws,
                                total_trades=tc,
                                precomputed_features=precomputed
                            )
                            if len(labs) > 0:
                                all_features.append(feats)
                                all_labels.append(labs)
                                total_windows += 1

                del precomputed, orderbook, message
                
                if self.verbose:
                    print(f"  Generated {total_windows} windows")
                
            except Exception as e:
                if self.verbose:
                    print(f"Error processing {msg_file}: {e}")
                    import traceback
                    traceback.print_exc()
                continue
        
        if len(all_features) == 0:
            raise ValueError(
                "No training examples generated. Check that LOBSTER data files exist "
                "and are in the correct format."
            )
        
        # Concatenate all arrays at once (much faster than per-example lists)
        features = np.concatenate(all_features, axis=0)
        labels = np.concatenate(all_labels, axis=0)
        
        # Replace any NaN/Inf with 0
        features = np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)
        
        if self.verbose:
            print(f"\n✓ Generated {len(labels)} total examples")
            print(f"  Features shape: {features.shape}")
            print(f"  Label distribution: HOLD={np.sum(labels==0)}, EXECUTE={np.sum(labels==1)}")
        
        return features, labels
    
    def save_dataset(self, features: np.ndarray, labels: np.ndarray, path: str):
        """Save dataset to disk."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        np.savez(path, features=features, labels=labels)
        if self.verbose:
            print(f"✓ Saved dataset to {path}")
    
    def load_dataset(self, path: str) -> Tuple[np.ndarray, np.ndarray]:
        """Load dataset from disk."""
        data = np.load(path)
        return data["features"], data["labels"]


if __name__ == "__main__":
    generator = JaxLOBDataGenerator(
        total_trades=5,
        order_size=100.0,
        time_horizon=100,
        verbose=True
    )
    
    # Use real LOBSTER data
    data_dir = os.path.join(os.path.dirname(__file__), "..", "Gemini_TWAP_VWAP", "dataset")
    data_dir = os.path.abspath(data_dir)
    
    msg_file = os.path.join(data_dir, "AMZN_2012-06-21_34200000_57600000_message_1.csv")
    ob_file = os.path.join(data_dir, "AMZN_2012-06-21_34200000_57600000_orderbook_1.csv")
    
    if os.path.exists(ob_file):
        print("Generating training data from LOBSTER orderbook...")
        features, labels = generator.generate_dataset(
            message_files=[msg_file],
            orderbook_files=[ob_file],
            window_sizes=[100],
            trade_counts=[5],
        )
        generator.save_dataset(features, labels, "data/training_data.npz")
        print("✓ Dataset ready for training")
    else:
        print(f"LOBSTER data not found at {data_dir}")
        print("Please provide orderbook/message CSV files.")

import numpy as np
from google import genai
from dotenv import load_dotenv
import os
import glob
from sklearn.preprocessing import StandardScaler

DATASET_DIR    = "dataset"

DIRECTION = "BUY"
TARGET_QTY = 5000            # total shares to execute
NUM_CHILD_ORDERS = 10
ORDER_SIZE       = TARGET_QTY // NUM_CHILD_ORDERS   # 100 shares per child

# Horizon: one hour starting at market open (9:30am = 34200s)
HORIZON_START_S  = 34_200.0   # 9:30am
HORIZON_END_S    = 37_800.0   # 10:30am
HORIZON_DURATION = HORIZON_END_S - HORIZON_START_S  # 3600 seconds

# Aggregate events into fixed-width time buckets
BUCKET_SIZE_S = 60.0                                         # 1-minute buckets
N_BUCKETS     = int(HORIZON_DURATION / BUCKET_SIZE_S)        # = 60

# Hold out the last N buckets of the horizon as the test set
HELD_OUT_BUCKETS = 10   # ~10 minutes

# Rolling history window fed to the DNN (in buckets)
LOOKBACK = 5

MODEL_NAME = "gemini-3-flash-preview"


# -----------------------
# Setup
# -----------------------
load_dotenv()
if not os.getenv("GEMINI_API_KEY"):
    raise RuntimeError("GEMINI_API_KEY missing in environment.")

client = genai.Client()


# ─────────────────────────────────────────────────────────────────
# 1.  Load & slice LOBSTER files
# ─────────────────────────────────────────────────────────────────
def find_lobster_pairs(data_dir: str) -> list[tuple[str, str]]:
    """Return [(msg_path, ob_path), ...] for every stock in data_dir."""
    msg_files = sorted(glob.glob(os.path.join(data_dir, "*message*.csv")))
    pairs = []
    for msg in msg_files:
        ob = msg.replace("message", "orderbook")
        if os.path.exists(ob):
            pairs.append((msg, ob))
    if not pairs:
        raise FileNotFoundError(
            f"No LOBSTER pairs found in '{data_dir}'. "
            "Files must match *message*.csv / *orderbook*.csv."
        )
    return pairs


def load_lobster(msg_path: str, ob_path: str) -> tuple[np.ndarray, np.ndarray]:
    message   = np.loadtxt(msg_path, delimiter=",")
    orderbook = np.loadtxt(ob_path,  delimiter=",")
    n = min(len(message), len(orderbook))
    return message[:n], orderbook[:n]


def slice_horizon(message: np.ndarray,
                  orderbook: np.ndarray,
                  start_s: float = HORIZON_START_S,
                  end_s:   float = HORIZON_END_S) -> tuple[np.ndarray, np.ndarray]:
    """Keep only events within [start_s, end_s)."""
    t    = message[:, 0]
    mask = (t >= start_s) & (t < end_s)
    return message[mask], orderbook[mask]


# ─────────────────────────────────────────────────────────────────
# 2.  Aggregate events into time buckets
# ─────────────────────────────────────────────────────────────────
def assign_buckets(message: np.ndarray,
                   start_s:   float = HORIZON_START_S,
                   bucket_s:  float = BUCKET_SIZE_S,
                   n_buckets: int   = N_BUCKETS) -> np.ndarray:
    """Return bucket index [0, n_buckets) for each event."""
    elapsed = message[:, 0] - start_s
    buckets = np.floor(elapsed / bucket_s).astype(int)
    return np.clip(buckets, 0, n_buckets - 1)


def aggregate_to_buckets(message: np.ndarray,
                         orderbook: np.ndarray) -> np.ndarray:
    """
    Collapse all events within each 1-minute bucket into one feature row.

    Per-bucket aggregates (7 features):
      0  vwap_price      – volume-weighted avg execution price (dollars)
      1  total_volume    – total shares traded (executions only)
      2  n_events        – total LOB events (activity proxy)
      3  close_mid       – mid-price at last event in bucket (dollars)
      4  close_spread    – bid-ask spread at last event (dollars)
      5  close_imbalance – (bid_sz - ask_sz) / (bid_sz + ask_sz) at close
      6  open_mid        – mid-price at first event in bucket (dollars)

    Prices in LOBSTER are stored as integers in units of $0.0001,
    e.g. 2238200 → $223.82. We convert to dollars here.

    Empty buckets are forward-filled from the previous bucket.
    """
    PRICE_SCALE = 1e-4
    buckets = assign_buckets(message)
    agg     = np.full((N_BUCKETS, 7), np.nan)

    for b in range(N_BUCKETS):
        idx = np.where(buckets == b)[0]
        if len(idx) == 0:
            continue

        msg_b = message[idx]
        ob_b  = orderbook[idx]

        # Execution events only (types 4 & 5) for volume and VWAP
        exec_mask   = np.isin(msg_b[:, 1], [4, 5])
        exec_prices = msg_b[exec_mask, 4] * PRICE_SCALE
        exec_sizes  = msg_b[exec_mask, 3]

        total_vol  = exec_sizes.sum() if exec_mask.any() else 0.0
        vwap_price = (float(np.dot(exec_prices, exec_sizes) / total_vol)
                      if total_vol > 0 else np.nan)

        # Orderbook snapshot at bucket close (last event)
        ask1     = float(ob_b[-1, 0]) * PRICE_SCALE
        ask_sz1  = float(ob_b[-1, 1])
        bid1     = float(ob_b[-1, 2]) * PRICE_SCALE
        bid_sz1  = float(ob_b[-1, 3])
        close_mid    = (ask1 + bid1) / 2.0
        close_spread = ask1 - bid1
        denom        = ask_sz1 + bid_sz1
        close_imbal  = (bid_sz1 - ask_sz1) / denom if denom > 0 else 0.0

        # Orderbook snapshot at bucket open (first event)
        open_mid = (float(ob_b[0, 0]) + float(ob_b[0, 2])) / 2.0 * PRICE_SCALE

        agg[b] = [vwap_price, total_vol, len(idx),
                  close_mid, close_spread, close_imbal, open_mid]

    # Forward-fill buckets with no events
    for b in range(1, N_BUCKETS):
        nan_cols = np.isnan(agg[b])
        if nan_cols.any():
            agg[b, nan_cols] = agg[b - 1, nan_cols]

    # Back-fill any leading NaNs (edge case at horizon start)
    for b in range(N_BUCKETS - 2, -1, -1):
        nan_cols = np.isnan(agg[b])
        if nan_cols.any():
            agg[b, nan_cols] = agg[b + 1, nan_cols]

    return agg.astype(np.float32)


# ─────────────────────────────────────────────────────────────────
# 3.  Feature engineering
# ─────────────────────────────────────────────────────────────────
def engineer_features(agg: np.ndarray,
                      lookback: int = LOOKBACK) -> np.ndarray:
    """
    Build the DNN input matrix from bucket-level aggregates.

    6 derived features per bucket:
      1. mid-price log-return     – stationary price signal
      2. relative spread          – spread / mid  (normalised liquidity)
      3. order-book imbalance     – buy/sell pressure ∈ [-1, 1]
      4. log(1 + exec volume)     – activity intensity
      5. log(1 + n_events)        – LOB activity intensity
      6. fraction of horizon      – time-pressure signal ∈ [0, 1]

    Each row stacks [t-lookback, …, t] giving the DNN a rolling
    window of market context → (lookback + 1) × 6 values per sample.

    Returns array of shape (N_BUCKETS, (lookback+1) * 6).
    """
    B = len(agg)

    close_mid = agg[:, 3]
    spread    = agg[:, 4]
    imbal     = agg[:, 5]
    volume    = agg[:, 1]
    n_events  = agg[:, 2]

    mid_ret       = np.zeros(B, dtype=np.float32)
    mid_ret[1:]   = np.diff(np.log(np.maximum(close_mid, 1e-8)))

    rel_spread = (spread / np.maximum(close_mid, 1e-8)).astype(np.float32)
    log_vol    = np.log1p(volume).astype(np.float32)
    log_nevt   = np.log1p(n_events).astype(np.float32)
    frac       = np.linspace(0.0, 1.0, B, dtype=np.float32)

    instant = np.stack([mid_ret, rel_spread, imbal,
                        log_vol, log_nevt, frac], axis=1)   # (B, 6)

    # Pad start so every bucket can look back LOOKBACK steps
    pad    = np.zeros((lookback, instant.shape[1]), dtype=np.float32)
    padded = np.vstack([pad, instant])                        # (B+lb, 6)

    rows = [padded[b : b + lookback + 1].ravel() for b in range(B)]
    return np.array(rows, dtype=np.float32)                   # (B, (lb+1)*6)


# ─────────────────────────────────────────────────────────────────
# 4.  Baseline agent labels (ground truth for cloning)
# ─────────────────────────────────────────────────────────────────
def twap_labels(n_buckets: int = N_BUCKETS,
                n_orders:  int = NUM_CHILD_ORDERS) -> np.ndarray:
    """
    Even TWAP: one child order at the end of each equal time block.

    Returns binary array shape (n_buckets,).
    1.0 = trade a full child order this bucket, 0.0 = wait.
    """
    block = n_buckets // n_orders
    y = np.zeros(n_buckets, dtype=np.float32)
    for i in range(n_orders):
        step = min((i + 1) * block - 1, n_buckets - 1)
        y[step] = 1.0
    return y


def vwap_labels(agg: np.ndarray,
                n_orders: int = NUM_CHILD_ORDERS) -> np.ndarray:
    """
    Binary VWAP: trade in the n_orders highest-volume buckets (1.0),
    wait in all others (0.0).

    This mirrors the TWAP label structure — the DNN learns a yes/no
    trade decision per bucket — but the positive buckets are chosen
    by volume rank rather than equal time spacing.

    Ties in volume are broken by bucket index (earlier bucket wins).
    Falls back to twap_labels() if there is no volume data.
    """
    volume = agg[:, 1]
    if volume.sum() == 0:
        return twap_labels()   # graceful fallback

    # Rank buckets by volume descending; pick top n_orders
    top_buckets = np.argsort(volume)[::-1][:n_orders]
    y = np.zeros(len(volume), dtype=np.float32)
    y[top_buckets] = 1.0
    return y


# ─────────────────────────────────────────────────────────────────
# 5.  Build train / test dataset
# ─────────────────────────────────────────────────────────────────
def build_dataset(task: str = "twap",
                  data_dir: str = DATASET_DIR) -> dict:
    """
    Full pipeline: load → slice to 1-hour horizon → aggregate into
    1-minute buckets → engineer features → compute baseline labels
    → train/test split → standardise features.

    Train : buckets 0 … (N_BUCKETS - HELD_OUT_BUCKETS - 1)
    Test  : buckets (N_BUCKETS - HELD_OUT_BUCKETS) … N_BUCKETS-1

    Parameters
    ----------
    task     : "twap" or "vwap"
    data_dir : directory containing LOBSTER CSV pairs

    Returns
    -------
    dict with keys:
        X_train, y_train  – scaled features and labels for training
        X_test,  y_test   – scaled features and labels for evaluation
        agg               – raw bucket aggregates (N_BUCKETS, 7)
        scaler            – fitted StandardScaler (apply to new data)
        meta              – config snapshot for reproducibility
    """
    assert task in ("twap", "vwap"), "task must be 'twap' or 'vwap'"

    pairs = find_lobster_pairs(data_dir)
    print(f"Found {len(pairs)} stock file(s).")

    all_X, all_y = [], []
    last_agg = None  # keep for inspection

    for msg_path, ob_path in pairs:
        print(f"  Processing {os.path.basename(msg_path)} ...")
        message, orderbook = load_lobster(msg_path, ob_path)
        message, orderbook = slice_horizon(message, orderbook)
        print(f"    Events in 1-hr horizon: {len(message):,}")

        agg      = aggregate_to_buckets(message, orderbook)
        X        = engineer_features(agg)
        y        = twap_labels() if task == "twap" else vwap_labels(agg)

        all_X.append(X)
        all_y.append(y)
        last_agg = agg

    X_all = np.vstack(all_X)
    y_all = np.concatenate(all_y)

    # Build train/test masks over the concatenated multi-stock array
    n_stocks   = len(pairs)
    train_mask = np.zeros(len(X_all), dtype=bool)
    test_mask  = np.zeros(len(X_all), dtype=bool)

    for s in range(n_stocks):
        start = s * N_BUCKETS
        end   = start + N_BUCKETS
        train_mask[start : end - HELD_OUT_BUCKETS] = True
        test_mask[end - HELD_OUT_BUCKETS : end]    = True

    # Fit scaler on training data only, transform both splits
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_all[train_mask]).astype(np.float32)
    X_test  = scaler.transform(X_all[test_mask]).astype(np.float32)
    y_train = y_all[train_mask]
    y_test  = y_all[test_mask]

    # ── Summary ──────────────────────────────────────────────────
    print(f"\nDataset ready ({task.upper()}):")
    print(f"  X_train : {X_train.shape}   y_train : {y_train.shape}")
    print(f"  X_test  : {X_test.shape}    y_test  : {y_test.shape}")
    print(f"  n_features = {X_train.shape[1]}  "
          f"({LOOKBACK + 1} buckets × 6 features)")

    # ── X_train head ─────────────────────────────────────────────
    feature_names = ["mid_ret", "rel_sprd", "imbal", "log_vol", "log_nevt", "frac"]
    col_header = " ".join(f"{n:>9}" for n in feature_names)

    print(f"\n  --- X_train (scaled) — first 5 rows, current-bucket features only ---")
    print(f"  {'bucket':>6}  {col_header}")
    for i in range(min(5, len(X_train))):
        current = X_train[i, -6:]   # last 6 values = current bucket
        vals = " ".join(f"{v:>9.3f}" for v in current)
        print(f"  {i:>6}  {vals}")

    # ── y_train head ─────────────────────────────────────────────
    print(f"\n  --- y_train — first 20 labels ---")
    print(f"  {'bucket':>6}  {'label':>7}  {'time':>12}")
    for i in range(min(20, len(y_train))):
        mins = i
        marker = "  ← TRADE" if y_train[i] == 1.0 else ""
        print(f"  {i:>6}  {y_train[i]:>7.3f}  "
              f"9:{30 + i:02d}")

    # ── label summary ────────────────────────────────────────────
    print(f"\n  --- Label summary (train) ---")
    if task == "twap":
        n_pos = int((y_train == 1.0).sum())
        n_neg = int((y_train == 0.0).sum())
        print(f"  trade buckets (1.0) : {n_pos}")
        print(f"  wait  buckets (0.0) : {n_neg}")
        print(f"  pos_weight for BCEWithLogitsLoss: {n_neg / max(n_pos, 1):.1f}")
    else:
        print(f"  min  : {y_train.min():.4f}")
        print(f"  max  : {y_train.max():.4f}")
        y_test_sum = y_all[test_mask].sum()
        print(f"  sum  : {y_train.sum():.3f}  "
              f"(test holds remaining {y_test_sum:.3f}, total = {y_all.sum():.3f})")

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_test":  X_test,
        "y_test":  y_test,
        "agg":     last_agg,
        "scaler":  scaler,
        "meta": {
            "task":             task,
            "horizon_start_s":  HORIZON_START_S,
            "horizon_end_s":    HORIZON_END_S,
            "bucket_size_s":    BUCKET_SIZE_S,
            "n_buckets":        N_BUCKETS,
            "held_out_buckets": HELD_OUT_BUCKETS,
            "lookback":         LOOKBACK,
            "target_qty":       TARGET_QTY,
            "n_child_orders":   NUM_CHILD_ORDERS,
        },
    }


# ─────────────────────────────────────────────────────────────────
# Sanity check
# ─────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else DATASET_DIR

    for task in ("twap", "vwap"):
        print(f"\n{'='*55}")
        print(f"  Building {task.upper()} dataset  (data_dir={data_dir})")
        print(f"{'='*55}")
        ds = build_dataset(task=task, data_dir=data_dir)

        y_tr = ds["y_train"]
        print(f"  Label stats — min:{y_tr.min():.3f}  max:{y_tr.max():.3f}"
              f"  sum:{y_tr.sum():.2f}")
"""
VWAP Behavior Cloning – DNN (TensorFlow/Keras)
===============================================
Trains a DNN to mimic the VWAP baseline agent via supervised learning.

The VWAP agent trades in the N highest-volume buckets across the day.
Unlike TWAP (which only needs timing features), VWAP requires the model
to learn from market microstructure signals — volume, spread, imbalance,
price returns — to identify which buckets are likely to be high-volume.

The model takes 48 market features (6 lookback buckets × 8 features)
and outputs a single sigmoid value representing the probability of
placing a child order in the current bucket.

Key difference from TWAP:
  - All 8 features used (market features ARE informative for VWAP)
  - Larger hidden layers [256, 128] — harder task, more signal to learn
  - Labels are volume-rank based, not time-based
  - Expected to generalise better than TWAP since market features
    carry genuine signal about future volume

Usage:
    python train_vwap.py
    python train_vwap.py --data_dir path/to/dataset --epochs 100
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from data_pipeline import (
    build_dataset, NUM_CHILD_ORDERS, HELD_OUT_BUCKETS,
    N_BUCKETS, BUCKET_SIZE_S, HORIZON_START_S
)


# ─────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────
EPOCHS     = 100          # more epochs — VWAP is a harder task
BATCH_SIZE = 32
LR         = 1e-3
HIDDEN     = [256, 128]   # wider than TWAP — 8 features vs 3
DROPOUT    = 0.3
SEED       = 42


# ─────────────────────────────────────────────────────────────────
# 1.  Model
# ─────────────────────────────────────────────────────────────────
def build_model(input_dim: int,
                hidden_sizes: list[int] = HIDDEN,
                dropout: float = DROPOUT,
                lr: float = LR,
                pos_weight: float = 1.0) -> keras.Model:
    """
    Fully-connected DNN for VWAP trade classification.

    Architecture mirrors the TWAP DNN but with wider layers to
    accommodate the richer 8-feature input space.
    """
    inputs = keras.Input(shape=(input_dim,), name="market_features")
    x = inputs

    for i, units in enumerate(hidden_sizes):
        x = layers.Dense(units, name=f"hidden_{i+1}")(x)
        x = layers.BatchNormalization(name=f"bn_{i+1}")(x)
        x = layers.Activation("relu", name=f"relu_{i+1}")(x)
        x = layers.Dropout(dropout, name=f"dropout_{i+1}")(x)

    output = layers.Dense(1, activation="sigmoid", name="trade_prob")(x)
    model  = keras.Model(inputs=inputs, outputs=output, name="vwap_dnn")

    def weighted_bce(y_true, y_pred):
        bce    = keras.losses.binary_crossentropy(y_true, y_pred)
        weight = y_true * pos_weight + (1.0 - y_true)
        return tf.reduce_mean(bce * weight)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss=weighted_bce,
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy",  threshold=0.5),
            keras.metrics.Precision(name="precision", thresholds=0.5),
            keras.metrics.Recall(name="recall",    thresholds=0.5),
        ]
    )
    return model


# ─────────────────────────────────────────────────────────────────
# 2.  Training
# ─────────────────────────────────────────────────────────────────
def train(model: keras.Model,
          X_train: np.ndarray,
          y_train: np.ndarray,
          epochs: int = EPOCHS,
          batch_size: int = BATCH_SIZE) -> keras.callbacks.History:

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=15,
            restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=7, min_lr=1e-5, verbose=1
        ),
    ]

    return model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,
        callbacks=callbacks,
        verbose=1,
    )


# ─────────────────────────────────────────────────────────────────
# 3.  Threshold selection & evaluation
# ─────────────────────────────────────────────────────────────────
def find_best_threshold(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Scan thresholds 0.05–0.95 and return the one maximising F1."""
    best_thresh, best_f1 = 0.5, 0.0
    for t in np.arange(0.05, 0.95, 0.01):
        preds = (probs >= t).astype(float)
        tp = int(((preds == 1) & (y_true == 1)).sum())
        fp = int(((preds == 1) & (y_true == 0)).sum())
        fn = int(((preds == 0) & (y_true == 1)).sum())
        prec = tp / max(tp + fp, 1)
        rec  = tp / max(tp + fn, 1)
        f1   = 2 * prec * rec / max(prec + rec, 1e-8)
        if f1 > best_f1:
            best_f1, best_thresh = f1, t
    return round(best_thresh, 2)


def evaluate(model: keras.Model,
             X_train: np.ndarray, y_train: np.ndarray,
             X_test:  np.ndarray, y_test:  np.ndarray,
             agg_test: np.ndarray = None,
             threshold: float = None):
    """
    Evaluate on train and held-out test sets.
    Prints per-bucket predictions. If agg_test is provided,
    also prints the volume rank of each test bucket for interpretability.
    """

    def _report(X, y, split_name, thresh, agg=None):
        probs  = model.predict(X, verbose=0).flatten()
        preds  = (probs >= thresh).astype(float)

        tp = int(((preds == 1) & (y == 1)).sum())
        fp = int(((preds == 1) & (y == 0)).sum())
        fn = int(((preds == 0) & (y == 1)).sum())
        tn = int(((preds == 0) & (y == 0)).sum())

        precision = tp / max(tp + fp, 1)
        recall    = tp / max(tp + fn, 1)
        f1        = 2 * precision * recall / max(precision + recall, 1e-8)

        print(f"\n{'─'*50}")
        print(f"  {split_name} evaluation")
        print(f"{'─'*50}")
        print(f"  Buckets    : {len(y)}")
        print(f"  True trades: {int(y.sum())}   Predicted trades: {int(preds.sum())}")
        print(f"  TP={tp}  FP={fp}  FN={fn}  TN={tn}")
        print(f"  Precision  : {precision:.3f}")
        print(f"  Recall     : {recall:.3f}")
        print(f"  F1         : {f1:.3f}")

        # Per-bucket table — include volume rank if agg provided
        if agg is not None:
            vol = agg[:, 1]
            ranks = np.argsort(np.argsort(vol)[::-1]) + 1  # 1 = highest vol
            print(f"\n  {'bucket':>6}  {'prob':>6}  {'pred':>5}  {'truth':>6}  {'vol_rank':>9}  {'':>15}")
            for i, (prob, pred, truth) in enumerate(zip(probs, preds, y)):
                status = ""
                if   pred == 1 and truth == 1: status = "✓ correct trade"
                elif pred == 1 and truth == 0: status = "✗ false alarm"
                elif pred == 0 and truth == 1: status = "✗ missed trade"
                print(f"  {i:>6}  {prob:>6.3f}  {int(pred):>5}  {int(truth):>6}  {ranks[i]:>9}  {status}")
        else:
            print(f"\n  {'bucket':>6}  {'prob':>6}  {'pred':>5}  {'truth':>6}  {'':>15}")
            for i, (prob, pred, truth) in enumerate(zip(probs, preds, y)):
                status = ""
                if   pred == 1 and truth == 1: status = "✓ correct trade"
                elif pred == 1 and truth == 0: status = "✗ false alarm"
                elif pred == 0 and truth == 1: status = "✗ missed trade"
                print(f"  {i:>6}  {prob:>6.3f}  {int(pred):>5}  {int(truth):>6}  {status}")

        return probs, preds

    train_probs_raw = model.predict(X_train, verbose=0).flatten()
    if threshold is None:
        threshold = find_best_threshold(train_probs_raw, y_train)
        print(f"\n  Auto-selected threshold: {threshold:.2f} (maximises train F1)")

    print("\n" + "="*50)
    print("  MODEL EVALUATION  (VWAP)")
    print("="*50)

    train_probs, _ = _report(X_train, y_train, "TRAIN SET", threshold)
    test_probs,  _ = _report(X_test,  y_test,  "TEST SET (held-out)",
                              threshold, agg=agg_test)

    return train_probs, test_probs


# ─────────────────────────────────────────────────────────────────
# 4.  Plots
# ─────────────────────────────────────────────────────────────────
def plot_training(history: keras.callbacks.History,
                  train_probs: np.ndarray, y_train: np.ndarray,
                  test_probs:  np.ndarray, y_test:  np.ndarray,
                  agg: np.ndarray = None,
                  save_path: str = "vwap_training.png"):
    """
    2×2 plot:
      Top-left  : loss curves
      Top-right : accuracy curves
      Bottom-left : train predicted probabilities vs true VWAP trades
      Bottom-right: test predicted probabilities vs true VWAP trades
                    with volume overlay (if agg provided)
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("VWAP DNN – Behavior Cloning", fontsize=14, fontweight="bold")

    # Loss
    ax = axes[0, 0]
    ax.plot(history.history["loss"],     label="Train loss")
    ax.plot(history.history["val_loss"], label="Val loss", linestyle="--")
    ax.set_title("Loss")
    ax.set_xlabel("Epoch")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Accuracy
    ax = axes[0, 1]
    ax.plot(history.history["accuracy"],     label="Train accuracy")
    ax.plot(history.history["val_accuracy"], label="Val accuracy", linestyle="--")
    ax.set_title("Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Train predictions
    ax = axes[1, 0]
    buckets = np.arange(len(y_train))
    ax.bar(buckets, train_probs, color="steelblue", alpha=0.6, label="P(trade)")
    trade_idx = np.where(y_train == 1)[0]
    ax.vlines(trade_idx, 0, 1, color="red", linewidth=1.5,
              linestyle="--", label="True VWAP trade")
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1, label="Threshold=0.5")
    ax.set_title("Train set – trade probabilities")
    ax.set_xlabel("Bucket")
    ax.set_ylabel("P(trade)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Test predictions — overlay normalised volume if available
    ax = axes[1, 1]
    buckets = np.arange(len(y_test))
    ax.bar(buckets, test_probs, color="darkorange", alpha=0.6, label="P(trade)")

    if agg is not None:
        # Show volume of the test window as a secondary axis
        test_vol = agg[-len(y_test):, 1]
        ax2 = ax.twinx()
        ax2.fill_between(buckets, test_vol, alpha=0.15, color="green", label="Volume")
        ax2.set_ylabel("Volume (shares)", color="green", fontsize=8)
        ax2.tick_params(axis="y", labelcolor="green", labelsize=7)

    trade_idx = np.where(y_test == 1)[0]
    ax.vlines(trade_idx, 0, 1, color="red", linewidth=1.5,
              linestyle="--", label="True VWAP trade")
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1, label="Threshold=0.5")
    ax.set_title("Test set – trade probabilities (+ volume)")
    ax.set_xlabel("Bucket")
    ax.set_ylabel("P(trade)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"\n  Plot saved to: {save_path}")
    plt.show()


# ─────────────────────────────────────────────────────────────────
# 5.  Main
# ─────────────────────────────────────────────────────────────────
def main(data_dir: str = "dataset", epochs: int = EPOCHS):
    tf.random.set_seed(SEED)
    np.random.seed(SEED)

    # ── Load data ─────────────────────────────────────────────────
    print("Loading VWAP dataset...")
    ds = build_dataset(task="vwap", data_dir=data_dir)
    X_train, y_train = ds["X_train"], ds["y_train"]
    X_test,  y_test  = ds["X_test"],  ds["y_test"]
    agg              = ds["agg"]          # raw aggregates for volume plot

    # With a random split, test buckets are not contiguous in agg,
    # so we can't slice agg to match. Pass None to disable vol_rank column.
    agg_test = None

    input_dim  = X_train.shape[1]
    n_pos      = int(y_train.sum())
    n_neg      = int((y_train == 0).sum())
    pos_weight = n_neg / max(n_pos, 1)

    print(f"\n  pos_weight (imbalance correction): {pos_weight:.1f}")

    # ── Feature correlation with VWAP labels ──────────────────────
    # Unlike TWAP, we expect market features to correlate with labels.
    # Print a quick sanity check before training.
    feature_names = ["mid_ret", "rel_sprd", "imbal", "log_vol",
                     "log_nevt", "frac", "time_rem", "rem_ord"]
    n_feats = len(feature_names)
    current_feats = X_train[:, -n_feats:]   # last bucket's features only

    print(f"\n  --- Feature correlation with VWAP labels (train) ---")
    print(f"  {'feature':>10}  {'trade_mean':>11}  {'wait_mean':>10}  {'diff':>8}")
    trade_mask = y_train == 1
    wait_mask  = y_train == 0
    for j, name in enumerate(feature_names):
        t_mean = float(current_feats[trade_mask,  j].mean())
        w_mean = float(current_feats[wait_mask, j].mean())
        print(f"  {name:>10}  {t_mean:>11.3f}  {w_mean:>10.3f}  {abs(t_mean - w_mean):>8.3f}")

    # ── Build & summarise model ───────────────────────────────────
    print(f"\nBuilding model (input_dim={input_dim})...")
    model = build_model(input_dim=input_dim, pos_weight=pos_weight)
    model.summary()

    # ── Train ─────────────────────────────────────────────────────
    print("\nTraining...")
    history = train(model, X_train, y_train, epochs=epochs)

    # ── Evaluate ──────────────────────────────────────────────────
    train_probs, test_probs = evaluate(
        model, X_train, y_train, X_test, y_test,
        agg_test=agg_test
    )

    # ── Plot ──────────────────────────────────────────────────────
    plot_training(history, train_probs, y_train,
                  test_probs, y_test, agg=agg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="dataset")
    parser.add_argument("--epochs",   default=EPOCHS, type=int)
    args = parser.parse_args()

    main(data_dir=args.data_dir, epochs=args.epochs)
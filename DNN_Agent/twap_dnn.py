"""
TWAP Behavior Cloning – DNN (TensorFlow/Keras)
===============================================
Trains a DNN to mimic the TWAP baseline agent via supervised learning.

The model takes 48 market features (6 lookback buckets × 8 features)
and outputs a single sigmoid value representing the probability of
placing a child order in the current bucket.

Usage:
    python train_twap.py
    python train_twap.py --data_dir path/to/dataset --epochs 100
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Import our data pipeline (must be in the same directory or on PYTHONPATH)
from data_pipeline import build_dataset, NUM_CHILD_ORDERS, HELD_OUT_BUCKETS


# ─────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────
EPOCHS      = 50
BATCH_SIZE  = 16        # small — we only have 50 training samples
LR          = 1e-3
HIDDEN      = [128, 64] # neurons per hidden layer (baseline 2-layer DNN)
DROPOUT     = 0.3       # dropout rate for regularisation
SEED        = 42


# ─────────────────────────────────────────────────────────────────
# 1.  Model definition
# ─────────────────────────────────────────────────────────────────
def build_model(input_dim: int,
                hidden_sizes: list[int] = HIDDEN,
                dropout: float = DROPOUT,
                lr: float = LR,
                pos_weight: float = 1.0) -> keras.Model:
    """
    Simple fully-connected DNN with:
      - BatchNorm after each hidden layer for training stability
      - Dropout for regularisation (important given small dataset)
      - Sigmoid output → probability of trading this bucket
      - Weighted binary cross-entropy to handle class imbalance

    Parameters
    ----------
    input_dim   : number of input features (48)
    hidden_sizes: list of hidden layer widths
    dropout     : dropout rate applied after each hidden layer
    lr          : learning rate for Adam
    pos_weight  : weight applied to positive (trade) class in loss.
                  Pass n_negatives / n_positives to correct imbalance.
    """
    inputs = keras.Input(shape=(input_dim,), name="market_features")
    x = inputs

    for i, units in enumerate(hidden_sizes):
        x = layers.Dense(units, name=f"hidden_{i+1}")(x)
        x = layers.BatchNormalization(name=f"bn_{i+1}")(x)
        x = layers.Activation("relu", name=f"relu_{i+1}")(x)
        x = layers.Dropout(dropout, name=f"dropout_{i+1}")(x)

    output = layers.Dense(1, activation="sigmoid", name="trade_prob")(x)

    model = keras.Model(inputs=inputs, outputs=output, name="twap_dnn")

    # Weighted binary cross-entropy to handle the ~5:1 class imbalance
    def weighted_bce(y_true, y_pred):
        bce = keras.losses.binary_crossentropy(y_true, y_pred)
        weight = y_true * pos_weight + (1.0 - y_true)
        return tf.reduce_mean(bce * weight)

    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=lr),
        loss=weighted_bce,
        metrics=[
            keras.metrics.BinaryAccuracy(name="accuracy", threshold=0.5),
            keras.metrics.Precision(name="precision", thresholds=0.5),
            keras.metrics.Recall(name="recall", thresholds=0.5),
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
        # Stop early if val_loss stops improving
        keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=10,
            restore_best_weights=True, verbose=1
        ),
        # Reduce LR on plateau
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5,
            patience=5, min_lr=1e-5, verbose=1
        ),
    ]

    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,   # 20% of train used for val during training
        callbacks=callbacks,
        verbose=1,
    )

    return history


# ─────────────────────────────────────────────────────────────────
# 3.  Evaluation
# ─────────────────────────────────────────────────────────────────
def find_best_threshold(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Scan thresholds and return the one with the best F1 on the given split."""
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
             threshold: float = None):
    """
    Evaluate the trained model on both train and held-out test sets.
    If threshold is None, it is automatically chosen to maximise F1 on train.
    Prints per-bucket predictions alongside ground truth labels.
    """

    def _report(X, y, split_name, thresh):
        probs   = model.predict(X, verbose=0).flatten()
        preds   = (probs >= thresh).astype(float)
        n_trade_pred = int(preds.sum())
        n_trade_true = int(y.sum())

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
        print(f"  True trades: {n_trade_true}   Predicted trades: {n_trade_pred}")
        print(f"  TP={tp}  FP={fp}  FN={fn}  TN={tn}")
        print(f"  Precision  : {precision:.3f}")
        print(f"  Recall     : {recall:.3f}")
        print(f"  F1         : {f1:.3f}")
        print(f"\n  Bucket-level predictions (prob | pred | truth):")
        print(f"  {'bucket':>6}  {'prob':>6}  {'pred':>5}  {'truth':>6}  {'':>10}")
        for i, (prob, pred, truth) in enumerate(zip(probs, preds, y)):
            status = ""
            if pred == 1 and truth == 1: status = "✓ correct trade"
            elif pred == 1 and truth == 0: status = "✗ false alarm"
            elif pred == 0 and truth == 1: status = "✗ missed trade"
            print(f"  {i:>6}  {prob:>6.3f}  {int(pred):>5}  {int(truth):>6}  {status}")

        return probs, preds

    # Auto-select threshold from train probabilities if not provided
    train_probs_raw = model.predict(X_train, verbose=0).flatten()
    if threshold is None:
        threshold = find_best_threshold(train_probs_raw, y_train)
        print(f"\n  Auto-selected threshold: {threshold:.2f} (maximises train F1)")

    print("\n" + "="*50)
    print("  MODEL EVALUATION")
    print("="*50)
    train_probs, train_preds = _report(X_train, y_train, "TRAIN SET", threshold)
    test_probs,  test_preds  = _report(X_test,  y_test,  "TEST SET (held-out)", threshold)

    return train_probs, test_probs


# ─────────────────────────────────────────────────────────────────
# 4.  Plots
# ─────────────────────────────────────────────────────────────────
def plot_training(history: keras.callbacks.History,
                  train_probs: np.ndarray, y_train: np.ndarray,
                  test_probs:  np.ndarray, y_test:  np.ndarray,
                  save_path: str = "twap_training.png"):
    """
    2×2 plot:
      Top-left  : training & validation loss curves
      Top-right : training & validation accuracy curves
      Bottom-left : predicted trade probabilities on train set
      Bottom-right: predicted trade probabilities on test set
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("TWAP DNN – Behavior Cloning", fontsize=14, fontweight="bold")

    # ── Loss ─────────────────────────────────────────────────────
    ax = axes[0, 0]
    ax.plot(history.history["loss"],     label="Train loss")
    ax.plot(history.history["val_loss"], label="Val loss", linestyle="--")
    ax.set_title("Loss")
    ax.set_xlabel("Epoch")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── Accuracy ─────────────────────────────────────────────────
    ax = axes[0, 1]
    ax.plot(history.history["accuracy"],     label="Train accuracy")
    ax.plot(history.history["val_accuracy"], label="Val accuracy", linestyle="--")
    ax.set_title("Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylim(0, 1)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── Train predictions ─────────────────────────────────────────
    ax = axes[1, 0]
    buckets = np.arange(len(y_train))
    ax.bar(buckets, train_probs, color="steelblue", alpha=0.6, label="Predicted prob")
    trade_buckets = np.where(y_train == 1)[0]
    ax.vlines(trade_buckets, 0, 1, color="red", linewidth=2,
              linestyle="--", label="True trade")
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1, label="Threshold")
    ax.set_title("Train set – trade probabilities")
    ax.set_xlabel("Bucket")
    ax.set_ylabel("P(trade)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # ── Test predictions ──────────────────────────────────────────
    ax = axes[1, 1]
    buckets = np.arange(len(y_test))
    ax.bar(buckets, test_probs, color="darkorange", alpha=0.6, label="Predicted prob")
    trade_buckets = np.where(y_test == 1)[0]
    ax.vlines(trade_buckets, 0, 1, color="red", linewidth=2,
              linestyle="--", label="True trade")
    ax.axhline(0.5, color="gray", linestyle=":", linewidth=1, label="Threshold")
    ax.set_title("Test set (held-out) – trade probabilities")
    ax.set_xlabel("Bucket")
    ax.set_ylabel("P(trade)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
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
    print("Loading TWAP dataset...")
    ds = build_dataset(task="twap", data_dir=data_dir, twap_only=True)
    X_train, y_train = ds["X_train"], ds["y_train"]
    X_test,  y_test  = ds["X_test"],  ds["y_test"]

    input_dim = X_train.shape[1]
    n_pos     = int(y_train.sum())
    n_neg     = int((y_train == 0).sum())
    pos_weight = n_neg / max(n_pos, 1)
    print(f"\n  pos_weight (imbalance correction): {pos_weight:.1f}")

    # ── Build model ───────────────────────────────────────────────
    print(f"\nBuilding model (input_dim={input_dim})...")
    model = build_model(input_dim=input_dim, pos_weight=pos_weight)
    model.summary()

    # ── Train ─────────────────────────────────────────────────────
    print("\nTraining...")
    history = train(model, X_train, y_train, epochs=epochs)

    # ── Evaluate ──────────────────────────────────────────────────
    train_probs, test_probs = evaluate(
        model, X_train, y_train, X_test, y_test
        # threshold auto-selected from train set
    )

    # ── Plot ──────────────────────────────────────────────────────
    plot_training(history, train_probs, y_train, test_probs, y_test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="dataset")
    parser.add_argument("--epochs",   default=EPOCHS, type=int)
    args = parser.parse_args()

    main(data_dir=args.data_dir, epochs=args.epochs)
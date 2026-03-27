"""
Complete training pipeline: data generation → training → evaluation
"""

import os
import sys
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, average_precision_score
import jax.random as random

from dnn_data_generator import JaxLOBDataGenerator
from dnn_model import DNNTrainer


def find_best_threshold(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    min_precision: float = 0.90
) -> dict:
    """Find best probability threshold on validation set."""
    thresholds = np.arange(0.05, 0.951, 0.05)
    best = {
        "threshold": 0.50,
        "f1": -1.0,
        "precision": 0.0,
        "recall": 0.0,
    }
    best_meeting_precision = None

    for t in thresholds:
        y_pred = (y_proba >= t).astype(np.int32)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec = recall_score(y_true, y_pred, zero_division=0)
        f1 = f1_score(y_true, y_pred, zero_division=0)

        if f1 > best["f1"]:
            best = {"threshold": float(t), "f1": float(f1), "precision": float(prec), "recall": float(rec)}

        if prec >= min_precision:
            if best_meeting_precision is None or rec > best_meeting_precision["recall"]:
                best_meeting_precision = {
                    "threshold": float(t), "f1": float(f1), "precision": float(prec), "recall": float(rec)
                }

    return {
        "best_f1": best,
        "best_min_precision": best_meeting_precision,
        "min_precision_target": min_precision,
    }


def print_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray = None,
    set_name: str = "Test"
):
    """Print classification metrics."""
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred)
    
    print(f"\n{'='*50}")
    print(f"{set_name} Set Metrics")
    print(f"{'='*50}")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall:    {rec:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    if y_proba is not None:
        pr_auc = average_precision_score(y_true, y_proba)
        print(f"PR-AUC:    {pr_auc:.4f}")
    print(f"\nConfusion Matrix:")
    print(f"  [TN={cm[0,0]:4d}  FP={cm[0,1]:4d}]  (HOLD predictions)")
    print(f"  [FN={cm[1,0]:4d}  TP={cm[1,1]:4d}]  (EXECUTE predictions)")


def discover_lobster_pairs(directory: str) -> tuple:
    """Find matching orderbook/message CSV pairs in a directory.

    Returns:
        (msg_files, ob_files) sorted by filename.
    """
    if not os.path.isdir(directory):
        return [], []

    ob_files = {}
    msg_files = {}
    for f in sorted(os.listdir(directory)):
        if not f.endswith(".csv"):
            continue
        full = os.path.join(directory, f)
        # Extract a date key: e.g. "AAPL_2019-01-30_34200000_57600000"
        base = f.rsplit("_orderbook_", 1)[0] if "_orderbook_" in f else f.rsplit("_message_", 1)[0]
        if "_orderbook_" in f:
            ob_files[base] = full
        elif "_message_" in f:
            msg_files[base] = full

    common_keys = sorted(set(ob_files) & set(msg_files))
    return [msg_files[k] for k in common_keys], [ob_files[k] for k in common_keys]


def discover_data_root(data_root: str = "data/rawLOBSTER"):
    """Walk data/rawLOBSTER/{ticker}/{split}/ to find train and eval dirs.

    Expected layout:
        data/rawLOBSTER/
          AAPL/
            aapl_train/        ← train split
            aapl_eval_holdout/ ← test / holdout split

    Returns:
        dict mapping split name → (msg_files, ob_files)
    """
    data_root = os.path.abspath(data_root)
    splits = {}

    if not os.path.isdir(data_root):
        return splits

    for ticker in sorted(os.listdir(data_root)):
        ticker_dir = os.path.join(data_root, ticker)
        if not os.path.isdir(ticker_dir) or ticker.startswith("."):
            continue
        for split_dir_name in sorted(os.listdir(ticker_dir)):
            split_path = os.path.join(ticker_dir, split_dir_name)
            if not os.path.isdir(split_path) or split_dir_name.startswith("."):
                continue
            msgs, obs = discover_lobster_pairs(split_path)
            if msgs:
                splits[split_dir_name] = (msgs, obs)

    return splits


def main():
    """Run complete training pipeline using data/rawLOBSTER splits."""
    print("\n" + "=" * 60)
    print("JAXLOB DNN VWAP DECISION TRAINING PIPELINE")
    print("=" * 60)

    # ── Step 1: Discover data ────────────────────────────────
    splits = discover_data_root("data/rawLOBSTER")

    if not splits:
        print("ERROR: No LOBSTER data found under data/rawLOBSTER/")
        print("Expected layout: data/rawLOBSTER/{TICKER}/{split_name}/")
        sys.exit(1)

    # Identify train vs eval dirs by naming convention
    train_key = None
    eval_key = None
    for key in splits:
        lower = key.lower()
        if "train" in lower:
            train_key = key
        elif "eval" in lower or "holdout" in lower or "test" in lower:
            eval_key = key

    if train_key is None:
        print("ERROR: No *train* directory found under data/rawLOBSTER/")
        sys.exit(1)

    train_msgs, train_obs = splits[train_key]
    eval_msgs, eval_obs = splits[eval_key] if eval_key else ([], [])

    print(f"\nTrain split  ({train_key}): {len(train_obs)} day(s)")
    for f in train_obs:
        print(f"  {os.path.basename(f)}")
    if eval_key:
        print(f"Eval split   ({eval_key}): {len(eval_obs)} day(s)")
        for f in eval_obs:
            print(f"  {os.path.basename(f)}")
    else:
        print("No eval/holdout split found — will use last 15% of train for testing")

    # ── Step 2: Generate (or load cached) features ─────────────
    os.makedirs("data", exist_ok=True)
    train_cache = os.path.join("data", "train_features.npz")
    eval_cache = os.path.join("data", "eval_features.npz")
    regen = "--regenerate" in sys.argv or "--regen" in sys.argv

    expected_n_features = JaxLOBDataGenerator.N_FEATURES

    if not regen and os.path.exists(train_cache):
        print("\n[1/4] Loading cached features...")
        cached = np.load(train_cache)
        train_features = cached["features"]
        train_labels = cached["labels"]
        if train_features.shape[1] != expected_n_features:
            print(f"  Cache has {train_features.shape[1]} features, "
                  f"expected {expected_n_features}. Regenerating...")
            train_features = None
        else:
            print(f"  Train: {train_features.shape[0]:,} samples from cache")

        if os.path.exists(eval_cache):
            cached_e = np.load(eval_cache)
            eval_features = cached_e["features"]
            eval_labels = cached_e["labels"]
            if eval_features.shape[1] != expected_n_features:
                eval_features = None
            else:
                print(f"  Eval:  {eval_features.shape[0]:,} samples from cache")
        else:
            eval_features, eval_labels = None, None
    else:
        train_features = None

    if train_features is None:
        generator = JaxLOBDataGenerator(
            total_trades=5,
            order_size=100.0,
            time_horizon=100,
            verbose=True,
        )
        gen_kwargs = dict(
            strategies=["even"],
            window_sizes=[100, 200],
            trade_counts=[5, 8],
            stride=500,
            subsample=10,
        )

        print("\n[1/4] Generating training features...")
        train_features, train_labels = generator.generate_dataset(
            message_files=train_msgs,
            orderbook_files=train_obs,
            **gen_kwargs,
        )
        print(f"\n  Train data: {train_features.shape[0]:,} samples, "
              f"{train_features.shape[1]} features")
        print(f"  Labels: HOLD={np.sum(train_labels == 0):,}, "
              f"EXECUTE={np.sum(train_labels == 1):,}")

        np.savez_compressed(train_cache,
                            features=train_features, labels=train_labels)
        print(f"  ✓ Cached to {train_cache}")

        if eval_msgs:
            print("\n  Generating eval/holdout features...")
            eval_features, eval_labels = generator.generate_dataset(
                message_files=eval_msgs,
                orderbook_files=eval_obs,
                **gen_kwargs,
            )
            print(f"  Eval data:  {eval_features.shape[0]:,} samples")
            print(f"  Labels: HOLD={np.sum(eval_labels == 0):,}, "
                  f"EXECUTE={np.sum(eval_labels == 1):,}")

            np.savez_compressed(eval_cache,
                                features=eval_features, labels=eval_labels)
            print(f"  ✓ Cached to {eval_cache}")
        else:
            eval_features, eval_labels = None, None

    # ── Step 3: Split ────────────────────────────────────────
    # Train data → 85 % train / 15 % validation (chronological within each day)
    # Eval holdout → 100 % test
    print("\n[2/4] Splitting data...")
    n_train_total = len(train_features)
    val_start = int(n_train_total * 0.85)

    X_train = train_features[:val_start]
    y_train = train_labels[:val_start]
    X_val = train_features[val_start:]
    y_val = train_labels[val_start:]

    if eval_features is not None:
        X_test = eval_features
        y_test = eval_labels
    else:
        # Fallback: carve 15 % off the end of train for testing
        split_85 = int(n_train_total * 0.70)
        X_train = train_features[:split_85]
        y_train = train_labels[:split_85]
        X_val = train_features[split_85:val_start]
        y_val = train_labels[split_85:val_start]
        X_test = train_features[val_start:]
        y_test = train_labels[val_start:]

    # Standardize using ONLY training data
    feat_mean = X_train.mean(axis=0)
    feat_std = X_train.std(axis=0) + 1e-8
    X_train = (X_train - feat_mean) / feat_std
    X_val = (X_val - feat_mean) / feat_std
    X_test = (X_test - feat_mean) / feat_std

    print(f"  Training set:   {len(X_train):,} samples")
    print(f"  Validation set: {len(X_val):,} samples")
    print(f"  Test set:       {len(X_test):,} samples "
          f"({'holdout days' if eval_features is not None else 'tail of train'})")
    print(f"  Label distribution (train): {np.bincount(y_train, minlength=2)}")

    train_counts = np.bincount(y_train, minlength=2)
    raw_weights = len(y_train) / (2 * np.maximum(train_counts, 1))
    class_weights = np.sqrt(raw_weights).astype(np.float32)
    print(f"  Class weights (HOLD, EXECUTE): "
          f"[{class_weights[0]:.4f}, {class_weights[1]:.4f}] (sqrt-scaled)")

    # ── Step 4: Train ────────────────────────────────────────
    print("\n[3/4] Training DNN model...")
    trainer = DNNTrainer(
        learning_rate=3e-4,
        weight_decay=5e-3,
        batch_size=512,
        epochs=50,
        patience=40,
        class_weights=(float(class_weights[0]), float(class_weights[1])),
        focal_gamma=2.0,
        use_cosine_schedule=True,
        key=random.PRNGKey(42),
    )

    history = trainer.train(X_train, y_train, X_val, y_val, verbose=True)

    # ── Step 5: Evaluate ─────────────────────────────────────
    print("\n[4/4] Evaluating model...")

    y_train_proba = np.array(trainer.predict_proba(X_train))
    y_val_proba = np.array(trainer.predict_proba(X_val))
    y_test_proba = np.array(trainer.predict_proba(X_test))

    threshold_info = find_best_threshold(y_val, y_val_proba, min_precision=0.90)
    best_f1 = threshold_info["best_f1"]
    best_prec_recall = threshold_info["best_min_precision"]
    decision_threshold = best_f1["threshold"]

    print("\nValidation threshold sweep:")
    print(f"  Best F1 threshold: {best_f1['threshold']:.2f} "
          f"(F1={best_f1['f1']:.4f}, P={best_f1['precision']:.4f}, "
          f"R={best_f1['recall']:.4f})")
    if best_prec_recall is not None:
        print(f"  Best recall @ precision>={threshold_info['min_precision_target']:.2f}: "
              f"threshold={best_prec_recall['threshold']:.2f}, "
              f"F1={best_prec_recall['f1']:.4f}, "
              f"P={best_prec_recall['precision']:.4f}, "
              f"R={best_prec_recall['recall']:.4f}")
    print(f"  Selected threshold for reporting: {decision_threshold:.2f}")

    y_train_pred = (y_train_proba >= decision_threshold).astype(np.int32)
    print_metrics(y_train, y_train_pred, y_train_proba, set_name="Training")

    y_val_pred = (y_val_proba >= decision_threshold).astype(np.int32)
    print_metrics(y_val, y_val_pred, y_val_proba, set_name="Validation")

    y_test_pred = (y_test_proba >= decision_threshold).astype(np.int32)
    print_metrics(y_test, y_test_pred, y_test_proba, set_name="Test (Holdout)")

    # ── Save ─────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("SAVING RESULTS")
    print("=" * 60)

    os.makedirs("results", exist_ok=True)
    os.makedirs("data", exist_ok=True)

    trainer.save("results/dnn_model.pkl")
    print("✓ Saved model to results/dnn_model.pkl")

    all_features = np.concatenate([train_features] + ([eval_features] if eval_features is not None else []))
    all_labels = np.concatenate([train_labels] + ([eval_labels] if eval_labels is not None else []))
    np.savez(
        "data/training_data.npz",
        features=all_features,
        labels=all_labels,
        feat_mean=feat_mean,
        feat_std=feat_std,
        train_end=len(X_train),
        val_end=len(X_train) + len(X_val),
        decision_threshold=decision_threshold,
        class_weights=class_weights,
        n_features=train_features.shape[1],
    )
    print(f"✓ Saved normalization params + threshold to data/training_data.npz")

    with open("results/metrics.txt", "w") as f:
        f.write("=" * 60 + "\n")
        f.write("JAXLOB DNN TRAINING RESULTS\n")
        f.write("=" * 60 + "\n\n")
        f.write(f"Train split: {train_key} ({len(train_obs)} days)\n")
        f.write(f"Eval split:  {eval_key or 'N/A'} ({len(eval_obs)} days)\n\n")
        f.write(f"Train samples: {len(X_train):,}\n")
        f.write(f"Val samples:   {len(X_val):,}\n")
        f.write(f"Test samples:  {len(X_test):,}\n")
        f.write(f"Features: {train_features.shape[1]}\n")
        f.write(f"Class Weights: HOLD={class_weights[0]:.4f}, "
                f"EXECUTE={class_weights[1]:.4f}\n")
        f.write(f"Focal Loss gamma: 2.0\n")
        f.write(f"Best Val PR-AUC: {history.get('best_val_pr_auc', 'N/A')}\n")
        f.write(f"Decision Threshold: {decision_threshold:.2f}\n\n")
        f.write("Test (Holdout) Metrics:\n")
        f.write(f"  Accuracy:  {accuracy_score(y_test, y_test_pred):.4f}\n")
        f.write(f"  Precision: {precision_score(y_test, y_test_pred, zero_division=0):.4f}\n")
        f.write(f"  Recall:    {recall_score(y_test, y_test_pred, zero_division=0):.4f}\n")
        f.write(f"  F1-Score:  {f1_score(y_test, y_test_pred, zero_division=0):.4f}\n")
        f.write(f"  PR-AUC:    {average_precision_score(y_test, y_test_proba):.4f}\n")

    print("✓ Saved metrics to results/metrics.txt")

    print("\n" + "=" * 60)
    print("✓ TRAINING COMPLETE!")
    print("=" * 60)

    return trainer, history


if __name__ == "__main__":
    trainer, history = main()

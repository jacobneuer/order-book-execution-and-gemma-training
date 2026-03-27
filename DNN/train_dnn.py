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


def main():
    """Run complete training pipeline."""
    print("\n" + "="*60)
    print("JAXLOB DNN TWAP DECISION TRAINING PIPELINE")
    print("="*60)
    
    # --- Locate LOBSTER data files ---
    data_dirs = [
        os.path.join(os.path.dirname(__file__), "..", "Gemini_TWAP_VWAP", "dataset"),
        os.path.join(os.path.dirname(__file__), "..", "LobsterTradingDecision", "dataset"),
    ]
    
    ob_files = []
    msg_files = []
    for d in data_dirs:
        d = os.path.abspath(d)
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                full = os.path.join(d, f)
                if "orderbook" in f and f.endswith(".csv"):
                    ob_files.append(full)
                elif "message" in f and f.endswith(".csv"):
                    msg_files.append(full)
    
    if not ob_files or not msg_files:
        print("ERROR: No LOBSTER data files found. Expected *orderbook*.csv and *message*.csv")
        print(f"  Searched: {data_dirs}")
        sys.exit(1)
    
    # Deduplicate (same file may appear from both dataset dirs)
    seen = set()
    unique_pairs = []
    for m, o in zip(msg_files, ob_files):
        key = os.path.basename(o)
        if key not in seen:
            seen.add(key)
            unique_pairs.append((m, o))
    msg_files = [p[0] for p in unique_pairs]
    ob_files = [p[1] for p in unique_pairs]
    
    print(f"\nFound {len(ob_files)} orderbook file(s):")
    for f in ob_files:
        print(f"  {f}")
    
    # Step 1: Generate training data from real orderbook
    print("\n[1/4] Generating training data from LOBSTER orderbook...")
    generator = JaxLOBDataGenerator(
        total_trades=5,
        order_size=100.0,
        time_horizon=100,
        verbose=True
    )
    
    features, labels = generator.generate_dataset(
        message_files=msg_files,
        orderbook_files=ob_files,
        strategies=["even"],
        window_sizes=[50, 100, 200],
        trade_counts=[3, 5, 8],
        stride=None  # default: window_size // 2
    )
    
    print(f"\nDataset: {features.shape[0]} samples, {features.shape[1]} features")
    print(f"Labels:  HOLD={np.sum(labels==0)}, EXECUTE={np.sum(labels==1)}")
    
    # Step 2: Chronological split (no future leakage)
    # Data is ordered by time (sliding windows move forward), so we split sequentially
    print("\n[2/4] Splitting data chronologically (70% train, 15% val, 15% test)...")
    n = len(features)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    
    X_train, y_train = features[:train_end], labels[:train_end]
    X_val, y_val = features[train_end:val_end], labels[train_end:val_end]
    X_test, y_test = features[val_end:], labels[val_end:]
    
    # Standardize using ONLY training data (no test leakage)
    feat_mean = X_train.mean(axis=0)
    feat_std = X_train.std(axis=0) + 1e-8
    X_train = (X_train - feat_mean) / feat_std
    X_val = (X_val - feat_mean) / feat_std
    X_test = (X_test - feat_mean) / feat_std
    
    print(f"Training set:   {len(X_train)} samples")
    print(f"Validation set: {len(X_val)} samples")
    print(f"Test set:       {len(X_test)} samples")
    print(f"Label distribution (train): {np.bincount(y_train)}")

    train_counts = np.bincount(y_train, minlength=2)
    n_classes = 2
    raw_weights = len(y_train) / (n_classes * np.maximum(train_counts, 1))
    class_weights = np.sqrt(raw_weights).astype(np.float32)
    print(f"Class weights (HOLD, EXECUTE): [{class_weights[0]:.4f}, {class_weights[1]:.4f}] (sqrt-scaled)")
    
    # Step 3: Train model
    print("\n[3/4] Training DNN model...")
    trainer = DNNTrainer(
        learning_rate=3e-4,
        weight_decay=5e-3,
        batch_size=512,
        epochs=200,
        patience=40,
        class_weights=(float(class_weights[0]), float(class_weights[1])),
        focal_gamma=2.0,
        use_cosine_schedule=True,
        key=random.PRNGKey(42),
    )
    
    history = trainer.train(X_train, y_train, X_val, y_val, verbose=True)
    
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
          f"(F1={best_f1['f1']:.4f}, P={best_f1['precision']:.4f}, R={best_f1['recall']:.4f})")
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
    print_metrics(y_test, y_test_pred, y_test_proba, set_name="Test")
    
    print("\n" + "="*60)
    print("SAVING RESULTS")
    print("="*60)
    
    os.makedirs("results", exist_ok=True)
    
    # Save model
    trainer.save("results/dnn_model.pkl")
    print("✓ Saved model to results/dnn_model.pkl")
    
    # Save training data and standardization params
    np.savez("data/training_data.npz",
             features=features, labels=labels,
             feat_mean=feat_mean, feat_std=feat_std,
             train_end=train_end, val_end=val_end,
             decision_threshold=decision_threshold,
             class_weights=class_weights,
             n_features=features.shape[1])
    print("✓ Saved training data + normalization params to data/training_data.npz")
    
    # Save metrics to file
    with open("results/metrics.txt", "w") as f:
        f.write("="*60 + "\n")
        f.write("JAXLOB DNN TRAINING RESULTS\n")
        f.write("="*60 + "\n\n")
        
        f.write(f"Dataset Size: {len(features)} samples\n")
        f.write(f"Train/Val/Test Split: {len(X_train)}/{len(X_val)}/{len(X_test)} (chronological)\n")
        f.write(f"Label Distribution: 0={np.sum(labels==0)}, 1={np.sum(labels==1)}\n\n")
        f.write(f"Features: {features.shape[1]}\n")
        f.write(f"Class Weights: HOLD={class_weights[0]:.4f}, EXECUTE={class_weights[1]:.4f}\n")
        f.write(f"Focal Loss gamma: 2.0\n")
        f.write(f"Best Val PR-AUC: {history.get('best_val_pr_auc', 'N/A')}\n")
        f.write(f"Decision Threshold (selected on val): {decision_threshold:.2f}\n\n")
        
        f.write("Test Metrics:\n")
        f.write(f"  Accuracy: {accuracy_score(y_test, y_test_pred):.4f}\n")
        f.write(f"  Precision: {precision_score(y_test, y_test_pred, zero_division=0):.4f}\n")
        f.write(f"  Recall: {recall_score(y_test, y_test_pred, zero_division=0):.4f}\n")
        f.write(f"  F1-Score: {f1_score(y_test, y_test_pred, zero_division=0):.4f}\n")
        f.write(f"  PR-AUC: {average_precision_score(y_test, y_test_proba):.4f}\n")
    
    print("✓ Saved metrics to results/metrics.txt")
    
    print("\n" + "="*60)
    print("✓ TRAINING COMPLETE!")
    print("="*60)
    
    return trainer, features, labels, history


if __name__ == "__main__":
    trainer, features, labels, history = main()

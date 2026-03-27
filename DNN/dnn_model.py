"""
JAX-based neural network for TWAP execution decisions.
"""

import jax
import jax.numpy as jnp
from jax import random
import flax.linen as nn
from typing import Tuple
import optax
import numpy as np
import os
import pickle
from sklearn.metrics import average_precision_score


class ExecutionDecisionNet(nn.Module):
    """Neural network for predicting EXECUTE/HOLD decisions.

    Architecture: input → 64 → BN → 32 → BN → 2
    Compact to avoid overfitting on single-day data.
    """

    @nn.compact
    def __call__(self, x: jnp.ndarray, training: bool = False) -> jnp.ndarray:
        x = nn.Dense(64)(x)
        x = nn.BatchNorm(use_running_average=not training)(x)
        x = nn.relu(x)
        x = nn.Dropout(rate=0.5, deterministic=not training)(x)

        x = nn.Dense(32)(x)
        x = nn.BatchNorm(use_running_average=not training)(x)
        x = nn.relu(x)
        x = nn.Dropout(rate=0.4, deterministic=not training)(x)

        logits = nn.Dense(2)(x)
        return logits


class DNNTrainer:
    """Train execution decision network with focal loss and PR-AUC checkpointing."""

    def __init__(
        self,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 32,
        epochs: int = 50,
        patience: int = 20,
        class_weights: Tuple[float, float] = (1.0, 1.0),
        focal_gamma: float = 2.0,
        use_cosine_schedule: bool = True,
        key=None,
    ):
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.class_weights = jnp.array(class_weights, dtype=jnp.float32)
        self.focal_gamma = focal_gamma
        self.use_cosine_schedule = use_cosine_schedule
        self.key = key if key is not None else random.PRNGKey(0)

        self.model = ExecutionDecisionNet()
        self.params = None
        self.batch_stats = None
        self.opt_state = None
        self.train_losses = []
        self.val_losses = []
        self.val_pr_aucs = []
        self.best_val_pr_auc = -1.0
        self.best_val_loss = float("inf")
        self.best_params = None
        self.best_batch_stats = None
        self.epochs_without_improvement = 0

    def _build_optimizer(self, n_train: int):
        n_batches = max(1, n_train // self.batch_size)
        total_steps = n_batches * self.epochs
        if self.use_cosine_schedule:
            schedule = optax.warmup_cosine_decay_schedule(
                init_value=self.learning_rate * 0.1,
                peak_value=self.learning_rate,
                warmup_steps=n_batches * 3,
                decay_steps=total_steps,
                end_value=self.learning_rate * 0.01,
            )
        else:
            schedule = self.learning_rate
        self.optimizer = optax.adamw(learning_rate=schedule, weight_decay=self.weight_decay)

    def _make_jitted_step(self):
        model = self.model
        optimizer = self.optimizer
        class_weights = self.class_weights
        gamma = self.focal_gamma

        @jax.jit
        def jit_step(variables, opt_state, batch_x, batch_y, dropout_key):
            def loss_fn(params, batch_stats):
                result = model.apply(
                    {"params": params, "batch_stats": batch_stats},
                    batch_x,
                    training=True,
                    rngs={"dropout": dropout_key},
                    mutable=["batch_stats"],
                )
                logits, updates = result
                new_batch_stats = updates["batch_stats"]

                probs = jax.nn.softmax(logits)
                labels_onehot = jax.nn.one_hot(batch_y, num_classes=2)
                pt = jnp.sum(probs * labels_onehot, axis=1)
                pt = jnp.clip(pt, 1e-7, 1.0)

                focal_weight = (1.0 - pt) ** gamma
                ce = -jnp.log(pt)
                sample_weights = class_weights[batch_y]
                loss = jnp.mean(focal_weight * ce * sample_weights)
                return loss, new_batch_stats

            params = variables["params"]
            batch_stats = variables["batch_stats"]
            (loss, new_batch_stats), grads = jax.value_and_grad(loss_fn, has_aux=True)(params, batch_stats)
            updates, new_opt_state = optimizer.update(grads, opt_state, params)
            new_params = optax.apply_updates(params, updates)
            return loss, new_params, new_batch_stats, new_opt_state

        return jit_step

    def initialize(self, x_shape: Tuple[int, ...]):
        self.key, subkey = random.split(self.key)
        variables = self.model.init(
            {"params": subkey, "dropout": subkey},
            jnp.zeros(x_shape),
            training=True,
        )
        self.params = variables["params"]
        self.batch_stats = variables.get("batch_stats", {})
        self.opt_state = self.optimizer.init(self.params)

    def _compute_val_pr_auc(self, X_val, y_val):
        logits = self.model.apply(
            {"params": self.params, "batch_stats": self.batch_stats},
            jnp.array(X_val),
            training=False,
        )
        probs = jax.nn.softmax(logits)[:, 1]
        return float(average_precision_score(np.array(y_val), np.array(probs)))

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None,
        verbose: bool = True,
    ) -> dict:
        self._build_optimizer(len(X_train))

        if self.params is None:
            self.initialize((1, X_train.shape[1]))
        else:
            self.opt_state = self.optimizer.init(self.params)

        jit_step = self._make_jitted_step()

        X_train_jax = jnp.array(X_train)
        y_train_jax = jnp.array(y_train)

        n_batches = max(1, len(X_train) // self.batch_size)

        for epoch in range(self.epochs):
            self.key, shuffle_key = random.split(self.key)
            indices = np.random.permutation(len(X_train))

            epoch_loss = 0.0
            for batch_idx in range(n_batches):
                start = batch_idx * self.batch_size
                end = start + self.batch_size
                batch_idx_arr = indices[start:end]

                batch_x = X_train_jax[batch_idx_arr]
                batch_y = y_train_jax[batch_idx_arr]

                self.key, dropout_key = random.split(self.key)
                variables = {"params": self.params, "batch_stats": self.batch_stats}
                loss, self.params, self.batch_stats, self.opt_state = jit_step(
                    variables, self.opt_state, batch_x, batch_y, dropout_key
                )
                epoch_loss += float(loss)

            epoch_loss /= n_batches
            self.train_losses.append(epoch_loss)

            if X_val is not None:
                val_pr_auc = self._compute_val_pr_auc(X_val, y_val)
                self.val_pr_aucs.append(val_pr_auc)

                if val_pr_auc > self.best_val_pr_auc:
                    self.best_val_pr_auc = val_pr_auc
                    self.best_params = jax.tree.map(lambda x: x.copy(), self.params)
                    self.best_batch_stats = jax.tree.map(lambda x: x.copy(), self.batch_stats)
                    self.epochs_without_improvement = 0
                else:
                    self.epochs_without_improvement += 1

                if verbose and (epoch + 1) % 10 == 0:
                    marker = " *" if self.epochs_without_improvement == 0 else ""
                    print(
                        f"Epoch {epoch+1:3d}: loss={epoch_loss:.4f}, "
                        f"val_PR-AUC={val_pr_auc:.4f} "
                        f"(best={self.best_val_pr_auc:.4f}){marker}"
                    )

                if self.epochs_without_improvement >= self.patience:
                    if verbose:
                        print(
                            f"\nEarly stopping at epoch {epoch+1} "
                            f"(no improvement for {self.patience} epochs)"
                        )
                        print(f"Best val_PR-AUC: {self.best_val_pr_auc:.4f}")
                    break
            else:
                if verbose and (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1:3d}: loss={epoch_loss:.4f}")

        if self.best_params is not None:
            self.params = self.best_params
            self.batch_stats = self.best_batch_stats
            if verbose:
                print(f"Restored best model (val_PR-AUC={self.best_val_pr_auc:.4f})")

        return {
            "train_losses": self.train_losses,
            "val_pr_aucs": self.val_pr_aucs,
            "best_val_pr_auc": self.best_val_pr_auc,
            "stopped_epoch": epoch + 1,
        }

    def predict(self, X: np.ndarray) -> np.ndarray:
        logits = self.model.apply(
            {"params": self.params, "batch_stats": self.batch_stats},
            jnp.array(X),
            training=False,
        )
        return jnp.argmax(logits, axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logits = self.model.apply(
            {"params": self.params, "batch_stats": self.batch_stats},
            jnp.array(X),
            training=False,
        )
        probs = jax.nn.softmax(logits)
        return probs[:, 1]

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"params": self.params, "batch_stats": self.batch_stats}, f)

    def load(self, path: str):
        with open(path, "rb") as f:
            data = pickle.load(f)
        if isinstance(data, dict) and "params" in data:
            self.params = data["params"]
            self.batch_stats = data.get("batch_stats", {})
        else:
            self.params = data
            self.batch_stats = {}


if __name__ == "__main__":
    model = ExecutionDecisionNet()
    key = random.PRNGKey(0)
    x = jnp.ones((5, 20))

    variables = model.init(key, x, training=True)
    logits = model.apply(variables, x, training=False)

    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {logits.shape}")
    print(f"✓ Model test passed")

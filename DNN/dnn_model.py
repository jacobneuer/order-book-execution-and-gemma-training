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


class ExecutionDecisionNet(nn.Module):
    """Neural network for predicting EXECUTE/HOLD decisions."""
    
    @nn.compact
    def __call__(self, x: jnp.ndarray, training: bool = False) -> jnp.ndarray:
        """Forward pass.
        
        Args:
            x: (batch_size, 20) orderbook features
            training: bool for dropout
            
        Returns:
            (batch_size, 2) logits for [HOLD, EXECUTE]
        """
        # Layer 1: 20 → 64
        x = nn.Dense(64)(x)
        x = nn.relu(x)
        x = nn.Dropout(rate=0.3, deterministic=not training)(x)
        
        # Layer 2: 64 → 32
        x = nn.Dense(32)(x)
        x = nn.relu(x)
        x = nn.Dropout(rate=0.2, deterministic=not training)(x)
        
        # Layer 3: 32 → 16
        x = nn.Dense(16)(x)
        x = nn.relu(x)
        
        # Output: 16 → 2 (binary classification)
        logits = nn.Dense(2)(x)
        
        return logits


class DNNTrainer:
    """Train execution decision network."""
    
    def __init__(
        self,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 32,
        epochs: int = 50,
        patience: int = 20,
        key = None
    ):
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.key = key if key is not None else random.PRNGKey(0)
        
        self.model = ExecutionDecisionNet()
        self.params = None
        # AdamW = Adam + weight decay for regularization
        self.optimizer = optax.adamw(
            learning_rate=learning_rate,
            weight_decay=weight_decay
        )
        self.opt_state = None
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        self.best_params = None
        self.epochs_without_improvement = 0
    
    def _cross_entropy_loss(
        self,
        logits: jnp.ndarray,
        labels: jnp.ndarray
    ) -> jnp.ndarray:
        """Cross-entropy loss for binary classification."""
        # Convert labels to one-hot
        labels_onehot = jax.nn.one_hot(labels, num_classes=2)
        
        # Log softmax + cross-entropy
        log_probs = jax.nn.log_softmax(logits)
        loss = -jnp.mean(jnp.sum(labels_onehot * log_probs, axis=1))
        
        return loss
    
    def _make_jitted_step(self):
        """Create a JIT-compiled training step (called once at init)."""
        model = self.model
        optimizer = self.optimizer
        
        @jax.jit
        def jit_step(params, opt_state, batch_x, batch_y, dropout_key):
            def loss_fn(p):
                logits = model.apply(
                    {"params": p},
                    batch_x,
                    training=True,
                    rngs={"dropout": dropout_key}
                )
                labels_onehot = jax.nn.one_hot(batch_y, num_classes=2)
                log_probs = jax.nn.log_softmax(logits)
                return -jnp.mean(jnp.sum(labels_onehot * log_probs, axis=1))
            
            loss, grads = jax.value_and_grad(loss_fn)(params)
            updates, new_opt_state = optimizer.update(grads, opt_state, params)
            new_params = optax.apply_updates(params, updates)
            return loss, new_params, new_opt_state
        
        return jit_step
    
    def initialize(self, x_shape: Tuple[int, ...]):
        """Initialize model parameters."""
        self.key, subkey = random.split(self.key)
        self.params = self.model.init(
            {"params": subkey, "dropout": subkey},
            jnp.zeros(x_shape),
            training=False
        )["params"]
        self.opt_state = self.optimizer.init(self.params)
    
    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray = None,
        y_val: np.ndarray = None,
        verbose: bool = True
    ) -> dict:
        """Train the model.
        
        Args:
            X_train: (n_samples, 20) training features
            y_train: (n_samples,) training labels
            X_val: validation features
            y_val: validation labels
            verbose: print progress
            
        Returns:
            Training history dictionary
        """
        # Initialize if needed
        if self.params is None:
            self.initialize((1, X_train.shape[1]))
        
        # JIT-compile training step once
        jit_step = self._make_jitted_step()
        
        # Pre-convert to JAX arrays once (avoids per-batch numpy→jax copies)
        X_train_jax = jnp.array(X_train)
        y_train_jax = jnp.array(y_train)
        
        n_batches = max(1, len(X_train) // self.batch_size)
        
        for epoch in range(self.epochs):
            # Shuffle via index permutation
            self.key, shuffle_key = random.split(self.key)
            indices = np.random.permutation(len(X_train))
            
            # Train batches
            epoch_loss = 0.0
            for batch_idx in range(n_batches):
                start = batch_idx * self.batch_size
                end = start + self.batch_size
                batch_idx_arr = indices[start:end]
                
                batch_x = X_train_jax[batch_idx_arr]
                batch_y = y_train_jax[batch_idx_arr]
                
                self.key, dropout_key = random.split(self.key)
                loss, self.params, self.opt_state = jit_step(
                    self.params,
                    self.opt_state,
                    batch_x,
                    batch_y,
                    dropout_key
                )
                epoch_loss += float(loss)
            
            epoch_loss /= n_batches
            self.train_losses.append(epoch_loss)
            
            # Validation + early stopping
            if X_val is not None:
                val_logits = self.model.apply(
                    {"params": self.params},
                    jnp.array(X_val),
                    training=False
                )
                val_loss = float(self._cross_entropy_loss(
                    val_logits,
                    jnp.array(y_val)
                ))
                self.val_losses.append(val_loss)
                
                # Track best model
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.best_params = jax.tree.map(lambda x: x.copy(), self.params)
                    self.epochs_without_improvement = 0
                else:
                    self.epochs_without_improvement += 1
                
                if verbose and (epoch + 1) % 10 == 0:
                    marker = " *" if self.epochs_without_improvement == 0 else ""
                    print(f"Epoch {epoch+1:3d}: loss={epoch_loss:.4f}, "
                          f"val_loss={val_loss:.4f} "
                          f"(best={self.best_val_loss:.4f}){marker}")
                
                # Early stopping
                if self.epochs_without_improvement >= self.patience:
                    if verbose:
                        print(f"\nEarly stopping at epoch {epoch+1} "
                              f"(no improvement for {self.patience} epochs)")
                        print(f"Best val_loss: {self.best_val_loss:.4f}")
                    break
            else:
                if verbose and (epoch + 1) % 10 == 0:
                    print(f"Epoch {epoch+1:3d}: loss={epoch_loss:.4f}")
        
        # Restore best parameters
        if self.best_params is not None:
            self.params = self.best_params
            if verbose:
                print(f"Restored best model (val_loss={self.best_val_loss:.4f})")
        
        return {
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "best_val_loss": self.best_val_loss,
            "stopped_epoch": epoch + 1
        }
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict EXECUTE/HOLD decisions.
        
        Args:
            X: (n_samples, 20) features
            
        Returns:
            (n_samples,) class predictions (0 or 1)
        """
        logits = self.model.apply(
            {"params": self.params},
            jnp.array(X),
            training=False
        )
        return jnp.argmax(logits, axis=1)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict execution probability.
        
        Args:
            X: (n_samples, 20) features
            
        Returns:
            (n_samples,) probability of EXECUTE
        """
        logits = self.model.apply(
            {"params": self.params},
            jnp.array(X),
            training=False
        )
        probs = jax.nn.softmax(logits)
        return probs[:, 1]  # Return P(EXECUTE)
    
    def save(self, path: str):
        """Save model parameters."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self.params, f)
    
    def load(self, path: str):
        """Load model parameters."""
        with open(path, "rb") as f:
            self.params = pickle.load(f)


if __name__ == "__main__":
    # Test model
    model = ExecutionDecisionNet()
    key = random.PRNGKey(0)
    x = jnp.ones((5, 20))  # Batch of 5 examples
    
    params = model.init(key, x, training=False)
    logits = model.apply(params, x, training=False)
    
    print(f"Input shape:  {x.shape}")
    print(f"Output shape: {logits.shape}")
    print(f"✓ Model test passed")

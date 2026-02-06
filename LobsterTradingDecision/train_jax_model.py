import numpy as np
import jax
import jax.numpy as jnp
from jax import grad, jit, random
import optax
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import matplotlib.pyplot as plt

MESSAGE_FILE = "dataset/AMZN_2012-06-21_34200000_57600000_message_1.csv"
ORDERBOOK_FILE = "dataset/AMZN_2012-06-21_34200000_57600000_orderbook_1.csv"
devices = jax.devices()
assert any(d.platform == 'tpu' for d in devices), "ERROR: No TPU found! Check your drivers/venv."

print(f"Success! Found {len(devices)} TPU cores.")
x = jnp.ones((3, 3))

print(f"Array is living on: {x.devices()}")
TEST_SIZE = 0.2
RANDOM_SEED = 42
BATCH_SIZE = 128
NUM_EPOCHS = 20
LEARNING_RATE = 0.0005
HIDDEN_DIM = 64


def load_lobster_data():
    """Load LOBSTER message and orderbook data."""
    message = np.loadtxt(MESSAGE_FILE, delimiter=",")
    orderbook = np.loadtxt(ORDERBOOK_FILE, delimiter=",")
    return message, orderbook


def extract_features(message, orderbook):
    """
    Extract features from LOBSTER data.
    
    LOBSTER message format: [Time, Type, Order ID, Price, Size, Direction]
    LOBSTER orderbook format: Ask Price, Ask Size, Bid Price, Bid Size (for each level)
    Each row represents the state of the orderbook at a point in time.
    
    Returns: features array and target labels
    """
    features = []
    targets = []
    
    # Number of levels in the orderbook (columns are: ask_price, ask_size, bid_price, bid_size per level)
    num_levels = orderbook.shape[1] // 4
    
    # Extract orderbook features (bid-ask spread, depth imbalance, etc.)
    for i in range(len(orderbook)):
        # Extract the best ask and bid from level 1
        ask_price_1 = orderbook[i, 0]
        ask_size_1 = orderbook[i, 1]
        bid_price_1 = orderbook[i, 2]
        bid_size_1 = orderbook[i, 3]
        
        # Calculate features
        bid_ask_spread = ask_price_1 - bid_price_1
        depth_imbalance = (bid_size_1 - ask_size_1) / (bid_size_1 + ask_size_1 + 1e-6)
        mid_price = (bid_price_1 + ask_price_1) / 2
        weighted_mid = (bid_price_1 * ask_size_1 + ask_price_1 * bid_size_1) / (bid_size_1 + ask_size_1 + 1e-6)
        
        # Feature vector
        feature_vector = [
            bid_ask_spread,
            depth_imbalance,
            np.log(bid_size_1 + 1),
            np.log(ask_size_1 + 1),
            weighted_mid - mid_price,
            bid_price_1,
            ask_price_1,
        ]
        features.append(feature_vector)
        
        # Simple target: predict if mid-price goes up (1) or down (0) in next 5 steps
        if i + 5 < len(orderbook):
            future_mid = (orderbook[i+5, 2] + orderbook[i+5, 0]) / 2
            target = 1 if future_mid > mid_price else 0
            targets.append(target)
    
    return np.array(features[:-5]), np.array(targets)


def init_model(key, input_dim, hidden_dim, output_dim=2):
    """Initialize JAX model parameters."""
    key, subkey = random.split(key)
    
    # Layer 1
    w1 = random.normal(subkey, (input_dim, hidden_dim)) * np.sqrt(2.0 / input_dim)
    b1 = np.zeros(hidden_dim)
    
    # Layer 2
    key, subkey = random.split(key)
    w2 = random.normal(subkey, (hidden_dim, hidden_dim)) * np.sqrt(2.0 / hidden_dim)
    b2 = np.zeros(hidden_dim)
    
    # Output layer
    key, subkey = random.split(key)
    w3 = random.normal(subkey, (hidden_dim, output_dim)) * np.sqrt(2.0 / hidden_dim)
    b3 = np.zeros(output_dim)
    
    return {"w1": w1, "b1": b1, "w2": w2, "b2": b2, "w3": w3, "b3": b3}


def model_forward(params, x):
    """Forward pass through the model."""
    # Layer 1 + ReLU
    x = jnp.dot(x, params["w1"]) + params["b1"]
    x = jax.nn.relu(x)
    
    # Layer 2 + ReLU
    x = jnp.dot(x, params["w2"]) + params["b2"]
    x = jax.nn.relu(x)
    
    # Output layer + softmax
    x = jnp.dot(x, params["w3"]) + params["b3"]
    return jax.nn.softmax(x)


def loss_fn(params, x, y):
    logits = model_forward(params, x)
    logits = jnp.clip(logits, 1e-7, 1 - 1e-7)

    y_onehot = jax.nn.one_hot(y, 2)

    # Per-sample cross entropy
    loss = -jnp.sum(y_onehot * jnp.log(logits), axis=1)

    # Class weighting
    class_weights = jnp.array([1.0, 1.5])
    weights = class_weights[y]

    loss = loss * weights

    return jnp.mean(loss)

def update_step(params, x, y, optimizer, opt_state):
    """Single optimization step."""
    loss, grads = jax.value_and_grad(loss_fn)(params, x, y)
    updates, opt_state = optimizer.update(grads, opt_state)
    params = jax.tree_util.tree_map(lambda p, u: p + u, params, updates)
    return params, opt_state, loss


def train_model(params, x_train, y_train, x_val, y_val, num_epochs=NUM_EPOCHS, batch_size=BATCH_SIZE):
    """Train the JAX model."""
    optimizer = optax.adam(LEARNING_RATE)
    opt_state = optimizer.init(params)
    
    train_losses = []
    val_losses = []
    
    for epoch in range(num_epochs):
        # Shuffle training data
        indices = np.random.permutation(len(x_train))
        x_train_shuffled = x_train[indices]
        y_train_shuffled = y_train[indices]
        
        epoch_loss = 0
        num_batches = 0
        
        # Training batches
        for i in range(0, len(x_train), batch_size):
            x_batch = x_train_shuffled[i:i+batch_size]
            y_batch = y_train_shuffled[i:i+batch_size]
            
            params, opt_state, loss = update_step(params, x_batch, y_batch, optimizer, opt_state)
            epoch_loss += loss
            num_batches += 1
        
        epoch_loss /= num_batches
        train_losses.append(epoch_loss)
        
        # Validation loss
        val_loss = loss_fn(params, x_val, y_val)
        val_losses.append(val_loss)
        
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{num_epochs} - Train Loss: {epoch_loss:.4f}, Val Loss: {val_loss:.4f}")
    
    return params, train_losses, val_losses


def evaluate_model(params, x_test, y_test):
    """Evaluate model on test set."""
    predictions = model_forward(params, x_test)
    predicted_labels = jnp.argmax(predictions, axis=1)
    
    accuracy = accuracy_score(y_test, predicted_labels)
    precision = precision_score(y_test, predicted_labels, zero_division=0)
    recall = recall_score(y_test, predicted_labels, zero_division=0)
    f1 = f1_score(y_test, predicted_labels, zero_division=0)
    
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "predictions": predicted_labels
    }


def plot_training_history(train_losses, val_losses):
    """Plot training and validation losses."""
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label="Training Loss")
    plt.plot(val_losses, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training History")
    plt.legend()
    plt.grid(True)
    plt.savefig("training_history.png")
    print("Training history saved to training_history.png")


def main():
    print("Loading LOBSTER data...")
    message, orderbook = load_lobster_data()
    
    print("Extracting features...")
    features, targets = extract_features(message, orderbook)

    print("Class distribution:", np.bincount(targets))

    print(f"Features shape: {features.shape}, Targets shape: {targets.shape}")
    
    # Normalize features
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)
    
    # Train-test split
    x_train, x_temp, y_train, y_temp = train_test_split(
        features_scaled, targets, test_size=0.3, random_state=RANDOM_SEED
    )
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.5, random_state=RANDOM_SEED
    )
    
    print(f"Train set size: {len(x_train)}")
    print(f"Validation set size: {len(x_val)}")
    print(f"Test set size: {len(x_test)}")
    
    # Initialize model
    key = random.PRNGKey(RANDOM_SEED)
    input_dim = features_scaled.shape[1]
    params = init_model(key, input_dim, HIDDEN_DIM)
    
    print("\nTraining model...")
    params, train_losses, val_losses = train_model(params, x_train, y_train, x_val, y_val)
    
    print("\nEvaluating model...")
    results = evaluate_model(params, x_test, y_test)
    
    print("\n=== Test Results ===")
    print(f"Accuracy: {results['accuracy']:.4f}")
    print(f"Precision: {results['precision']:.4f}")
    print(f"Recall: {results['recall']:.4f}")
    print(f"F1 Score: {results['f1']:.4f}")
    
    # Plot training history
    plot_training_history(train_losses, val_losses)


if __name__ == "__main__":
    main()

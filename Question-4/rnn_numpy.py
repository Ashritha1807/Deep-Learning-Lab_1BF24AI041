
import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# ============================================================
# 1. CONFIGURATION
# ============================================================

np.random.seed(42)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "mfcc_dataset.npz"
)

RESULTS_DIR = os.path.join(BASE_DIR, "results")
VIS_DIR = os.path.join(BASE_DIR, "visualizations")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(VIS_DIR, exist_ok=True)

INPUT_SIZE = 13
HIDDEN_SIZE = 64
OUTPUT_SIZE = 10

EPOCHS = 100
BATCH_SIZE = 32
LEARNING_RATE = 0.001
PATIENCE = 20


# ============================================================
# 2. LOAD MFCC DATASET
# ============================================================

print("=" * 60)
print("NUMPY RNN - SPOKEN DIGIT CLASSIFICATION")
print("=" * 60)

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        "MFCC dataset not found. Run prepare_mfcc.py first."
    )

data = np.load(DATA_PATH)

X_train = data["X_train"].astype(np.float64)
y_train = data["y_train"].astype(int)

X_val = data["X_val"].astype(np.float64)
y_val = data["y_val"].astype(int)

X_test = data["X_test"].astype(np.float64)
y_test = data["y_test"].astype(int)

print("Training data:", X_train.shape)
print("Validation data:", X_val.shape)
print("Testing data:", X_test.shape)


# ============================================================
# 3. SOFTMAX FUNCTION
# ============================================================

def softmax(logits):

    logits = logits - np.max(
        logits, axis=1, keepdims=True
    )

    exp_values = np.exp(logits)

    return exp_values / np.sum(
        exp_values, axis=1, keepdims=True
    )


# ============================================================
# 4. SIMPLE VANILLA RNN
# ============================================================

class SimpleRNN:

    def __init__(self, input_size, hidden_size, output_size):

        self.hidden_size = hidden_size

        # Xavier initialization for input weights
        Wx = np.random.randn(
            input_size, hidden_size
        ) * np.sqrt(
            2.0 / (input_size + hidden_size)
        )

        # Orthogonal initialization for recurrent weights
        random_matrix = np.random.randn(
            hidden_size, hidden_size
        )

        q, r = np.linalg.qr(random_matrix)

        # Make QR sign deterministic
        signs = np.sign(np.diag(r))
        signs[signs == 0] = 1
        Wh = q * signs[np.newaxis, :]

        # Xavier initialization for output weights
        Why = np.random.randn(
            hidden_size, output_size
        ) * np.sqrt(
            2.0 / (hidden_size + output_size)
        )

        self.params = {
            "Wx": Wx,
            "Wh": Wh,
            "bh": np.zeros((1, hidden_size)),
            "Why": Why,
            "by": np.zeros((1, output_size))
        }

        # Adam optimizer variables
        self.m = {
            key: np.zeros_like(value)
            for key, value in self.params.items()
        }

        self.v = {
            key: np.zeros_like(value)
            for key, value in self.params.items()
        }

        self.adam_step = 0

    # --------------------------------------------------------
    # FORWARD PROPAGATION
    # --------------------------------------------------------

    def forward(self, X):

        batch_size, time_steps, _ = X.shape

        Wx = self.params["Wx"]
        Wh = self.params["Wh"]
        bh = self.params["bh"]

        Why = self.params["Why"]
        by = self.params["by"]

        h = np.zeros(
            (batch_size, self.hidden_size)
        )

        hidden_states = [h]

        # Process the sequence one time step at a time
        for t in range(time_steps):

            x_t = X[:, t, :]

            h = np.tanh(
                x_t @ Wx + h @ Wh + bh
            )

            hidden_states.append(h)

        # Temporal mean pooling
        all_hidden_states = np.stack(
            hidden_states[1:], axis=1
        )

        pooled_hidden = np.mean(
            all_hidden_states, axis=1
        )

        # Classification layer
        logits = pooled_hidden @ Why + by

        probabilities = softmax(logits)

        cache = (
            X,
            hidden_states,
            pooled_hidden,
            probabilities
        )

        return probabilities, cache

    # --------------------------------------------------------
    # CROSS-ENTROPY LOSS
    # --------------------------------------------------------

    def loss(self, probabilities, labels):

        batch_size = len(labels)

        correct_probabilities = probabilities[
            np.arange(batch_size), labels
        ]

        return -np.mean(
            np.log(correct_probabilities + 1e-12)
        )

    # --------------------------------------------------------
    # BACKPROPAGATION THROUGH TIME
    # --------------------------------------------------------

    def backward(self, cache, labels):

        X, hidden_states, pooled_hidden, probabilities = cache

        batch_size, time_steps, _ = X.shape

        Wx = self.params["Wx"]
        Wh = self.params["Wh"]
        Why = self.params["Why"]

        # Output layer gradient
        dlogits = probabilities.copy()

        dlogits[
            np.arange(batch_size), labels
        ] -= 1

        dlogits /= batch_size

        grads = {
            key: np.zeros_like(value)
            for key, value in self.params.items()
        }

        # Output weight gradients
        grads["Why"] = pooled_hidden.T @ dlogits

        grads["by"] = np.sum(
            dlogits, axis=0, keepdims=True
        )

        # Gradient entering the pooled hidden states
        dpooled = dlogits @ Why.T

        # Mean pooling distributes gradient equally
        # to every hidden time step
        dh_direct = dpooled / time_steps

        dh_future = np.zeros_like(dpooled)

        # Reverse through the sequence
        for t in reversed(range(time_steps)):

            h_t = hidden_states[t + 1]
            h_previous = hidden_states[t]

            x_t = X[:, t, :]

            # Direct gradient plus recurrent gradient
            dh = dh_direct + dh_future

            # Derivative of tanh
            da = dh * (1 - h_t ** 2)

            grads["Wx"] += x_t.T @ da

            grads["Wh"] += h_previous.T @ da

            grads["bh"] += np.sum(
                da, axis=0, keepdims=True
            )

            # Send gradient to previous hidden state
            dh_future = da @ Wh.T

        return grads

    # --------------------------------------------------------
    # ADAM OPTIMIZER
    # --------------------------------------------------------

    def update(self, grads):

        self.adam_step += 1

        beta1 = 0.9
        beta2 = 0.999
        epsilon = 1e-8

        for key in self.params:

            self.m[key] = (
                beta1 * self.m[key]
                + (1 - beta1) * grads[key]
            )

            self.v[key] = (
                beta2 * self.v[key]
                + (1 - beta2) * grads[key] ** 2
            )

            m_corrected = self.m[key] / (
                1 - beta1 ** self.adam_step
            )

            v_corrected = self.v[key] / (
                1 - beta2 ** self.adam_step
            )

            self.params[key] -= LEARNING_RATE * (
                m_corrected /
                (np.sqrt(v_corrected) + epsilon)
            )

    # --------------------------------------------------------
    # PREDICTION
    # --------------------------------------------------------

    def predict(self, X):

        probabilities, _ = self.forward(X)

        return np.argmax(
            probabilities, axis=1
        )


# ============================================================
# 5. NUMERICAL GRADIENT VERIFICATION
# ============================================================

print("\n" + "=" * 60)
print("NUMERICAL GRADIENT VERIFICATION")
print("=" * 60)

np.random.seed(123)

small_model = SimpleRNN(3, 4, 3)

X_small = np.random.randn(2, 4, 3)
y_small = np.array([0, 2])

probabilities, cache = small_model.forward(X_small)

analytical_grads = small_model.backward(
    cache, y_small
)

epsilon = 1e-5

gradient_errors = []

for key in small_model.params:

    parameter = small_model.params[key]

    indices = list(np.ndindex(parameter.shape))

    # Verify selected positions from every parameter matrix
    for index in indices[:5]:

        original_value = parameter[index]

        parameter[index] = original_value + epsilon

        p1, _ = small_model.forward(X_small)

        loss1 = small_model.loss(p1, y_small)

        parameter[index] = original_value - epsilon

        p2, _ = small_model.forward(X_small)

        loss2 = small_model.loss(p2, y_small)

        parameter[index] = original_value

        numerical_gradient = (
            loss1 - loss2
        ) / (2 * epsilon)

        analytical_gradient = analytical_grads[
            key
        ][index]

        relative_error = abs(
            numerical_gradient - analytical_gradient
        ) / max(
            1e-8,
            abs(numerical_gradient)
            + abs(analytical_gradient)
        )

        gradient_errors.append(relative_error)

        print(
            f"{key} {index}: "
            f"Numerical={numerical_gradient:.8f}, "
            f"Analytical={analytical_gradient:.8f}, "
            f"Error={relative_error:.8e}"
        )

max_error = max(gradient_errors)

print("\nMaximum relative gradient error:", max_error)

if max_error < 1e-5:
    print("GRADIENT VERIFICATION PASSED!")
else:
    print("GRADIENT VERIFICATION FAILED!")
    raise RuntimeError(
        "Check the BPTT gradient implementation."
    )


# ============================================================
# 6. MODEL TRAINING
# ============================================================

print("\n" + "=" * 60)
print("RNN MODEL TRAINING")
print("=" * 60)

np.random.seed(42)

model = SimpleRNN(
    INPUT_SIZE,
    HIDDEN_SIZE,
    OUTPUT_SIZE
)

train_losses = []
val_losses = []

train_accuracies = []
val_accuracies = []

best_val_accuracy = -1
best_params = None

epochs_without_improvement = 0

for epoch in range(EPOCHS):

    indices = np.random.permutation(
        len(X_train)
    )

    for start in range(0, len(X_train), BATCH_SIZE):

        batch_indices = indices[
            start:start + BATCH_SIZE
        ]

        xb = X_train[batch_indices]
        yb = y_train[batch_indices]

        # Forward propagation
        probabilities, cache = model.forward(xb)

        # Backward propagation
        grads = model.backward(cache, yb)

        # Gradient clipping
        for key in grads:

            grads[key] = np.clip(
                grads[key], -5, 5
            )

        # Update parameters
        model.update(grads)

    # Training evaluation
    train_probabilities, _ = model.forward(X_train)

    train_loss = model.loss(
        train_probabilities, y_train
    )

    train_predictions = np.argmax(
        train_probabilities, axis=1
    )

    train_accuracy = np.mean(
        train_predictions == y_train
    )

    # Validation evaluation
    val_probabilities, _ = model.forward(X_val)

    val_loss = model.loss(
        val_probabilities, y_val
    )

    val_predictions = np.argmax(
        val_probabilities, axis=1
    )

    val_accuracy = np.mean(
        val_predictions == y_val
    )

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    train_accuracies.append(train_accuracy)
    val_accuracies.append(val_accuracy)

    # Save best validation model
    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        best_params = {
            key: value.copy()
            for key, value in model.params.items()
        }

        epochs_without_improvement = 0

    else:

        epochs_without_improvement += 1

    print(
        f"Epoch {epoch + 1:03d}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Accuracy: {train_accuracy * 100:.2f}% | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy * 100:.2f}%"
    )

    # Early stopping
    if epochs_without_improvement >= PATIENCE:

        print("\nEarly stopping activated.")

        break


# Restore best validation parameters
model.params = best_params

print("\nTraining completed successfully!")


# ============================================================
# 7. TEST SET EVALUATION
# ============================================================

print("\n" + "=" * 60)
print("FINAL MODEL EVALUATION")
print("=" * 60)

test_predictions = model.predict(X_test)

test_accuracy = np.mean(
    test_predictions == y_test
)

print(
    f"Best Validation Accuracy: "
    f"{best_val_accuracy * 100:.2f}%"
)

print(
    f"Test Accuracy: {test_accuracy * 100:.2f}%"
)

print("\nClassification Report:\n")

report = classification_report(
    y_test,
    test_predictions,
    labels=np.arange(10),
    target_names=[str(i) for i in range(10)],
    zero_division=0
)

print(report)

with open(
    os.path.join(RESULTS_DIR, "classification_report.txt"),
    "w"
) as file:

    file.write(report)


# ============================================================
# 8. SAVE MODEL AND TRAINING HISTORY
# ============================================================

np.savez(
    os.path.join(RESULTS_DIR, "rnn_model.npz"),
    **model.params
)

np.savez(
    os.path.join(RESULTS_DIR, "training_history.npz"),
    train_losses=train_losses,
    val_losses=val_losses,
    train_accuracies=train_accuracies,
    val_accuracies=val_accuracies
)

print("Model and training history saved.")


# ============================================================
# 9. TRAINING LOSS VISUALIZATION
# ============================================================

plt.figure(figsize=(10, 5))

plt.plot(
    train_losses,
    label="Training Loss"
)

plt.plot(
    val_losses,
    label="Validation Loss"
)

plt.title("RNN Training and Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Cross-Entropy Loss")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(VIS_DIR, "training_loss.png"),
    dpi=300
)

plt.show()


# ============================================================
# 10. TRAINING ACCURACY VISUALIZATION
# ============================================================

plt.figure(figsize=(10, 5))

plt.plot(
    np.array(train_accuracies) * 100,
    label="Training Accuracy"
)

plt.plot(
    np.array(val_accuracies) * 100,
    label="Validation Accuracy"
)

plt.title("RNN Training and Validation Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(VIS_DIR, "training_accuracy.png"),
    dpi=300
)

plt.show()


# ============================================================
# 11. CONFUSION MATRIX
# ============================================================

cm = confusion_matrix(
    y_test,
    test_predictions,
    labels=np.arange(10)
)

fig, ax = plt.subplots(figsize=(9, 8))

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=np.arange(10)
)

display.plot(
    cmap="Blues",
    ax=ax,
    colorbar=False
)

plt.title("RNN Spoken Digit Confusion Matrix")

plt.tight_layout()

plt.savefig(
    os.path.join(VIS_DIR, "confusion_matrix.png"),
    dpi=300
)

plt.show()


# ============================================================
# 12. HIDDEN STATE EVOLUTION VISUALIZATION
# ============================================================

sample = X_test[0:1]

_, cache = model.forward(sample)

X_sample, hidden_states, pooled_hidden, probabilities = cache

hidden_matrix = np.array([
    state[0] for state in hidden_states
])

plt.figure(figsize=(12, 6))

plt.imshow(
    hidden_matrix.T,
    aspect="auto",
    cmap="viridis",
    origin="lower"
)

plt.colorbar(
    label="Hidden State Activation"
)

plt.xlabel("Time Step")
plt.ylabel("Hidden Neuron")

plt.title("RNN Hidden-State Evolution")

plt.tight_layout()

plt.savefig(
    os.path.join(VIS_DIR, "hidden_state_evolution.png"),
    dpi=300
)

plt.show()


# ============================================================
# 13. SAMPLE PREDICTION
# ============================================================

print("\nSample Spoken Digit Predictions:")

for i in range(min(10, len(X_test))):

    print(
        f"Sample {i + 1}: "
        f"Actual Digit = {y_test[i]}, "
        f"Predicted Digit = {test_predictions[i]}"
    )


# ============================================================
# 14. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("QUESTION 4 EXECUTION COMPLETED")
print("=" * 60)

print("Architecture: Simple Vanilla RNN")
print("Input features:", INPUT_SIZE)
print("Hidden units:", HIDDEN_SIZE)
print("Output classes:", OUTPUT_SIZE)

print("Backpropagation Through Time: Implemented")
print("Temporal Mean Pooling: Implemented")
print("Numerical Gradient Verification: Passed")

print(
    f"Best Validation Accuracy: "
    f"{best_val_accuracy * 100:.2f}%"
)

print(
    f"Final Test Accuracy: "
    f"{test_accuracy * 100:.2f}%"
)

print("\nResults directory:", RESULTS_DIR)
print("Visualizations directory:", VIS_DIR)

print("\nAll operations completed.")

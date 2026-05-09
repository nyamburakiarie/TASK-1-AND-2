# ============================================================
# CCS 2226 Foundations of AI - 2026
# Task One: MNIST Dataset - Digit Recognition (0-9)
# Framework: TensorFlow / Keras
# ============================================================

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# STEP 1: Download and Load the MNIST Dataset
# ============================================================
# MNIST is built into Keras — no manual download needed.
# It contains 70,000 grayscale images (28x28 pixels) of
# handwritten digits (0–9):
#   - 60,000 training images
#   - 10,000 test images

print("=" * 55)
print("  CCS 2226 - Task 1: MNIST Digit Classification")
print("=" * 55)

print("\n[1/5] Loading MNIST dataset...")
(x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()

print(f"  Training samples : {x_train.shape[0]}")
print(f"  Test samples     : {x_test.shape[0]}")
print(f"  Image shape      : {x_train.shape[1:]}  (height x width)")
print(f"  Pixel range      : {x_train.min()} – {x_train.max()}")
print(f"  Classes          : {np.unique(y_train)}  (digits 0–9)")

# ============================================================
# STEP 2: Pre-process the Data
# ============================================================
# Normalise pixel values from [0, 255] → [0.0, 1.0]
# This helps gradient descent converge faster and stably.

print("\n[2/5] Pre-processing data...")

x_train = x_train.astype("float32") / 255.0
x_test  = x_test.astype("float32")  / 255.0

# Flatten each 28×28 image into a 784-element vector
# (required by the Dense/fully-connected layers below)
x_train_flat = x_train.reshape(-1, 28 * 28)   # shape: (60000, 784)
x_test_flat  = x_test.reshape(-1, 28 * 28)    # shape: (10000, 784)

print(f"  Normalised pixel range : 0.0 – 1.0")
print(f"  Flattened input shape  : {x_train_flat.shape}")

# ============================================================
# STEP 3: Visualise Sample Images (saved to file)
# ============================================================

print("\n[3/5] Saving sample digit images → mnist_samples.png ...")

fig, axes = plt.subplots(2, 10, figsize=(18, 4))
fig.suptitle("MNIST Sample Images – One per Digit (0–9)", fontsize=14, fontweight="bold")

for digit in range(10):
    # Grab first occurrence of each digit from training set
    idx = np.where(y_train == digit)[0][0]
    for row in range(2):
        ax = axes[row, digit]
        if row == 0:
            ax.imshow(x_train[idx], cmap="gray")
            ax.set_title(f"Label: {digit}", fontsize=9)
        else:
            # Show another example of the same digit
            idx2 = np.where(y_train == digit)[0][5]
            ax.imshow(x_train[idx2], cmap="gray")
        ax.axis("off")

plt.tight_layout()
plt.savefig("mnist_samples.png", dpi=120)
plt.close()
print("  → Saved: mnist_samples.png")

# ============================================================
# STEP 4: Build the Neural Network Model
# ============================================================
# Architecture:
#   Input  →  784 neurons  (flattened 28×28 image)
#   Dense  →  256 neurons  (ReLU activation)
#   Dropout → 30%          (regularisation to prevent overfitting)
#   Dense  →  128 neurons  (ReLU activation)
#   Dropout → 20%
#   Output →  10 neurons   (Softmax – one score per digit class)

print("\n[4/5] Building the model...")

model = keras.Sequential(
    [
        # Input layer — declare shape explicitly for clarity
        keras.Input(shape=(784,), name="input_layer"),

        # Hidden layer 1
        layers.Dense(256, activation="relu", name="hidden_layer_1"),
        layers.Dropout(0.3, name="dropout_1"),

        # Hidden layer 2
        layers.Dense(128, activation="relu", name="hidden_layer_2"),
        layers.Dropout(0.2, name="dropout_2"),

        # Output layer — 10 classes, softmax → probability distribution
        layers.Dense(10, activation="softmax", name="output_layer"),
    ],
    name="MNIST_Digit_Classifier",
)

# Compile: choose optimiser, loss, and evaluation metric
model.compile(
    optimizer="adam",                          # Adaptive learning rate
    loss="sparse_categorical_crossentropy",    # Labels are integers (not one-hot)
    metrics=["accuracy"],
)

model.summary()

# ============================================================
# STEP 5: Train the Model
# ============================================================

print("\n[5/5] Training the model...")

history = model.fit(
    x_train_flat,
    y_train,
    epochs=10,           # Number of full passes over the training data
    batch_size=128,      # Samples processed before weights are updated
    validation_split=0.1,  # Reserve 10% of training data for validation
    verbose=1,
)

# ============================================================
# STEP 6: Evaluate on the Test Set
# ============================================================

print("\n--- Evaluation on Test Set ---")
test_loss, test_accuracy = model.evaluate(x_test_flat, y_test, verbose=0)
print(f"  Test Loss     : {test_loss:.4f}")
print(f"  Test Accuracy : {test_accuracy * 100:.2f}%")

# ============================================================
# STEP 7: Plot Training History
# ============================================================

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("MNIST Model – Training History", fontsize=14, fontweight="bold")

epochs_range = range(1, len(history.history["accuracy"]) + 1)

# Accuracy plot
ax1.plot(epochs_range, history.history["accuracy"],     label="Train Accuracy",      color="steelblue",  linewidth=2)
ax1.plot(epochs_range, history.history["val_accuracy"], label="Validation Accuracy", color="darkorange", linewidth=2, linestyle="--")
ax1.set_title("Accuracy over Epochs")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Accuracy")
ax1.legend()
ax1.grid(True, alpha=0.3)

# Loss plot
ax2.plot(epochs_range, history.history["loss"],     label="Train Loss",      color="steelblue",  linewidth=2)
ax2.plot(epochs_range, history.history["val_loss"], label="Validation Loss", color="darkorange", linewidth=2, linestyle="--")
ax2.set_title("Loss over Epochs")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Loss")
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("mnist_training_history.png", dpi=120)
plt.close()
print("\n  → Saved: mnist_training_history.png")

# ============================================================
# STEP 8: Predict on Sample Test Images
# ============================================================

print("\n--- Sample Predictions ---")

predictions = model.predict(x_test_flat[:10], verbose=0)

fig, axes = plt.subplots(2, 5, figsize=(14, 6))
fig.suptitle("Model Predictions on 10 Test Images", fontsize=14, fontweight="bold")

for i, ax in enumerate(axes.flatten()):
    predicted_label = np.argmax(predictions[i])
    true_label      = y_test[i]
    confidence      = predictions[i][predicted_label] * 100

    ax.imshow(x_test[i], cmap="gray")
    color = "green" if predicted_label == true_label else "red"
    ax.set_title(
        f"Pred: {predicted_label}  True: {true_label}\n{confidence:.1f}% conf",
        color=color, fontsize=9,
    )
    ax.axis("off")
    print(f"  Image {i+1:2d} → Predicted: {predicted_label}  |  True: {true_label}  |  Confidence: {confidence:.2f}%")

plt.tight_layout()
plt.savefig("mnist_predictions.png", dpi=120)
plt.close()
print("\n  → Saved: mnist_predictions.png")

# ============================================================
# STEP 9: Save the Trained Model
# ============================================================

model.save("mnist_model.keras")
print("\n  → Model saved: mnist_model.keras")

print("\n" + "=" * 55)
print("  Task 1 Complete!")
print(f"  Final Test Accuracy: {test_accuracy * 100:.2f}%")
print("=" * 55)

"""
Deep Learning Lab - CNN on CIFAR-10
Complete Assignment - Parts 1 to 5

Dataset: CIFAR-10
Training: 10,000 images
Validation: 2,000 images
Testing: 2,000 images
Model: Convolutional Neural Network
"""

# ============================================================
# IMPORT LIBRARIES
# ============================================================

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from huggingface_hub import model_info
from sklearn.metrics import confusion_matrix, classification_report


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_SEED = 42
BATCH_SIZE = 64
NUM_EPOCHS = 10
LEARNING_RATE = 0.001

TRAIN_MODEL = True

MODEL_PATH = "cnn_cifar10.pth"

CLASS_NAMES = [
    "Airplane", "Automobile", "Bird", "Cat", "Deer",
    "Dog", "Frog", "Horse", "Ship", "Truck"
]

torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# ============================================================
# PART 1: HUGGING FACE HUB, DATASETS AND MODEL CARDS
# ============================================================

print("\n========== PART 1: HUGGING FACE EXPLORATION ==========")

# Load CIFAR-10 dataset
dataset = load_dataset("uoft-cs/cifar10")

print("\nDataset information:")
print(dataset)

print("\nAvailable splits:")
print(dataset.keys())

print("\nTraining images:", len(dataset["train"]))
print("Testing images:", len(dataset["test"]))

# Display CIFAR-10 class names
print("\nCIFAR-10 Classes:")

for index, name in enumerate(CLASS_NAMES):
    print(index, ":", name)

# Display one sample image
sample = dataset["train"][0]

plt.figure(figsize=(4, 4))
plt.imshow(sample["img"])
plt.title("Sample CIFAR-10 Image: " +
          CLASS_NAMES[sample["label"]])
plt.axis("off")
plt.show()

# Explore Hugging Face model card
print("\nExploring Hugging Face Model Card...")

try:
    info = model_info("google/vit-base-patch16-224")

    print("Model ID:", info.id)
    print("Model Author:", info.author)
    print("Model Library:", info.library_name)
    print("Model Tags:", info.tags[:10])

except Exception as error:
    print("Model card information unavailable:", error)


# ============================================================
# PART 2: NUMPY CONVOLUTION AND MAX POOLING
# ============================================================

print("\n========== PART 2: CONVOLUTION AND MAX POOLING ==========")

# Input image matrix
image = np.array([
    [1, 2, 3, 4, 5],
    [6, 7, 8, 9, 10],
    [11, 12, 13, 14, 15],
    [16, 17, 18, 19, 20],
    [21, 22, 23, 24, 25]
])

# 3x3 convolution kernel
kernel = np.array([
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1]
])


def convolution(image, kernel):

    image_h, image_w = image.shape
    kernel_h, kernel_w = kernel.shape

    output_h = image_h - kernel_h + 1
    output_w = image_w - kernel_w + 1

    output = np.zeros((output_h, output_w))

    for i in range(output_h):
        for j in range(output_w):

            region = image[
                i:i + kernel_h,
                j:j + kernel_w
            ]

            output[i, j] = np.sum(region * kernel)

    return output


convolution_result = convolution(image, kernel)

print("\nInput Image:")
print(image)

print("\nConvolution Result:")
print(convolution_result)


# Max Pooling Implementation

def max_pooling(image, pool_size=2, stride=2):

    image_h, image_w = image.shape

    output_h = (image_h - pool_size) // stride + 1
    output_w = (image_w - pool_size) // stride + 1

    output = np.zeros((output_h, output_w))

    for i in range(output_h):
        for j in range(output_w):

            region = image[
                i * stride:i * stride + pool_size,
                j * stride:j * stride + pool_size
            ]

            output[i, j] = np.max(region)

    return output


test_image = np.array([
    [1, 3, 2, 4],
    [5, 6, 1, 2],
    [7, 8, 3, 4],
    [2, 1, 5, 6]
])

pooling_result = max_pooling(test_image)

print("\nMax Pooling Input:")
print(test_image)

print("\nMax Pooling Result:")
print(pooling_result)


# ============================================================
# PART 3: KERNEL SIZE, STRIDE, PADDING AND OUTPUT DIMENSIONS
# ============================================================

print("\n========== PART 3: OUTPUT DIMENSIONS ==========")


def output_size(input_size, kernel_size, stride, padding):

    output = (
        input_size + 2 * padding - kernel_size
    ) // stride + 1

    return output


print("\nExample 1 - Stride 1, Padding 0:")
print(output_size(5, 3, 1, 0))

print("\nExample 2 - Stride 2, Padding 0:")
print(output_size(5, 3, 2, 0))

print("\nExample 3 - Stride 1, Padding 1:")
print(output_size(5, 3, 1, 1))

print("\nOutput Dimension Formula:")
print("O = floor((N + 2P - K) / S) + 1")


# ============================================================
# PART 4: CIFAR-10 DATASET PREPARATION
# ============================================================

print("\n========== PART 4: DATASET PREPARATION ==========")


# Shuffle and create dataset subsets
shuffled_train = dataset["train"].shuffle(
    seed=RANDOM_SEED
)

train_subset = shuffled_train.select(range(10000))

val_subset = shuffled_train.select(
    range(10000, 12000)
)

test_subset = dataset["test"].shuffle(
    seed=RANDOM_SEED
).select(range(2000))


print("\nDataset Split:")
print("Training Images:", len(train_subset))
print("Validation Images:", len(val_subset))
print("Testing Images:", len(test_subset))


# Custom PyTorch Dataset

class CIFAR10TorchDataset(Dataset):

    def __init__(self, hf_dataset):
        self.dataset = hf_dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):

        item = self.dataset[index]

        # Convert PIL image to NumPy array
        image = np.array(
            item["img"].convert("RGB"),
            dtype=np.float32
        ) / 255.0

        # Convert HWC to CHW
        image = torch.from_numpy(
            image.transpose(2, 0, 1)
        )

        # Normalize image
        image = (image - 0.5) / 0.5

        label = torch.tensor(
            item["label"],
            dtype=torch.long
        )

        return image, label


train_data = CIFAR10TorchDataset(train_subset)
val_data = CIFAR10TorchDataset(val_subset)
test_data = CIFAR10TorchDataset(test_subset)


train_loader = DataLoader(
    train_data,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_data,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_data,
    batch_size=BATCH_SIZE,
    shuffle=False
)


print("\nDataLoader Information:")
print("Training Batches:", len(train_loader))
print("Validation Batches:", len(val_loader))
print("Testing Batches:", len(test_loader))


# ============================================================
# PART 5: CNN MODEL IMPLEMENTATION
# ============================================================

print("\n========== PART 5: CNN MODEL ==========")


class CIFAR10_CNN(nn.Module):

    def __init__(self):

        super(CIFAR10_CNN, self).__init__()

        self.conv1 = nn.Conv2d(
            3, 32, kernel_size=3, padding=1
        )

        self.conv2 = nn.Conv2d(
            32, 64, kernel_size=3, padding=1
        )

        self.pool = nn.MaxPool2d(2, 2)

        self.fc1 = nn.Linear(64 * 8 * 8, 128)

        self.fc2 = nn.Linear(128, 10)

    def forward(self, x):

        x = self.pool(F.relu(self.conv1(x)))

        x = self.pool(F.relu(self.conv2(x)))

        x = x.view(x.size(0), -1)

        x = F.relu(self.fc1(x))

        x = self.fc2(x)

        return x


model = CIFAR10_CNN().to(device)

print(model)


# ============================================================
# LOSS FUNCTION AND OPTIMIZER
# ============================================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("\nLoss Function:", criterion)
print("Optimizer: Adam")
print("Learning Rate:", LEARNING_RATE)


# ============================================================
# TRAINING AND VALIDATION
# ============================================================

train_losses = []
val_losses = []

train_accuracies = []
val_accuracies = []


if TRAIN_MODEL:

    print("\n========== CNN TRAINING STARTED ==========")

    for epoch in range(NUM_EPOCHS):

        model.train()

        running_loss = 0.0
        correct = 0
        total = 0

        # Training phase
        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            running_loss += loss.item()

            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)

            correct += (
                predicted == labels
            ).sum().item()

        epoch_train_loss = (
            running_loss / len(train_loader)
        )

        epoch_train_acc = (
            100 * correct / total
        )

        # Validation phase
        model.eval()

        val_running_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():

            for images, labels in val_loader:

                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)

                loss = criterion(outputs, labels)

                val_running_loss += loss.item()

                _, predicted = torch.max(outputs, 1)

                val_total += labels.size(0)

                val_correct += (
                    predicted == labels
                ).sum().item()

        epoch_val_loss = (
            val_running_loss / len(val_loader)
        )

        epoch_val_acc = (
            100 * val_correct / val_total
        )

        # Store metrics
        train_losses.append(epoch_train_loss)
        val_losses.append(epoch_val_loss)

        train_accuracies.append(epoch_train_acc)
        val_accuracies.append(epoch_val_acc)

        print(f"\nEpoch [{epoch + 1}/{NUM_EPOCHS}]")

        print(
            f"Training Loss: {epoch_train_loss:.4f} | "
            f"Training Accuracy: {epoch_train_acc:.2f}%"
        )

        print(
            f"Validation Loss: {epoch_val_loss:.4f} | "
            f"Validation Accuracy: {epoch_val_acc:.2f}%"
        )

        print("-" * 50)

    # Save trained model
    torch.save(model.state_dict(), MODEL_PATH)

    print("\nModel saved successfully:", MODEL_PATH)

else:

    # Load an existing trained model
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    model.load_state_dict(
        torch.load(MODEL_PATH, map_location=device)
    )

    print("\nExisting trained model loaded.")


# ============================================================
# TEST DATASET EVALUATION
# ============================================================

print("\n========== TEST DATASET EVALUATION ==========")

model.eval()

test_loss = 0.0
correct = 0
total = 0

all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels in test_loader:

        images = images.to(device)
        labels = labels.to(device)

        outputs = model(images)

        loss = criterion(outputs, labels)

        test_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)

        correct += (
            predicted == labels
        ).sum().item()

        all_predictions.extend(
            predicted.cpu().numpy()
        )

        all_labels.extend(
            labels.cpu().numpy()
        )


test_accuracy = 100 * correct / total

test_loss = test_loss / len(test_loader)

print("\nTest Loss:", round(test_loss, 4))

print("Test Accuracy:", round(test_accuracy, 2), "%")

print("Correct Predictions:", correct, "/", total)


# ============================================================
# LEARNING CURVES
# ============================================================

if TRAIN_MODEL:

    print("\n========== LEARNING CURVES ==========")

    epochs = range(1, NUM_EPOCHS + 1)

    # Loss graph
    plt.figure(figsize=(10, 5))

    plt.plot(
        epochs,
        train_losses,
        marker="o",
        label="Training Loss"
    )

    plt.plot(
        epochs,
        val_losses,
        marker="o",
        label="Validation Loss"
    )

    plt.title("Training and Validation Loss")

    plt.xlabel("Epochs")
    plt.ylabel("Loss")

    plt.legend()
    plt.grid(True)

    plt.savefig("loss_curve.png")
    plt.show()

    # Accuracy graph
    plt.figure(figsize=(10, 5))

    plt.plot(
        epochs,
        train_accuracies,
        marker="o",
        label="Training Accuracy"
    )

    plt.plot(
        epochs,
        val_accuracies,
        marker="o",
        label="Validation Accuracy"
    )

    plt.title("Training and Validation Accuracy")

    plt.xlabel("Epochs")
    plt.ylabel("Accuracy (%)")

    plt.legend()
    plt.grid(True)

    plt.savefig("accuracy_curve.png")
    plt.show()


# ============================================================
# CONFUSION MATRIX AND CLASSIFICATION REPORT
# ============================================================

print("\n========== CONFUSION MATRIX ==========")

cm = confusion_matrix(
    all_labels,
    all_predictions
)

plt.figure(figsize=(12, 9))

plt.imshow(cm, interpolation="nearest", cmap="Blues")

plt.title("CNN Confusion Matrix - CIFAR-10")

plt.colorbar()

tick_marks = np.arange(len(CLASS_NAMES))

plt.xticks(
    tick_marks,
    CLASS_NAMES,
    rotation=45
)

plt.yticks(
    tick_marks,
    CLASS_NAMES
)

plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")

# Display values in matrix
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):

        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center",
            color="black"
        )

plt.tight_layout()

plt.savefig("confusion_matrix.png")

plt.show()


print("\nClassification Report:")

print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=CLASS_NAMES
    )
)


# ============================================================
# SAMPLE IMAGE PREDICTIONS
# ============================================================

print("\n========== SAMPLE PREDICTIONS ==========")

images, labels = next(iter(test_loader))

images = images.to(device)

model.eval()

with torch.no_grad():

    outputs = model(images)

    _, predictions = torch.max(outputs, 1)


plt.figure(figsize=(14, 7))

for i in range(8):

    image = images[i].cpu()

    # Reverse normalization
    image = image * 0.5 + 0.5

    image = image.permute(1, 2, 0)

    actual = CLASS_NAMES[labels[i].item()]

    predicted = CLASS_NAMES[
        predictions[i].item()
    ]

    plt.subplot(2, 4, i + 1)

    plt.imshow(image)

    plt.title(
        f"Actual: {actual}\nPredicted: {predicted}",
        color="green" if actual == predicted else "red"
    )

    plt.axis("off")

plt.tight_layout()

plt.savefig("sample_predictions.png")

plt.show()


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n========== FINAL PROJECT SUMMARY ==========")

print("Dataset: CIFAR-10")

print("Training Images:", len(train_data))

print("Validation Images:", len(val_data))

print("Testing Images:", len(test_data))

print("CNN Epochs:", NUM_EPOCHS if TRAIN_MODEL else "Loaded model")

print("Test Accuracy:", round(test_accuracy, 2), "%")

print("Model File:", MODEL_PATH)

print("\nDeep Learning Lab Assignment Completed!")

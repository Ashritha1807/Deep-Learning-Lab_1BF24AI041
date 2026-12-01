
# ============================================================
# QUESTION 4: RNN AND SPOKEN DIGIT CLASSIFICATION
# PART 1: MFCC DATASET PREPARATION
# Dataset: Free Spoken Digit Dataset (FSDD)
# ============================================================

import os
import glob
import numpy as np
import librosa
import librosa.display
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

# ============================================================
# 1. DATASET PATH CONFIGURATION
# ============================================================

DATASET_PATH = r"C:\Users\ashri\Downloads\free-spoken-digit-dataset-master\free-spoken-digit-dataset-master\recordings"

BASE_PATH = os.path.dirname(os.path.abspath(__file__))

OUTPUT_PATH = os.path.join(BASE_PATH, "data")
VISUAL_PATH = os.path.join(BASE_PATH, "visualizations")

os.makedirs(OUTPUT_PATH, exist_ok=True)
os.makedirs(VISUAL_PATH, exist_ok=True)

# ============================================================
# 2. MFCC PARAMETERS
# ============================================================

SAMPLE_RATE = 8000
N_MFCC = 13
MAX_FRAMES = 100

print("=" * 60)
print("RNN SPOKEN DIGIT CLASSIFICATION")
print("MFCC DATASET PREPARATION")
print("=" * 60)

# ============================================================
# 3. CHECK DATASET DIRECTORY
# ============================================================

if not os.path.isdir(DATASET_PATH):
    raise FileNotFoundError(
        f"Dataset folder not found:\n{DATASET_PATH}"
    )

audio_files = sorted(
    glob.glob(os.path.join(DATASET_PATH, "*.wav"))
)

print("\nTotal audio files found:", len(audio_files))

if len(audio_files) == 0:
    raise FileNotFoundError(
        "No WAV recordings found inside the recordings folder."
    )

# ============================================================
# 4. EXTRACT MFCC FEATURES
# ============================================================

train_features = []
train_labels = []

test_features = []
test_labels = []

processed = 0
skipped = 0

for index, file_path in enumerate(audio_files):

    filename = os.path.basename(file_path)

    try:
        # Extract digit and recording number
        parts = filename.replace(".wav", "").split("_")

        if len(parts) != 3:
            skipped += 1
            continue

        digit = int(parts[0])
        recording_index = int(parts[2])

        if digit not in range(10):
            skipped += 1
            continue

        # Load audio
        audio, sr = librosa.load(
            file_path,
            sr=SAMPLE_RATE,
            mono=True
        )

        # Extract MFCC features
        mfcc = librosa.feature.mfcc(
            y=audio,
            sr=sr,
            n_mfcc=N_MFCC,
            n_fft=256,
            hop_length=128
        )

        # Shape: (time_steps, 13)
        mfcc = mfcc.T

        # Normalize individual recording
        mean = np.mean(mfcc, axis=0, keepdims=True)
        std = np.std(mfcc, axis=0, keepdims=True)

        mfcc = (mfcc - mean) / (std + 1e-6)

        # Pad or truncate sequence
        padded = np.zeros(
            (MAX_FRAMES, N_MFCC),
            dtype=np.float32
        )

        length = min(len(mfcc), MAX_FRAMES)

        padded[:length] = mfcc[:length]

        # Official FSDD split:
        # Recording indices 0-4: test
        # Recording indices 5-49: training

        if recording_index <= 4:
            test_features.append(padded)
            test_labels.append(digit)

        else:
            train_features.append(padded)
            train_labels.append(digit)

        processed += 1

        if (index + 1) % 300 == 0:
            print(
                f"Processed {index + 1}/{len(audio_files)} recordings"
            )

    except Exception as error:
        skipped += 1
        print(f"Skipped {filename}: {error}")

# ============================================================
# 5. CONVERT TO NUMPY ARRAYS
# ============================================================

X_train_all = np.asarray(
    train_features,
    dtype=np.float32
)

y_train_all = np.asarray(
    train_labels,
    dtype=np.int64
)

X_test = np.asarray(
    test_features,
    dtype=np.float32
)

y_test = np.asarray(
    test_labels,
    dtype=np.int64
)

if len(X_train_all) == 0 or len(X_test) == 0:
    raise ValueError(
        "Training or testing data is empty. Check the dataset filenames."
    )

# ============================================================
# 6. CREATE VALIDATION DATA
# ============================================================

X_train, X_val, y_train, y_val = train_test_split(
    X_train_all,
    y_train_all,
    test_size=0.10,
    random_state=42,
    stratify=y_train_all
)

# ============================================================
# 7. SAVE MFCC DATASET
# ============================================================

dataset_file = os.path.join(
    OUTPUT_PATH,
    "mfcc_dataset.npz"
)

np.savez_compressed(
    dataset_file,
    X_train=X_train,
    y_train=y_train,
    X_val=X_val,
    y_val=y_val,
    X_test=X_test,
    y_test=y_test
)

# ============================================================
# 8. DISPLAY DATASET INFORMATION
# ============================================================

print("\n" + "=" * 60)
print("DATASET PREPARATION COMPLETED")
print("=" * 60)

print("\nTotal processed recordings:", processed)
print("Skipped recordings:", skipped)

print("\nTraining data:", X_train.shape)
print("Training labels:", y_train.shape)

print("\nValidation data:", X_val.shape)
print("Validation labels:", y_val.shape)

print("\nTesting data:", X_test.shape)
print("Testing labels:", y_test.shape)

print("\nNumber of digit classes:", len(np.unique(y_train)))

print("\nDataset saved at:")
print(dataset_file)

# ============================================================
# 9. MFCC VISUALIZATION
# ============================================================

plt.figure(figsize=(12, 5))

plt.imshow(
    X_train[0].T,
    aspect="auto",
    origin="lower",
    cmap="viridis"
)

plt.title(
    f"MFCC Features - Digit {y_train[0]}"
)

plt.xlabel("Time Frames")
plt.ylabel("MFCC Coefficients")

plt.colorbar(label="Normalized MFCC")

plt.tight_layout()

plt.savefig(
    os.path.join(VISUAL_PATH, "mfcc_visualization.png"),
    dpi=300
)

plt.show()

# ============================================================
# 10. AUDIO WAVEFORM VISUALIZATION
# ============================================================

sample_audio, sr = librosa.load(
    audio_files[0],
    sr=SAMPLE_RATE
)

plt.figure(figsize=(12, 4))

librosa.display.waveshow(
    sample_audio,
    sr=sr
)

plt.title("Spoken Digit Audio Waveform")
plt.xlabel("Time (seconds)")
plt.ylabel("Amplitude")

plt.tight_layout()

plt.savefig(
    os.path.join(VISUAL_PATH, "audio_waveform.png"),
    dpi=300
)

plt.show()

# ============================================================
# 11. DIGIT CLASS DISTRIBUTION
# ============================================================

digits, counts = np.unique(
    y_train_all,
    return_counts=True
)

plt.figure(figsize=(9, 5))

plt.bar(digits, counts)

plt.xticks(range(10))

plt.title("Training Dataset - Digit Distribution")
plt.xlabel("Digit")
plt.ylabel("Number of Recordings")

plt.tight_layout()

plt.savefig(
    os.path.join(VISUAL_PATH, "class_distribution.png"),
    dpi=300
)

plt.show()

# ============================================================
# 12. FINAL STATUS
# ============================================================

print("\nAll MFCC features extracted successfully!")
print("All visualizations saved successfully!")
print("Ready for NumPy RNN implementation.")

print("=" * 60)

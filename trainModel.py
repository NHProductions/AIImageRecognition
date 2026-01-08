import os
import numpy as np
import tensorflow as tf

# -----------------------------
# Configuration
# -----------------------------
IMG_SIZE = 64
BATCH = 32
DATASET_DIR = "C:\\Users\\Gabri\\OneDrive\\Desktop\\Glados\\dataset"
CATEGORIES = [
    "red", "pink", "purple", "blue", "cyan", "green",
    "yellow", "orange", "black", "white", "gray"
]
NUM_CLASSES = len(CATEGORIES)
NUM_PER_CLASS = 1024  # matches dataset generation

# -----------------------------
# Load HSV dataset
# -----------------------------
def load_hsv_dataset():
    X, y = [], []

    for idx, category in enumerate(CATEGORIES):
        folder = os.path.join(DATASET_DIR, category)
        files = [f for f in os.listdir(folder) if f.endswith(".npy")]

        for f in files:
            img = np.load(os.path.join(folder, f))  # shape: (IMG_SIZE, IMG_SIZE, 3)
            X.append(img)
            label = np.zeros(NUM_CLASSES, dtype=np.float32)
            label[idx] = 1.0  # one-hot encoding
            y.append(label)

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)
    return X, y
print("Loading HSV Dataset");
X, y = load_hsv_dataset()
print("Shuffling Dataset")
# Shuffle dataset
perm = np.random.permutation(len(X))
X, y = X[perm], y[perm]
print("Splitting into training & Validation sets")
# Split into training and validation (80/20)
split_idx = int(len(X) * 0.8)
X_train, X_val = X[:split_idx], X[split_idx:]
y_train, y_val = y[:split_idx], y[split_idx:]
print("Creating tensorflow datasets")
# -----------------------------
# Create TensorFlow datasets
# -----------------------------
train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train)).shuffle(4096).batch(BATCH)
val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(BATCH)
print("Making CNN model")
# -----------------------------
# Build CNN model
# -----------------------------
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),

    tf.keras.layers.Conv2D(32, (3,3), activation='relu', padding='same'),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.BatchNormalization(),

    tf.keras.layers.Conv2D(64, (3,3), activation='relu', padding='same'),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.BatchNormalization(),

    tf.keras.layers.Conv2D(128, (3,3), activation='relu', padding='same'),
    tf.keras.layers.MaxPooling2D(2,2),
    tf.keras.layers.BatchNormalization(),

    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(NUM_CLASSES, activation='softmax')
])
print("Compiling model")
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()
print("Training Model")
# -----------------------------
# Train model with EarlyStopping
# -----------------------------
from tensorflow.keras.callbacks import EarlyStopping

early_stop = EarlyStopping(
    monitor='val_accuracy',
    patience=3,
    restore_best_weights=True
)

history = model.fit(
    train_ds,
    epochs=15,
    validation_data=val_ds,
    callbacks=[early_stop]
)

# -----------------------------
# Save trained model
# -----------------------------
model.save("glados_hsv.keras")
print("Done!")

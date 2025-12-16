"""
DeepFake Detection Model Training Script
This script fine-tunes the existing model with new training data
"""

import os
import json
import numpy as np
import tensorflow as tf
import cv2
from tensorflow import keras
import glob
import random

# Define constants (matching app.py)
IMG_SIZE = 224
MAX_SEQ_LENGTH = 20
NUM_FEATURES = 2048

# Paths - Multiple datasets
DATASET1_PATH = './dataset/dataset/train_sample_videos'
DATASET2_PATH = './dataset/Dataset2/train_sample_videos-20251120T040916Z-1-001/train_sample_videos'
MODEL_PATH = './model/model/deepfake_video_model.h5'
UPDATED_MODEL_PATH = './model/model/deepfake_video_model_improved.h5'

print("=" * 50)
print("DeepFake Detection - Model Training")
print("=" * 50)

# Load metadata from both datasets
all_metadata = {}
dataset_paths = []

# Dataset 1
metadata_path1 = os.path.join(DATASET1_PATH, 'metadata.json')
if os.path.exists(metadata_path1):
    print(f"\n[OK] Found Dataset 1: {DATASET1_PATH}")
    with open(metadata_path1, 'r') as f:
        metadata1 = json.load(f)
        all_metadata.update({os.path.join(DATASET1_PATH, k): v for k, v in metadata1.items()})
        dataset_paths.append(DATASET1_PATH)
else:
    print(f"[WARNING] No metadata found in Dataset 1")

# Dataset 2
metadata_path2 = os.path.join(DATASET2_PATH, 'metadata.json')
if os.path.exists(metadata_path2):
    print(f"[OK] Found Dataset 2: {DATASET2_PATH}")
    with open(metadata_path2, 'r') as f:
        metadata2 = json.load(f)
        all_metadata.update({os.path.join(DATASET2_PATH, k): v for k, v in metadata2.items()})
        dataset_paths.append(DATASET2_PATH)
else:
    print(f"[WARNING] No metadata found in Dataset 2")

if not all_metadata:
    print(f"\n[ERROR] No metadata.json found in any dataset!")
    print("\nPlease create metadata.json files in the dataset directories.")
    print(f"  - {DATASET1_PATH}")
    print(f"  - {DATASET2_PATH}")
    exit(1)

# Build feature extractor
def build_feature_extractor():
    print("\n Building feature extractor (InceptionV3)...")
    feature_extractor = keras.applications.InceptionV3(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )
    preprocess_input = keras.applications.inception_v3.preprocess_input

    inputs = keras.Input((IMG_SIZE, IMG_SIZE, 3))
    preprocessed = preprocess_input(inputs)
    outputs = feature_extractor(preprocessed)
    return keras.Model(inputs, outputs, name="feature_extractor")

# Utility functions
def crop_center_square(frame):
    y, x = frame.shape[0:2]
    min_dim = min(y, x)
    start_x = (x // 2) - (min_dim // 2)
    start_y = (y // 2) - (min_dim // 2)
    return frame[start_y:start_y+min_dim, start_x:start_x+min_dim]

def load_video(path, max_frames=0, resize=(IMG_SIZE, IMG_SIZE)):
    cap = cv2.VideoCapture(path)
    frames = []
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame = crop_center_square(frame)
            frame = cv2.resize(frame, resize)
            frame = frame[:, :, [2, 1, 0]]  # BGR to RGB
            frames.append(frame)
            
            if len(frames) == max_frames:
                break
    finally:
        cap.release()
    return np.array(frames)

def prepare_single_video(frames):
    frames = frames[None, ...]
    frame_mask = np.zeros(shape=(1, MAX_SEQ_LENGTH), dtype="bool")
    frame_features = np.zeros(shape=(1, MAX_SEQ_LENGTH, NUM_FEATURES), dtype="float32")

    for i, batch in enumerate(frames):
        video_length = batch.shape[0]
        length = min(MAX_SEQ_LENGTH, video_length)
        for j in range(length):
            frame_features[i, j, :] = feature_extractor.predict(batch[None, j, :], verbose=0)
        frame_mask[i, :length] = 1

    return frame_features, frame_mask

# Load existing model
print(f"\n Loading existing model from: {MODEL_PATH}")
try:
    model = keras.models.load_model(MODEL_PATH)
    print("[OK] Model loaded successfully")
    print(f"  Model summary:")
    model.summary()
except Exception as e:
    print(f"[ERROR] Error loading model: {e}")
    exit(1)

# Initialize feature extractor
feature_extractor = build_feature_extractor()

# Prepare training data
print(f"\n Preparing training data from {len(dataset_paths)} dataset(s)")
video_paths = []
labels = []

for full_path, info in all_metadata.items():
    if os.path.exists(full_path):
        video_paths.append(full_path)
        labels.append(1 if info['label'] == 'FAKE' else 0)
    else:
        print(f"[WARNING] Video not found: {full_path}")

print(f"[OK] Found {len(video_paths)} videos with labels")
print(f"  - FAKE videos: {sum(labels)}")
print(f"  - REAL videos: {len(labels) - sum(labels)}")

# Manual train/test split (80/20)
random.seed(42)
indices = list(range(len(video_paths)))
random.shuffle(indices)

split_idx = int(len(indices) * 0.8)
train_indices = indices[:split_idx]
val_indices = indices[split_idx:]

X_train_paths = [video_paths[i] for i in train_indices]
X_val_paths = [video_paths[i] for i in val_indices]
y_train = [labels[i] for i in train_indices]
y_val = [labels[i] for i in val_indices]

print(f"\n Training set: {len(X_train_paths)} videos")
print(f" Validation set: {len(X_val_paths)} videos")

# Process videos and extract features
def process_videos(video_paths, labels_list):
    features_list = []
    masks_list = []
    processed_labels = []
    
    print(f"\n Processing {len(video_paths)} videos...")
    for i, video_path in enumerate(video_paths, 1):
        try:
            print(f"  [{i}/{len(video_paths)}] Processing: {os.path.basename(video_path)}")
            frames = load_video(video_path)
            frame_features, frame_mask = prepare_single_video(frames)
            
            features_list.append(frame_features[0])
            masks_list.append(frame_mask[0])
            processed_labels.append(labels_list[i-1])
        except Exception as e:
            print(f"    [ERROR] Error processing video: {e}")
            continue
    
    return (
        np.array(features_list),
        np.array(masks_list),
        np.array(processed_labels)
    )

print("\n" + "=" * 50)
print("Extracting features from training videos...")
print("=" * 50)
X_train_features, X_train_masks, y_train = process_videos(X_train_paths, y_train)

print("\n" + "=" * 50)
print("Extracting features from validation videos...")
print("=" * 50)
X_val_features, X_val_masks, y_val = process_videos(X_val_paths, y_val)

print(f"\n Training data shape: {X_train_features.shape}")
print(f" Validation data shape: {X_val_features.shape}")

# Fine-tune the model
print("\n" + "=" * 50)
print("Fine-tuning the model...")
print("=" * 50)

# Compile model with a lower learning rate for fine-tuning
model.compile(
    loss="binary_crossentropy",
    optimizer=keras.optimizers.Adam(learning_rate=0.0001),
    metrics=["accuracy", keras.metrics.AUC(name='auc')]
)

# Callbacks
checkpoint_cb = keras.callbacks.ModelCheckpoint(
    UPDATED_MODEL_PATH,
    save_best_only=True,
    monitor='val_accuracy',
    mode='max'
)

early_stopping_cb = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)

reduce_lr_cb = keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=3,
    min_lr=0.00001
)

# Train
print("\n Starting training...")
history = model.fit(
    [X_train_features, X_train_masks],
    y_train,
    validation_data=([X_val_features, X_val_masks], y_val),
    epochs=20,
    batch_size=4,
    callbacks=[checkpoint_cb, early_stopping_cb, reduce_lr_cb],
    verbose=1
)

# Evaluate
print("\n" + "=" * 50)
print("Evaluating the improved model...")
print("=" * 50)
results = model.evaluate([X_val_features, X_val_masks], y_val, verbose=1)
print(f"\n Validation Loss: {results[0]:.4f}")
print(f" Validation Accuracy: {results[1]:.4f}")
print(f" Validation AUC: {results[2]:.4f}")

# Save final model
print(f"\n Saving improved model to: {UPDATED_MODEL_PATH}")
model.save(UPDATED_MODEL_PATH)

print("\n" + "=" * 50)
print("Training Complete!")
print("=" * 50)
print(f"\n[OK] Improved model saved to: {UPDATED_MODEL_PATH}")
print("\nTo use the improved model, update app.py:")
print(f"  model = tf.keras.models.load_model('{UPDATED_MODEL_PATH}')")
print("\n" + "=" * 50)

# Plot training history
import matplotlib.pyplot as plt

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1, 3, 2)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()

plt.subplot(1, 3, 3)
plt.plot(history.history['auc'], label='Training AUC')
plt.plot(history.history['val_auc'], label='Validation AUC')
plt.title('Model AUC')
plt.xlabel('Epoch')
plt.ylabel('AUC')
plt.legend()

plt.tight_layout()
plt.savefig('./training_history.png', dpi=150, bbox_inches='tight')
print("\n[OK] Training history plot saved to: ./training_history.png")

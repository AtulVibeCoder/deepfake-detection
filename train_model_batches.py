"""
DeepFake Detection Model Training Script - Batch Processing
Processes videos in batches of 30 to avoid memory issues and allow incremental progress
"""

import os
import json
import numpy as np
import tensorflow as tf
import cv2
from tensorflow import keras
import glob
import random
import time

# Define constants
IMG_SIZE = 224
MAX_SEQ_LENGTH = 20
NUM_FEATURES = 2048
BATCH_SIZE = 30  # Process 30 videos at a time

# Paths - Multiple datasets
DATASET1_PATH = './dataset/dataset/train_sample_videos'
DATASET2_PATH = './dataset/Dataset2/train_sample_videos-20251120T040916Z-1-001/train_sample_videos'
MODEL_PATH = './model/model/deepfake_video_model.h5'
UPDATED_MODEL_PATH = './model/model/deepfake_video_model_improved.h5'
CHECKPOINT_DIR = './model/checkpoints'
PROGRESS_FILE = './training_progress.json'

# Create checkpoint directory if it doesn't exist
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# Track top 3 checkpoints
top_checkpoints = []  # List of (val_accuracy, filepath, batch_num) tuples

def save_checkpoint_if_top3(model, val_accuracy, batch_num):
    """Save model if it's in top 3 validation accuracies"""
    global top_checkpoints
    
    checkpoint_path = os.path.join(CHECKPOINT_DIR, f'checkpoint_batch{batch_num}_valacc{val_accuracy:.4f}.h5')
    
    # Add current checkpoint
    top_checkpoints.append((val_accuracy, checkpoint_path, batch_num))
    
    # Sort by validation accuracy (descending)
    top_checkpoints.sort(key=lambda x: x[0], reverse=True)
    
    # Keep only top 3
    if len(top_checkpoints) > 3:
        # Delete the checkpoint file that's no longer in top 3
        removed = top_checkpoints.pop()
        if os.path.exists(removed[1]):
            os.remove(removed[1])
            print(f"  [INFO] Removed checkpoint: {os.path.basename(removed[1])}")
    
    # Save the current model
    model.save(checkpoint_path)
    print(f"  [OK] Saved checkpoint: {os.path.basename(checkpoint_path)}")
    print(f"  [INFO] Top 3 checkpoints:")
    for i, (acc, path, batch) in enumerate(top_checkpoints, 1):
        print(f"    {i}. Batch {batch}: Val Acc = {acc:.4f} - {os.path.basename(path)}")
    
    return checkpoint_path

print("=" * 50)
print("DeepFake Detection - Batch Training")
print(f"Processing {BATCH_SIZE} videos per batch")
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
else:
    print(f"[WARNING] No metadata found in Dataset 1")

# Dataset 2
metadata_path2 = os.path.join(DATASET2_PATH, 'metadata.json')
if os.path.exists(metadata_path2):
    print(f"[OK] Found Dataset 2: {DATASET2_PATH}")
    with open(metadata_path2, 'r') as f:
        metadata2 = json.load(f)
        all_metadata.update({os.path.join(DATASET2_PATH, k): v for k, v in metadata2.items()})
else:
    print(f"[WARNING] No metadata found in Dataset 2")

if not all_metadata:
    print(f"\n[ERROR] No metadata.json found in any dataset!")
    exit(1)

# Prepare all video paths and labels
video_paths = []
labels = []

for full_path, info in all_metadata.items():
    if os.path.exists(full_path):
        video_paths.append(full_path)
        labels.append(1 if info['label'] == 'FAKE' else 0)

print(f"[OK] Found {len(video_paths)} total videos")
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

# Calculate number of batches
num_train_batches = (len(X_train_paths) + BATCH_SIZE - 1) // BATCH_SIZE
num_val_batches = (len(X_val_paths) + BATCH_SIZE - 1) // BATCH_SIZE

print(f"\n Training batches: {num_train_batches}")
print(f" Validation batches: {num_val_batches}")

# Check for existing progress
start_batch = 0
if os.path.exists(PROGRESS_FILE):
    with open(PROGRESS_FILE, 'r') as f:
        progress = json.load(f)
        start_batch = progress.get('completed_batches', 0)
        if start_batch > 0:
            print(f"\n[OK] Resuming from batch {start_batch + 1}/{num_train_batches}")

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

# Video processing functions
def crop_center_square(frame):
    y, x = frame.shape[0:2]
    min_dim = min(y, x)
    start_x = (x // 2) - (min_dim // 2)
    start_y = (y // 2) - (min_dim // 2)
    return frame[start_y : start_y + min_dim, start_x : start_x + min_dim]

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
            frame = frame[:, :, [2, 1, 0]]
            frames.append(frame)
            if len(frames) == max_frames:
                break
    finally:
        cap.release()
    return np.array(frames)

def prepare_single_video(frames):
    frames = frames[None, ...]
    frame_mask = np.zeros(shape=(1, MAX_SEQ_LENGTH,), dtype="bool")
    frame_features = np.zeros(shape=(1, MAX_SEQ_LENGTH, NUM_FEATURES), dtype="float32")
    
    for i, batch in enumerate(frames):
        video_length = batch.shape[0]
        length = min(MAX_SEQ_LENGTH, video_length)
        for j in range(length):
            frame_features[i, j, :] = feature_extractor.predict(batch[None, j, :], verbose=0)
        frame_mask[i, :length] = 1
    
    return frame_features, frame_mask

def process_videos_batch(video_paths_batch, labels_batch, batch_num, total_batches, batch_type="train"):
    features_list = []
    masks_list = []
    labels_list = []
    
    print(f"\n[{batch_type.upper()} BATCH {batch_num}/{total_batches}] Processing {len(video_paths_batch)} videos...")
    
    for idx, video_path in enumerate(video_paths_batch):
        try:
            frames = load_video(video_path, max_frames=MAX_SEQ_LENGTH)
            if len(frames) > 0:
                frame_features, frame_mask = prepare_single_video(frames)
                features_list.append(frame_features[0])
                masks_list.append(frame_mask[0])
                labels_list.append(labels_batch[idx])
                print(f"  [{idx+1}/{len(video_paths_batch)}] [OK] {os.path.basename(video_path)}")
            else:
                print(f"  [{idx+1}/{len(video_paths_batch)}] [WARNING] No frames: {os.path.basename(video_path)}")
        except Exception as e:
            print(f"  [{idx+1}/{len(video_paths_batch)}] [ERROR] {os.path.basename(video_path)}: {str(e)}")
    
    return (np.array(features_list), 
            np.array(masks_list), 
            np.array(labels_list))

# Load or create model
print("\n" + "=" * 50)
print(f" Loading base model: {MODEL_PATH}")
try:
    model = keras.models.load_model(MODEL_PATH, compile=False)
    model.compile(
        loss="binary_crossentropy",
        optimizer=keras.optimizers.Adam(learning_rate=0.0001),
        metrics=["accuracy", keras.metrics.AUC(name='auc')]
    )
    print("[OK] Model loaded successfully")
except Exception as e:
    print(f"[ERROR] Failed to load model: {str(e)}")
    exit(1)

# Initialize feature extractor
feature_extractor = build_feature_extractor()

# Process training batches
print("\n" + "=" * 50)
print("BATCH TRAINING STARTED")
print("=" * 50)

total_training_time = 0

for batch_idx in range(start_batch, num_train_batches):
    batch_start_time = time.time()
    
    # Get batch of videos
    start_idx = batch_idx * BATCH_SIZE
    end_idx = min(start_idx + BATCH_SIZE, len(X_train_paths))
    
    X_batch_paths = X_train_paths[start_idx:end_idx]
    y_batch = y_train[start_idx:end_idx]
    
    # Process batch
    X_batch_features, X_batch_masks, y_batch_processed = process_videos_batch(
        X_batch_paths, y_batch, batch_idx + 1, num_train_batches, "TRAIN"
    )
    
    # Process ALL validation data for each batch (don't split validation set)
    # Only process on first batch or when not cached
    if batch_idx == start_batch or 'X_val_features' not in locals():
        print(f"\n[INFO] Processing full validation set ({len(X_val_paths)} videos)...")
        X_val_features, X_val_masks, y_val_processed = process_videos_batch(
            X_val_paths, y_val, batch_idx + 1, num_train_batches, "VAL"
        )
    else:
        print(f"\n[INFO] Using cached validation data ({len(X_val_paths)} videos)...")
    
    # Rename for compatibility with existing code
    X_val_batch_features = X_val_features
    X_val_batch_masks = X_val_masks
    y_val_batch_processed = y_val_processed
    
    if len(y_batch_processed) == 0 or len(y_val_batch_processed) == 0:
        print(f"\n[WARNING] Batch {batch_idx + 1} has no valid videos, skipping...")
        continue
    
    # Train on this batch
    print(f"\n Training model on batch {batch_idx + 1}...")
    history = model.fit(
        [X_batch_features, X_batch_masks],
        y_batch_processed,
        validation_data=([X_val_batch_features, X_val_batch_masks], y_val_batch_processed),
        epochs=3,  # Few epochs per batch
        batch_size=8,
        verbose=1
    )
    
    # Get validation accuracy
    val_accuracy = float(history.history.get('val_accuracy', [0])[-1])
    
    # Save model after each batch
    model.save(UPDATED_MODEL_PATH)
    print(f"[OK] Model saved after batch {batch_idx + 1}")
    
    # Save checkpoint if in top 3
    save_checkpoint_if_top3(model, val_accuracy, batch_idx + 1)
    
    # Save progress
    batch_time = time.time() - batch_start_time
    total_training_time += batch_time
    
    progress = {
        'completed_batches': batch_idx + 1,
        'total_batches': num_train_batches,
        'last_loss': float(history.history['loss'][-1]),
        'last_val_loss': float(history.history['val_loss'][-1]),
        'last_accuracy': float(history.history.get('accuracy', [0])[-1]),
        'last_val_accuracy': val_accuracy,
        'batch_time_seconds': batch_time,
        'total_time_seconds': total_training_time,
        'top_checkpoints': [(acc, os.path.basename(path), batch) for acc, path, batch in top_checkpoints]
    }
    
    with open(PROGRESS_FILE, 'w') as f:
        json.dump(progress, f, indent=2)
    
    print(f"\n{'='*50}")
    print(f"BATCH {batch_idx + 1}/{num_train_batches} COMPLETE")
    print(f"  Loss: {progress['last_loss']:.4f} | Val Loss: {progress['last_val_loss']:.4f}")
    print(f"  Accuracy: {progress['last_accuracy']:.4f} | Val Accuracy: {progress['last_val_accuracy']:.4f}")
    print(f"  Batch time: {batch_time/60:.1f} minutes")
    print(f"  Total time: {total_training_time/60:.1f} minutes")
    print(f"  Estimated remaining: {((num_train_batches - batch_idx - 1) * batch_time)/60:.1f} minutes")
    print(f"{'='*50}\n")

print("\n" + "=" * 50)
print("ALL BATCHES COMPLETED!")
print("=" * 50)
print(f"\nTotal training time: {total_training_time/60:.1f} minutes")
print(f"Final model saved: {UPDATED_MODEL_PATH}")

print("\n" + "=" * 50)
print("TOP 3 CHECKPOINTS (Best Validation Accuracy):")
print("=" * 50)
for i, (acc, path, batch) in enumerate(top_checkpoints, 1):
    print(f"{i}. Batch {batch}: Val Accuracy = {acc:.4f}")
    print(f"   File: {os.path.basename(path)}")
print("\nTraining complete! The improved model is ready to use.")

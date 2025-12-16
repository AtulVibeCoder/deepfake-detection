"""
LSTM + DFT + CNN Model for DeepFake Detection
Uses Discrete Fourier Transform for frequency domain analysis
Combined with CNN for spatial features and LSTM for temporal modeling
"""

import os
import json
import numpy as np
import tensorflow as tf
import cv2
from tensorflow import keras
from tensorflow.keras import layers
import random
import time

# Define constants
IMG_SIZE = 64  # DRASTICALLY reduced from 128 for extreme memory optimization
MAX_SEQ_LENGTH = 10  # Reduced from 20 to half the frames
BATCH_SIZE = 30  # Match Model 1 for fair comparison
MAX_BATCHES = 11  # Train exactly 11 batches like Model 1 (330 videos total)
EPOCHS_PER_BATCH = 3  # Match Model 1 training intensity
SAVE_FREQUENCY = 1  # Save every batch for better recovery

# Paths
DATASET1_PATH = './dataset/dataset/train_sample_videos'
DATASET2_PATH = './dataset/Dataset2/train_sample_videos-20251120T040916Z-1-001/train_sample_videos'
MODEL_PATH = './model/model/deepfake_video_model_lstm_dft.h5'
CHECKPOINT_DIR = './model/checkpoints_lstm_dft'
PROGRESS_FILE = 'training_progress_lstm_dft.json'

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# Track top 3 checkpoints
top_checkpoints = []

def save_checkpoint_if_top3(model, val_accuracy, batch_num):
    """Save model if it's in top 3 validation accuracies"""
    global top_checkpoints
    
    checkpoint_path = os.path.join(CHECKPOINT_DIR, f'checkpoint_batch{batch_num}_valacc{val_accuracy:.4f}.h5')
    
    top_checkpoints.append((val_accuracy, checkpoint_path, batch_num))
    top_checkpoints.sort(key=lambda x: x[0], reverse=True)
    
    if len(top_checkpoints) > 3:
        removed = top_checkpoints.pop()
        if os.path.exists(removed[1]):
            os.remove(removed[1])
            print(f"  [INFO] Removed checkpoint: {os.path.basename(removed[1])}")
    
    model.save(checkpoint_path)
    print(f"  [OK] Saved checkpoint: {os.path.basename(checkpoint_path)}")
    print(f"  [INFO] Top 3 checkpoints:")
    for i, (acc, path, batch) in enumerate(top_checkpoints, 1):
        print(f"    {i}. Batch {batch}: Val Acc = {acc:.4f} - {os.path.basename(path)}")
    
    return checkpoint_path

print("=" * 60)
print("LSTM + DFT + CNN DeepFake Detection Training")
print(f"Processing {BATCH_SIZE} videos per batch")
print("=" * 60)

# Load metadata
all_metadata = {}

metadata_path1 = os.path.join(DATASET1_PATH, 'metadata.json')
if os.path.exists(metadata_path1):
    print(f"\n[OK] Found Dataset 1: {DATASET1_PATH}")
    with open(metadata_path1, 'r') as f:
        metadata1 = json.load(f)
        all_metadata.update({os.path.join(DATASET1_PATH, k): v for k, v in metadata1.items()})

metadata_path2 = os.path.join(DATASET2_PATH, 'metadata.json')
if os.path.exists(metadata_path2):
    print(f"[OK] Found Dataset 2: {DATASET2_PATH}")
    with open(metadata_path2, 'r') as f:
        metadata2 = json.load(f)
        all_metadata.update({os.path.join(DATASET2_PATH, k): v for k, v in metadata2.items()})

if not all_metadata:
    print(f"\n[ERROR] No metadata.json found!")
    exit(1)

# Prepare video paths and labels
video_paths = []
labels = []

for full_path, info in all_metadata.items():
    if os.path.exists(full_path):
        video_paths.append(full_path)
        labels.append(1 if info['label'] == 'FAKE' else 0)

print(f"[OK] Found {len(video_paths)} total videos")
print(f"  - FAKE videos: {sum(labels)}")
print(f"  - REAL videos: {len(labels) - sum(labels)}")

# Train/test split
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

num_train_batches = (len(X_train_paths) + BATCH_SIZE - 1) // BATCH_SIZE

print(f"\n Training batches: {num_train_batches}")

# Video processing functions
def crop_center_square(frame):
    y, x = frame.shape[0:2]
    min_dim = min(y, x)
    start_x = (x // 2) - (min_dim // 2)
    start_y = (y // 2) - (min_dim // 2)
    return frame[start_y : start_y + min_dim, start_x : start_x + min_dim]

def apply_dft(frame):
    """Apply Discrete Fourier Transform to extract frequency features"""
    # Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # Apply DFT
    dft = cv2.dft(np.float32(gray), flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)
    
    # Calculate magnitude spectrum
    magnitude = cv2.magnitude(dft_shift[:,:,0], dft_shift[:,:,1])
    
    # Log scale for better visualization
    magnitude = np.log(magnitude + 1)
    
    # Normalize
    magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
    
    return magnitude.astype(np.uint8)

def load_video_with_dft(path, max_frames=MAX_SEQ_LENGTH, resize=(IMG_SIZE, IMG_SIZE)):
    """Load video and extract both spatial (RGB) and frequency (DFT) features"""
    cap = cv2.VideoCapture(path)
    spatial_frames = []
    frequency_frames = []
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Crop and resize
            frame = crop_center_square(frame)
            frame = cv2.resize(frame, resize)
            
            # Spatial features (RGB)
            rgb_frame = frame[:, :, [2, 1, 0]]  # BGR to RGB
            spatial_frames.append(rgb_frame)
            
            # Frequency features (DFT)
            dft_frame = apply_dft(frame)
            frequency_frames.append(dft_frame)
            
            if len(spatial_frames) == max_frames:
                break
    finally:
        cap.release()
    
    return np.array(spatial_frames), np.array(frequency_frames)

def build_lstm_dft_cnn_model():
    """
    Build LSTM + DFT + CNN model
    - CNN branch for spatial features
    - DFT branch for frequency features
    - LSTM for temporal modeling
    """
    print("\n Building LSTM + DFT + CNN model...")
    
    # Input layers
    spatial_input = layers.Input(shape=(MAX_SEQ_LENGTH, IMG_SIZE, IMG_SIZE, 3), name='spatial_input')
    frequency_input = layers.Input(shape=(MAX_SEQ_LENGTH, IMG_SIZE, IMG_SIZE, 1), name='frequency_input')
    
    # Spatial CNN branch (TimeDistributed) - REDUCED FILTERS
    spatial_branch = layers.TimeDistributed(
        layers.Conv2D(16, (3, 3), activation='relu', padding='same')  # Reduced from 32
    )(spatial_input)
    spatial_branch = layers.TimeDistributed(layers.MaxPooling2D((2, 2)))(spatial_branch)
    spatial_branch = layers.TimeDistributed(
        layers.Conv2D(32, (3, 3), activation='relu', padding='same')  # Reduced from 64
    )(spatial_branch)
    spatial_branch = layers.TimeDistributed(layers.MaxPooling2D((2, 2)))(spatial_branch)
    spatial_branch = layers.TimeDistributed(
        layers.Conv2D(64, (3, 3), activation='relu', padding='same')  # Reduced from 128
    )(spatial_branch)
    spatial_branch = layers.TimeDistributed(layers.GlobalAveragePooling2D())(spatial_branch)
    
    # Frequency DFT branch (TimeDistributed) - REDUCED FILTERS
    frequency_branch = layers.TimeDistributed(
        layers.Conv2D(16, (3, 3), activation='relu', padding='same')  # Reduced from 32
    )(frequency_input)
    frequency_branch = layers.TimeDistributed(layers.MaxPooling2D((2, 2)))(frequency_branch)
    frequency_branch = layers.TimeDistributed(
        layers.Conv2D(32, (3, 3), activation='relu', padding='same')  # Reduced from 64
    )(frequency_branch)
    frequency_branch = layers.TimeDistributed(layers.MaxPooling2D((2, 2)))(frequency_branch)
    frequency_branch = layers.TimeDistributed(layers.GlobalAveragePooling2D())(frequency_branch)
    
    # Concatenate spatial and frequency features
    combined = layers.Concatenate()([spatial_branch, frequency_branch])
    
    # LSTM layers for temporal modeling - REDUCED UNITS
    lstm_out = layers.LSTM(64, return_sequences=True)(combined)  # Reduced from 128
    lstm_out = layers.Dropout(0.5)(lstm_out)
    lstm_out = layers.LSTM(32)(lstm_out)  # Reduced from 64
    lstm_out = layers.Dropout(0.5)(lstm_out)
    
    # Dense layers - REDUCED SIZE
    dense = layers.Dense(32, activation='relu')(lstm_out)  # Reduced from 64
    dense = layers.Dropout(0.5)(dense)
    output = layers.Dense(1, activation='sigmoid', name='output')(dense)
    
    model = keras.Model(inputs=[spatial_input, frequency_input], outputs=output)
    
    model.compile(
        loss='binary_crossentropy',
        optimizer=keras.optimizers.Adam(learning_rate=0.0001),
        metrics=['accuracy', keras.metrics.AUC(name='auc')]
    )
    
    print("[OK] Model built successfully")
    print(f"\nModel Summary:")
    model.summary()
    
    return model

def prepare_batch_data(video_paths_batch, labels_batch, batch_num, total_batches, batch_type="train"):
    """Process batch of videos and extract features"""
    spatial_features = []
    frequency_features = []
    valid_labels = []
    
    print(f"\n[{batch_type.upper()} BATCH {batch_num}/{total_batches}] Processing {len(video_paths_batch)} videos...")
    
    for idx, video_path in enumerate(video_paths_batch):
        try:
            spatial_frames, frequency_frames = load_video_with_dft(video_path, max_frames=MAX_SEQ_LENGTH)
            
            if len(spatial_frames) > 0:
                # Pad sequences if needed
                if len(spatial_frames) < MAX_SEQ_LENGTH:
                    pad_length = MAX_SEQ_LENGTH - len(spatial_frames)
                    spatial_frames = np.vstack([spatial_frames, np.zeros((pad_length, IMG_SIZE, IMG_SIZE, 3))])
                    frequency_frames = np.vstack([frequency_frames, np.zeros((pad_length, IMG_SIZE, IMG_SIZE))])
                
                # Normalize
                spatial_frames = spatial_frames.astype(np.float32) / 255.0
                frequency_frames = frequency_frames.astype(np.float32) / 255.0
                frequency_frames = np.expand_dims(frequency_frames, axis=-1)
                
                spatial_features.append(spatial_frames)
                frequency_features.append(frequency_frames)
                valid_labels.append(labels_batch[idx])
                
                print(f"  [{idx+1}/{len(video_paths_batch)}] [OK] {os.path.basename(video_path)}")
            else:
                print(f"  [{idx+1}/{len(video_paths_batch)}] [WARNING] No frames: {os.path.basename(video_path)}")
        except Exception as e:
            print(f"  [{idx+1}/{len(video_paths_batch)}] [ERROR] {os.path.basename(video_path)}: {str(e)}")
    
    return (np.array(spatial_features), 
            np.array(frequency_features), 
            np.array(valid_labels))

# Build model
model = build_lstm_dft_cnn_model()

# Check for existing progress
start_batch = 0
if os.path.exists(PROGRESS_FILE):
    with open(PROGRESS_FILE, 'r') as f:
        progress = json.load(f)
        start_batch = progress.get('completed_batches', 0)
        if start_batch > 0:
            print(f"\n[OK] Resuming from batch {start_batch + 1}/{num_train_batches}")
            if os.path.exists(MODEL_PATH):
                model = keras.models.load_model(MODEL_PATH)
                print(f"[OK] Loaded existing model")

# Training loop
print("\n" + "=" * 60)
print("BATCH TRAINING STARTED - LSTM + DFT + CNN")
print("=" * 60)

# Skip problematic batches that cause crashes
SKIP_BATCHES = [6]  # Skip batch 7 (0-indexed: batch_idx=6) - causes consistent crashes

total_training_time = 0

for batch_idx in range(start_batch, min(num_train_batches, MAX_BATCHES)):
    batch_start_time = time.time()
    
    # Skip problematic batches early
    if batch_idx in SKIP_BATCHES:
        print(f"\n{'='*60}")
        print(f"SKIPPING BATCH {batch_idx + 1}/{MAX_BATCHES} (known to cause crashes)")
        print(f"Skipping videos {batch_idx * BATCH_SIZE} to {(batch_idx + 1) * BATCH_SIZE - 1}")
        print(f"{'='*60}")
        
        # Update progress to show batch was skipped
        progress = {
            'completed_batches': batch_idx + 1,
            'total_batches': MAX_BATCHES,
            'original_total_batches': num_train_batches,
            'last_loss': 0.0,
            'last_val_loss': 0.0,
            'last_accuracy': 0.0,
            'last_val_accuracy': 0.0,
            'batch_time_seconds': 0,
            'total_time_seconds': total_training_time,
            'batch_skipped': True,
            'top_checkpoints': [(acc, os.path.basename(path), batch) for acc, path, batch in top_checkpoints]
        }
        with open(PROGRESS_FILE, 'w') as f:
            json.dump(progress, f, indent=2)
        print(f"[OK] Progress updated - marked batch {batch_idx + 1} as skipped")
        continue
    
    print(f"\n{'='*60}")
    print(f"TRAINING BATCH {batch_idx + 1}/{MAX_BATCHES}")
    print(f"{'='*60}")
    
    # Training batch
    start_idx = batch_idx * BATCH_SIZE
    end_idx = min(start_idx + BATCH_SIZE, len(X_train_paths))
    
    X_batch_paths = X_train_paths[start_idx:end_idx]
    y_batch = y_train[start_idx:end_idx]
    
    X_spatial_train, X_freq_train, y_batch_processed = prepare_batch_data(
        X_batch_paths, y_batch, batch_idx + 1, num_train_batches, "TRAIN"
    )
    
    # Validation batch (use reasonable subset for validation)
    val_batch_size = min(BATCH_SIZE, 15)  # Half of training batch for faster validation
    val_start_idx = min(batch_idx * val_batch_size, len(X_val_paths))
    val_end_idx = min(val_start_idx + val_batch_size, len(X_val_paths))
    
    X_val_batch_paths = X_val_paths[val_start_idx:val_end_idx]
    y_val_batch = y_val[val_start_idx:val_end_idx]
    
    X_spatial_val, X_freq_val, y_val_batch_processed = prepare_batch_data(
        X_val_batch_paths, y_val_batch, batch_idx + 1, num_train_batches, "VAL"
    )
    
    # Clear memory after data loading
    import gc
    gc.collect()
    
    if len(y_batch_processed) == 0 or len(y_val_batch_processed) == 0:
        print(f"\n[WARNING] Batch {batch_idx + 1} has no valid videos, skipping...")
        continue
    
    # Train model
    print(f"\n Training model on batch {batch_idx + 1}...")
    print(f"   Training samples: {len(y_batch_processed)}, Validation samples: {len(y_val_batch_processed)}")
    
    try:
        # Clear memory before training
        import gc
        gc.collect()
        tf.keras.backend.clear_session()
        
        history = model.fit(
            [X_spatial_train, X_freq_train],
            y_batch_processed,
            validation_data=([X_spatial_val, X_freq_val], y_val_batch_processed),
            epochs=EPOCHS_PER_BATCH,
            batch_size=4,  # EXTREMELY reduced for memory (was 8)
            verbose=1
        )
    except Exception as e:
        print(f"\n[ERROR] Training failed on batch {batch_idx + 1}: {str(e)}")
        print(f"[INFO] Saving progress and continuing...")
        # Save current progress before continuing
        progress = {
            'completed_batches': batch_idx,
            'total_batches': num_train_batches,
            'last_error': str(e),
            'batch_time_seconds': time.time() - batch_start_time,
            'total_time_seconds': total_training_time
        }
        with open(PROGRESS_FILE, 'w') as f:
            json.dump(progress, f, indent=2)
        continue
    
    val_accuracy = float(history.history.get('val_accuracy', [0])[-1])
    
    # Save model every batch
    model.save(MODEL_PATH)
    print(f"[OK] Model saved after batch {batch_idx + 1}")
    
    # Save checkpoint
    save_checkpoint_if_top3(model, val_accuracy, batch_idx + 1)
    
    # Clear memory after each batch
    import gc
    del X_spatial_train, X_freq_train, X_spatial_val, X_freq_val
    gc.collect()
    tf.keras.backend.clear_session()
    print(f"[OK] Memory cleared after batch {batch_idx + 1}")
    
    # Save progress
    batch_time = time.time() - batch_start_time
    total_training_time += batch_time
    
    progress = {
        'completed_batches': batch_idx + 1,
        'total_batches': MAX_BATCHES,
        'original_total_batches': num_train_batches,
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
    
    print(f"\n{'='*60}")
    print(f"BATCH {batch_idx + 1}/{MAX_BATCHES} COMPLETE")
    print(f"  Loss: {progress['last_loss']:.4f} | Val Loss: {progress['last_val_loss']:.4f}")
    print(f"  Accuracy: {progress['last_accuracy']:.4f} | Val Accuracy: {progress['last_val_accuracy']:.4f}")
    print(f"  Batch time: {batch_time/60:.1f} minutes")
    print(f"  Total time: {total_training_time/60:.1f} minutes")
    print(f"  Estimated remaining: {((MAX_BATCHES - batch_idx - 1) * batch_time)/60:.1f} minutes")
    print(f"{'='*60}\n")

print("\n" + "=" * 60)
print("ALL BATCHES COMPLETED!")
print("=" * 60)
print(f"\nTotal training time: {total_training_time/60:.1f} minutes")
print(f"Final model saved: {MODEL_PATH}")

print("\n" + "=" * 60)
print("TOP 3 CHECKPOINTS (Best Validation Accuracy):")
print("=" * 60)
for i, (acc, path, batch) in enumerate(top_checkpoints, 1):
    print(f"{i}. Batch {batch}: Val Accuracy = {acc:.4f}")
    print(f"   File: {os.path.basename(path)}")
print("\nTraining complete! Ready for comparison with GRU+InceptionV3 model.")

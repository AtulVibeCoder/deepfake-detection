"""
Enhanced DeepFake Detection Model Training - Model 1.5
Combines the stability of Model 1 with innovations from Model 2:
- InceptionV3 backbone (proven stability)
- Attention mechanism (focus on important frames)
- DFT frequency analysis (detect artifacts)
- Bi-directional LSTM (better temporal modeling)
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import cv2
import glob
from sklearn.model_selection import train_test_split
import time
from datetime import datetime
import gc

# Constants
IMG_SIZE = 224  # Keep Model 1's resolution for better features
MAX_SEQ_LENGTH = 20  # Keep Model 1's sequence length
NUM_FEATURES = 2048  # InceptionV3 output
BATCH_SIZE = 30
MAX_BATCHES = 11  # Match Model 1's training
EPOCHS_PER_BATCH = 3
VALIDATION_SPLIT = 0.2

# Paths
DATASET_PATH = './dataset/Dataset2/train_sample_videos-20251120T040916Z-1-001/train_sample_videos'
MODEL_PATH = './model/model/deepfake_video_model_enhanced.h5'
CHECKPOINT_DIR = './model/checkpoints_enhanced'
PROGRESS_FILE = 'training_progress_enhanced.json'

os.makedirs(CHECKPOINT_DIR, exist_ok=True)

print("=" * 80)
print(" " * 25 + "MODEL 1.5 TRAINING")
print(" " * 15 + "Enhanced GRU+InceptionV3 + Attention + DFT")
print("=" * 80)

# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def crop_center_square(frame):
    """Crop center square from frame"""
    y, x = frame.shape[0:2]
    min_dim = min(y, x)
    start_x = (x // 2) - (min_dim // 2)
    start_y = (y // 2) - (min_dim // 2)
    return frame[start_y:start_y+min_dim, start_x:start_x+min_dim]

def load_video(path, max_frames=MAX_SEQ_LENGTH, resize=(IMG_SIZE, IMG_SIZE)):
    """Load video and extract frames"""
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

def apply_dft(frame):
    """Apply Discrete Fourier Transform to extract frequency features"""
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    dft = cv2.dft(np.float32(gray), flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)
    magnitude_spectrum = 20 * np.log(cv2.magnitude(dft_shift[:,:,0], dft_shift[:,:,1]) + 1)
    magnitude_spectrum = cv2.normalize(magnitude_spectrum, None, 0, 255, cv2.NORM_MINMAX)
    return magnitude_spectrum.astype(np.uint8)

# ============================================================================
# FEATURE EXTRACTION
# ============================================================================

def build_feature_extractor():
    """Build InceptionV3 feature extractor"""
    print("\n🔧 Building InceptionV3 feature extractor...")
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

feature_extractor = build_feature_extractor()

def prepare_video_features(video_path):
    """Extract spatial (InceptionV3) and frequency (DFT) features"""
    try:
        frames = load_video(video_path, max_frames=MAX_SEQ_LENGTH)
        if len(frames) == 0:
            return None, None
        
        video_length = min(len(frames), MAX_SEQ_LENGTH)
        
        # Spatial features from InceptionV3
        spatial_features = np.zeros((MAX_SEQ_LENGTH, NUM_FEATURES), dtype="float32")
        
        # Frequency features from DFT (simplified - just statistics)
        freq_features = np.zeros((MAX_SEQ_LENGTH, 128), dtype="float32")
        
        for i in range(video_length):
            # Extract InceptionV3 features
            spatial_features[i] = feature_extractor.predict(frames[None, i, :], verbose=0)[0]
            
            # Extract DFT frequency features
            frame_bgr = cv2.cvtColor(frames[i], cv2.COLOR_RGB2BGR)
            dft_mag = apply_dft(frame_bgr)
            # Resize DFT to manageable size and flatten to feature vector
            dft_resized = cv2.resize(dft_mag, (16, 8))  # 128 features
            freq_features[i] = dft_resized.flatten() / 255.0
        
        # Pad remaining frames if needed
        if video_length < MAX_SEQ_LENGTH:
            for i in range(video_length, MAX_SEQ_LENGTH):
                spatial_features[i] = spatial_features[video_length - 1]
                freq_features[i] = freq_features[video_length - 1]
        
        # Create mask for valid frames
        mask = np.zeros(MAX_SEQ_LENGTH, dtype="bool")
        mask[:video_length] = 1
        
        return (spatial_features, freq_features, mask), None
        
    except Exception as e:
        print(f"❌ Error processing {video_path}: {str(e)}")
        return None, None

# ============================================================================
# MODEL ARCHITECTURE
# ============================================================================

def create_enhanced_model():
    """Create Model 1.5: Enhanced architecture with attention and DFT"""
    print("\n🏗️  Building Enhanced Model 1.5...")
    
    # Input layers
    spatial_input = layers.Input(shape=(MAX_SEQ_LENGTH, NUM_FEATURES), name='spatial_input')
    freq_input = layers.Input(shape=(MAX_SEQ_LENGTH, 128), name='freq_input')
    mask_input = layers.Input(shape=(MAX_SEQ_LENGTH,), dtype=tf.bool, name='mask_input')
    
    # Process spatial features with Bi-LSTM
    spatial_lstm = layers.Bidirectional(
        layers.GRU(128, return_sequences=True, dropout=0.3)
    )(spatial_input)
    
    # Process frequency features
    freq_dense = layers.Dense(64, activation='relu')(freq_input)
    freq_lstm = layers.Bidirectional(
        layers.GRU(64, return_sequences=True, dropout=0.3)
    )(freq_dense)
    
    # Concatenate spatial and frequency features
    combined = layers.Concatenate()([spatial_lstm, freq_lstm])
    # combined shape: (batch, 20, 384) [256 from spatial + 128 from freq]
    
    # Self-Attention mechanism
    # Query, Key, Value projections - match combined dimension (384)
    query = layers.Dense(384)(combined)
    key = layers.Dense(384)(combined)
    value = layers.Dense(384)(combined)
    
    # Attention scores
    attention_scores = layers.Dot(axes=[2, 2])([query, key])
    attention_scores = tf.nn.softmax(attention_scores / tf.math.sqrt(384.0))
    
    # Apply attention
    attention_output = layers.Dot(axes=[2, 1])([attention_scores, value])
    
    # Add residual connection (now both are 384 dimensions)
    combined_with_attention = layers.Add()([combined, attention_output])
    combined_with_attention = layers.LayerNormalization()(combined_with_attention)
    
    # Apply mask to ignore padded frames
    mask_expanded = tf.expand_dims(tf.cast(mask_input, tf.float32), axis=-1)
    masked_features = layers.Multiply()([combined_with_attention, mask_expanded])
    
    # Global pooling
    pooled = layers.GlobalAveragePooling1D()(masked_features)
    
    # Dense layers
    x = layers.Dense(128, activation='relu')(pooled)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    
    # Output layer
    output = layers.Dense(1, activation='sigmoid', name='output')(x)
    
    # Create model
    model = keras.Model(
        inputs=[spatial_input, freq_input, mask_input],
        outputs=output,
        name='enhanced_deepfake_detector'
    )
    
    # Compile model
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0001),
        loss='binary_crossentropy',
        metrics=['accuracy', keras.metrics.Precision(), keras.metrics.Recall()]
    )
    
    print("\n✅ Model Architecture:")
    model.summary()
    
    return model

# ============================================================================
# DATA LOADING
# ============================================================================

def load_dataset():
    """Load and split dataset"""
    print("\n📂 Loading dataset...")
    
    metadata_path = os.path.join(DATASET_PATH, 'metadata.json')
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    video_paths = []
    labels = []
    
    for video_file, info in metadata.items():
        video_path = os.path.join(DATASET_PATH, video_file)
        if os.path.exists(video_path):
            video_paths.append(video_path)
            labels.append(1 if info['label'] == 'FAKE' else 0)
    
    print(f"✅ Found {len(video_paths)} videos")
    print(f"   REAL: {len(labels) - sum(labels)}")
    print(f"   FAKE: {sum(labels)}")
    
    # Split into train/validation
    train_paths, val_paths, train_labels, val_labels = train_test_split(
        video_paths, labels, test_size=VALIDATION_SPLIT, random_state=42, stratify=labels
    )
    
    print(f"\n📊 Dataset split:")
    print(f"   Training: {len(train_paths)} videos")
    print(f"   Validation: {len(val_paths)} videos")
    
    return train_paths, val_paths, train_labels, val_labels

# ============================================================================
# TRAINING LOGIC
# ============================================================================

def load_progress():
    """Load training progress"""
    if os.path.exists(PROGRESS_FILE):
        with open(PROGRESS_FILE, 'r') as f:
            return json.load(f)
    return {
        'completed_batches': 0,
        'total_batches': MAX_BATCHES,
        'history': [],
        'best_val_accuracy': 0.0,
        'total_time_seconds': 0
    }

def save_progress(progress):
    """Save training progress"""
    with open(PROGRESS_FILE, 'w') as f:
        json.dump(progress, f, indent=2)

def prepare_batch_data(video_paths, labels):
    """Prepare batch of video data"""
    spatial_features_batch = []
    freq_features_batch = []
    masks_batch = []
    labels_batch = []
    
    for video_path, label in zip(video_paths, labels):
        features, _ = prepare_video_features(video_path)
        if features is not None:
            spatial_feat, freq_feat, mask = features
            spatial_features_batch.append(spatial_feat)
            freq_features_batch.append(freq_feat)
            masks_batch.append(mask)
            labels_batch.append(label)
    
    return (
        np.array(spatial_features_batch),
        np.array(freq_features_batch),
        np.array(masks_batch),
        np.array(labels_batch)
    )

def train_model():
    """Main training loop with batch processing"""
    print("\n" + "="*80)
    print(" "*30 + "STARTING TRAINING")
    print("="*80)
    
    # Load dataset
    train_paths, val_paths, train_labels, val_labels = load_dataset()
    
    # Load or create model
    progress = load_progress()
    start_batch = progress['completed_batches']
    
    if start_batch > 0 and os.path.exists(MODEL_PATH):
        print(f"\n🔄 Resuming from batch {start_batch + 1}/{MAX_BATCHES}")
        model = keras.models.load_model(MODEL_PATH)
    else:
        print(f"\n🆕 Starting fresh training")
        model = create_enhanced_model()
    
    # Prepare validation data once
    print(f"\n📊 Preparing validation data ({len(val_paths)} videos)...")
    val_spatial, val_freq, val_masks, val_labels_arr = prepare_batch_data(val_paths, val_labels)
    print(f"✅ Validation data ready: {val_spatial.shape[0]} videos")
    
    # Training loop
    total_start_time = time.time()
    
    for batch_num in range(start_batch, MAX_BATCHES):
        batch_start_time = time.time()
        
        print(f"\n{'='*80}")
        print(f"BATCH {batch_num + 1}/{MAX_BATCHES}")
        print(f"{'='*80}")
        
        # Select batch of training videos
        batch_start_idx = batch_num * BATCH_SIZE
        batch_end_idx = min(batch_start_idx + BATCH_SIZE, len(train_paths))
        
        batch_paths = train_paths[batch_start_idx:batch_end_idx]
        batch_labels = train_labels[batch_start_idx:batch_end_idx]
        
        print(f"\n📦 Processing videos {batch_start_idx + 1} to {batch_end_idx}...")
        
        # Prepare batch data
        train_spatial, train_freq, train_masks, train_labels_arr = prepare_batch_data(
            batch_paths, batch_labels
        )
        
        if len(train_spatial) == 0:
            print(f"❌ No valid videos in batch {batch_num + 1}, skipping...")
            continue
        
        print(f"✅ Batch data ready: {train_spatial.shape[0]} videos")
        print(f"   REAL: {np.sum(train_labels_arr == 0)}")
        print(f"   FAKE: {np.sum(train_labels_arr == 1)}")
        
        # Train on this batch
        print(f"\n🏋️  Training for {EPOCHS_PER_BATCH} epochs...")
        
        history = model.fit(
            [train_spatial, train_freq, train_masks],
            train_labels_arr,
            validation_data=([val_spatial, val_freq, val_masks], val_labels_arr),
            epochs=EPOCHS_PER_BATCH,
            batch_size=8,
            verbose=1
        )
        
        # Get metrics
        val_accuracy = history.history['val_accuracy'][-1]
        val_loss = history.history['val_loss'][-1]
        train_accuracy = history.history['accuracy'][-1]
        train_loss = history.history['loss'][-1]
        
        batch_time = time.time() - batch_start_time
        
        print(f"\n📈 Batch {batch_num + 1} Results:")
        print(f"   Train Accuracy: {train_accuracy:.4f} | Loss: {train_loss:.4f}")
        print(f"   Val Accuracy: {val_accuracy:.4f} | Loss: {val_loss:.4f}")
        print(f"   Time: {batch_time:.1f}s")
        
        # Save checkpoint
        checkpoint_path = os.path.join(
            CHECKPOINT_DIR,
            f'checkpoint_batch{batch_num + 1}_valacc{val_accuracy:.4f}.h5'
        )
        model.save(checkpoint_path)
        print(f"💾 Checkpoint saved: {checkpoint_path}")
        
        # Update progress
        progress['completed_batches'] = batch_num + 1
        progress['last_val_accuracy'] = float(val_accuracy)
        progress['last_accuracy'] = float(train_accuracy)
        progress['last_loss'] = float(train_loss)
        progress['last_val_loss'] = float(val_loss)
        progress['total_time_seconds'] = time.time() - total_start_time + progress.get('total_time_seconds', 0)
        
        if val_accuracy > progress['best_val_accuracy']:
            progress['best_val_accuracy'] = float(val_accuracy)
            model.save(MODEL_PATH)
            print(f"🏆 New best model saved! Val Accuracy: {val_accuracy:.4f}")
        
        progress['history'].append({
            'batch': batch_num + 1,
            'train_accuracy': float(train_accuracy),
            'val_accuracy': float(val_accuracy),
            'train_loss': float(train_loss),
            'val_loss': float(val_loss),
            'time_seconds': batch_time
        })
        
        save_progress(progress)
        
        # Memory cleanup
        del train_spatial, train_freq, train_masks, train_labels_arr
        gc.collect()
        tf.keras.backend.clear_session()
    
    total_time = time.time() - total_start_time + progress.get('total_time_seconds', 0)
    
    print(f"\n{'='*80}")
    print(f"✅ TRAINING COMPLETE!")
    print(f"{'='*80}")
    print(f"\n📊 Final Statistics:")
    print(f"   Total Batches: {MAX_BATCHES}")
    print(f"   Best Val Accuracy: {progress['best_val_accuracy']:.4f}")
    print(f"   Total Time: {total_time/60:.1f} minutes")
    print(f"\n💾 Model saved to: {MODEL_PATH}")
    print(f"📁 Checkpoints saved to: {CHECKPOINT_DIR}/")

# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    try:
        train_model()
    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user")
        print("Progress has been saved. Run the script again to resume.")
    except Exception as e:
        print(f"\n\n❌ Error during training: {str(e)}")
        import traceback
        traceback.print_exc()

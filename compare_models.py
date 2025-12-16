"""
Model Comparison Script
Compares GRU+InceptionV3 vs LSTM+DFT+CNN models
Generates detailed metrics: ROC curves, confusion matrices, inference time
"""

import os
import json
import numpy as np
import tensorflow as tf
import cv2
from tensorflow import keras
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report
import time
import random

# Paths
DATASET1_PATH = './dataset/dataset/train_sample_videos'
DATASET2_PATH = './dataset/Dataset2/train_sample_videos-20251120T040916Z-1-001/train_sample_videos'
MODEL1_PATH = './model/model/deepfake_video_model_improved.h5'  # GRU+InceptionV3
MODEL2_PATH = './model/model/deepfake_video_model_lstm_dft.h5'  # LSTM+DFT+CNN
RESULTS_DIR = './comparison_results'

os.makedirs(RESULTS_DIR, exist_ok=True)

# Constants
IMG_SIZE_INCEPTION = 224
IMG_SIZE_LSTM = 128
MAX_SEQ_LENGTH = 20
NUM_FEATURES = 2048

print("=" * 60)
print("DeepFake Detection Model Comparison")
print("Model 1: GRU + InceptionV3")
print("Model 2: LSTM + DFT + CNN")
print("=" * 60)

# Load metadata
all_metadata = {}

metadata_path1 = os.path.join(DATASET1_PATH, 'metadata.json')
if os.path.exists(metadata_path1):
    with open(metadata_path1, 'r') as f:
        metadata1 = json.load(f)
        all_metadata.update({os.path.join(DATASET1_PATH, k): v for k, v in metadata1.items()})

metadata_path2 = os.path.join(DATASET2_PATH, 'metadata.json')
if os.path.exists(metadata_path2):
    with open(metadata_path2, 'r') as f:
        metadata2 = json.load(f)
        all_metadata.update({os.path.join(DATASET2_PATH, k): v for k, v in metadata2.items()})

# Prepare video paths
video_paths = []
labels = []

for full_path, info in all_metadata.items():
    if os.path.exists(full_path):
        video_paths.append(full_path)
        labels.append(1 if info['label'] == 'FAKE' else 0)

# Use validation split (20%)
random.seed(42)
indices = list(range(len(video_paths)))
random.shuffle(indices)

split_idx = int(len(indices) * 0.8)
val_indices = indices[split_idx:]

X_val_paths = [video_paths[i] for i in val_indices]
y_val = np.array([labels[i] for i in val_indices])

print(f"\n[OK] Validation set: {len(X_val_paths)} videos")
print(f"  - FAKE: {sum(y_val)}, REAL: {len(y_val) - sum(y_val)}")

# Helper functions for Model 1 (GRU+InceptionV3)
def crop_center_square(frame):
    y, x = frame.shape[0:2]
    min_dim = min(y, x)
    start_x = (x // 2) - (min_dim // 2)
    start_y = (y // 2) - (min_dim // 2)
    return frame[start_y : start_y + min_dim, start_x : start_x + min_dim]

def load_video_inception(path, max_frames=MAX_SEQ_LENGTH, resize=(IMG_SIZE_INCEPTION, IMG_SIZE_INCEPTION)):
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

def build_feature_extractor():
    feature_extractor = tf.keras.applications.InceptionV3(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(IMG_SIZE_INCEPTION, IMG_SIZE_INCEPTION, 3),
    )
    preprocess_input = tf.keras.applications.inception_v3.preprocess_input
    inputs = tf.keras.Input((IMG_SIZE_INCEPTION, IMG_SIZE_INCEPTION, 3))
    preprocessed = preprocess_input(inputs)
    outputs = feature_extractor(preprocessed)
    return tf.keras.Model(inputs, outputs, name="feature_extractor")

def prepare_video_inception(frames, feature_extractor):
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

# Helper functions for Model 2 (LSTM+DFT+CNN)
def apply_dft(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dft = cv2.dft(np.float32(gray), flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)
    magnitude = cv2.magnitude(dft_shift[:,:,0], dft_shift[:,:,1])
    magnitude = np.log(magnitude + 1)
    magnitude = cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX)
    return magnitude.astype(np.uint8)

def load_video_lstm_dft(path, max_frames=MAX_SEQ_LENGTH, resize=(IMG_SIZE_LSTM, IMG_SIZE_LSTM)):
    cap = cv2.VideoCapture(path)
    spatial_frames = []
    frequency_frames = []
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = crop_center_square(frame)
            frame = cv2.resize(frame, resize)
            
            rgb_frame = frame[:, :, [2, 1, 0]]
            spatial_frames.append(rgb_frame)
            
            dft_frame = apply_dft(frame)
            frequency_frames.append(dft_frame)
            
            if len(spatial_frames) == max_frames:
                break
    finally:
        cap.release()
    
    return np.array(spatial_frames), np.array(frequency_frames)

def prepare_video_lstm_dft(spatial_frames, frequency_frames):
    # Pad if needed
    if len(spatial_frames) < MAX_SEQ_LENGTH:
        pad_length = MAX_SEQ_LENGTH - len(spatial_frames)
        spatial_frames = np.vstack([spatial_frames, np.zeros((pad_length, IMG_SIZE_LSTM, IMG_SIZE_LSTM, 3))])
        frequency_frames = np.vstack([frequency_frames, np.zeros((pad_length, IMG_SIZE_LSTM, IMG_SIZE_LSTM))])
    
    spatial_frames = spatial_frames.astype(np.float32) / 255.0
    frequency_frames = frequency_frames.astype(np.float32) / 255.0
    frequency_frames = np.expand_dims(frequency_frames, axis=-1)
    
    return spatial_frames[None, ...], frequency_frames[None, ...]

# Load models
print("\n[INFO] Loading models...")

try:
    model1 = keras.models.load_model(MODEL1_PATH)
    print(f"[OK] Model 1 (GRU+InceptionV3) loaded")
except Exception as e:
    print(f"[ERROR] Failed to load Model 1: {e}")
    exit(1)

try:
    model2 = keras.models.load_model(MODEL2_PATH)
    print(f"[OK] Model 2 (LSTM+DFT+CNN) loaded")
except Exception as e:
    print(f"[ERROR] Failed to load Model 2: {e}")
    print(f"[WARNING] Model 2 not trained yet. Run train_model_lstm_dft.py first.")
    model2 = None

feature_extractor = build_feature_extractor()
print(f"[OK] Feature extractor loaded")

# Evaluate both models
def evaluate_model(model, model_name, use_dft=False):
    print(f"\n{'='*60}")
    print(f"Evaluating {model_name}")
    print(f"{'='*60}")
    
    predictions = []
    true_labels = []
    inference_times = []
    
    for idx, (video_path, label) in enumerate(zip(X_val_paths, y_val)):
        try:
            start_time = time.time()
            
            if use_dft:
                spatial_frames, frequency_frames = load_video_lstm_dft(video_path)
                if len(spatial_frames) > 0:
                    spatial_input, freq_input = prepare_video_lstm_dft(spatial_frames, frequency_frames)
                    pred = model.predict([spatial_input, freq_input], verbose=0)[0][0]
                else:
                    continue
            else:
                frames = load_video_inception(video_path)
                if len(frames) > 0:
                    frame_features, frame_mask = prepare_video_inception(frames, feature_extractor)
                    pred = model.predict([frame_features, frame_mask], verbose=0)[0][0]
                else:
                    continue
            
            inference_time = time.time() - start_time
            
            predictions.append(float(pred))
            true_labels.append(label)
            inference_times.append(inference_time)
            
            if (idx + 1) % 10 == 0:
                print(f"  Processed {idx + 1}/{len(X_val_paths)} videos...")
        
        except Exception as e:
            print(f"  [ERROR] {os.path.basename(video_path)}: {e}")
            continue
    
    predictions = np.array(predictions)
    true_labels = np.array(true_labels)
    
    # Binary predictions (threshold 0.5)
    binary_preds = (predictions >= 0.5).astype(int)
    
    # Calculate metrics
    accuracy = np.mean(binary_preds == true_labels)
    
    # Confusion matrix
    cm = confusion_matrix(true_labels, binary_preds)
    
    # ROC curve
    fpr, tpr, thresholds = roc_curve(true_labels, predictions)
    roc_auc = auc(fpr, tpr)
    
    # Classification report
    report = classification_report(true_labels, binary_preds, target_names=['REAL', 'FAKE'])
    
    # Inference time stats
    avg_inference_time = np.mean(inference_times)
    
    results = {
        'model_name': model_name,
        'accuracy': float(accuracy),
        'confusion_matrix': cm.tolist(),
        'roc_auc': float(roc_auc),
        'fpr': fpr.tolist(),
        'tpr': tpr.tolist(),
        'classification_report': report,
        'avg_inference_time': float(avg_inference_time),
        'predictions': predictions.tolist(),
        'true_labels': true_labels.tolist()
    }
    
    print(f"\n[OK] {model_name} Evaluation Complete")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  ROC AUC: {roc_auc:.4f}")
    print(f"  Avg Inference Time: {avg_inference_time:.2f}s per video")
    print(f"\nConfusion Matrix:")
    print(f"  {cm}")
    print(f"\nClassification Report:")
    print(report)
    
    return results

# Evaluate Model 1
results1 = evaluate_model(model1, "GRU + InceptionV3", use_dft=False)

# Evaluate Model 2 (if available)
results2 = None
if model2 is not None:
    results2 = evaluate_model(model2, "LSTM + DFT + CNN", use_dft=True)

# Save results
results_path = os.path.join(RESULTS_DIR, 'comparison_results.json')
with open(results_path, 'w') as f:
    json.dump({
        'model1': results1,
        'model2': results2
    }, f, indent=2)

print(f"\n[OK] Results saved to {results_path}")

# Generate visualizations
print(f"\n{'='*60}")
print("Generating Comparison Visualizations")
print(f"{'='*60}")

# 1. ROC Curve Comparison
plt.figure(figsize=(10, 8))
plt.plot(results1['fpr'], results1['tpr'], label=f"GRU+InceptionV3 (AUC = {results1['roc_auc']:.3f})", linewidth=2)
if results2:
    plt.plot(results2['fpr'], results2['tpr'], label=f"LSTM+DFT+CNN (AUC = {results2['roc_auc']:.3f})", linewidth=2)
plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curve Comparison', fontsize=14, fontweight='bold')
plt.legend(fontsize=10)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'roc_curve_comparison.png'), dpi=300)
print(f"[OK] ROC curve saved")

# 2. Confusion Matrix Comparison
fig, axes = plt.subplots(1, 2 if results2 else 1, figsize=(12 if results2 else 6, 5))

if results2:
    sns.heatmap(results1['confusion_matrix'], annot=True, fmt='d', cmap='Blues', 
                xticklabels=['REAL', 'FAKE'], yticklabels=['REAL', 'FAKE'], ax=axes[0])
    axes[0].set_title('GRU + InceptionV3', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('True Label', fontsize=10)
    axes[0].set_xlabel('Predicted Label', fontsize=10)
    
    sns.heatmap(results2['confusion_matrix'], annot=True, fmt='d', cmap='Greens',
                xticklabels=['REAL', 'FAKE'], yticklabels=['REAL', 'FAKE'], ax=axes[1])
    axes[1].set_title('LSTM + DFT + CNN', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('True Label', fontsize=10)
    axes[1].set_xlabel('Predicted Label', fontsize=10)
else:
    ax = axes if isinstance(axes, plt.Axes) else axes
    sns.heatmap(results1['confusion_matrix'], annot=True, fmt='d', cmap='Blues',
                xticklabels=['REAL', 'FAKE'], yticklabels=['REAL', 'FAKE'], ax=ax)
    ax.set_title('GRU + InceptionV3', fontsize=12, fontweight='bold')
    ax.set_ylabel('True Label', fontsize=10)
    ax.set_xlabel('Predicted Label', fontsize=10)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'confusion_matrix_comparison.png'), dpi=300)
print(f"[OK] Confusion matrices saved")

# 3. Metrics Comparison Bar Chart
metrics_data = {
    'Accuracy': [results1['accuracy']],
    'ROC AUC': [results1['roc_auc']],
    'Inference Time (s)': [results1['avg_inference_time']]
}

if results2:
    metrics_data['Accuracy'].append(results2['accuracy'])
    metrics_data['ROC AUC'].append(results2['roc_auc'])
    metrics_data['Inference Time (s)'].append(results2['avg_inference_time'])

x = np.arange(len(metrics_data))
width = 0.35

fig, ax = plt.subplots(figsize=(12, 6))
bars1 = ax.bar(x - width/2, [metrics_data['Accuracy'][0], metrics_data['ROC AUC'][0], metrics_data['Inference Time (s)'][0]], 
               width, label='GRU + InceptionV3', color='steelblue')

if results2:
    bars2 = ax.bar(x + width/2, [metrics_data['Accuracy'][1], metrics_data['ROC AUC'][1], metrics_data['Inference Time (s)'][1]], 
                   width, label='LSTM + DFT + CNN', color='seagreen')

ax.set_ylabel('Value', fontsize=12)
ax.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(['Accuracy', 'ROC AUC', 'Inference Time (s)'], fontsize=10)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bars in [bars1] + ([bars2] if results2 else []):
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'metrics_comparison.png'), dpi=300)
print(f"[OK] Metrics comparison saved")

# 4. Generate comparison report
report_path = os.path.join(RESULTS_DIR, 'comparison_report.txt')
with open(report_path, 'w') as f:
    f.write("="*60 + "\n")
    f.write("DeepFake Detection Model Comparison Report\n")
    f.write("="*60 + "\n\n")
    
    f.write("Model 1: GRU + InceptionV3\n")
    f.write("-"*60 + "\n")
    f.write(f"Accuracy: {results1['accuracy']:.4f}\n")
    f.write(f"ROC AUC: {results1['roc_auc']:.4f}\n")
    f.write(f"Avg Inference Time: {results1['avg_inference_time']:.2f}s\n")
    f.write(f"\nConfusion Matrix:\n{np.array(results1['confusion_matrix'])}\n")
    f.write(f"\n{results1['classification_report']}\n\n")
    
    if results2:
        f.write("Model 2: LSTM + DFT + CNN\n")
        f.write("-"*60 + "\n")
        f.write(f"Accuracy: {results2['accuracy']:.4f}\n")
        f.write(f"ROC AUC: {results2['roc_auc']:.4f}\n")
        f.write(f"Avg Inference Time: {results2['avg_inference_time']:.2f}s\n")
        f.write(f"\nConfusion Matrix:\n{np.array(results2['confusion_matrix'])}\n")
        f.write(f"\n{results2['classification_report']}\n\n")
        
        f.write("="*60 + "\n")
        f.write("COMPARISON SUMMARY\n")
        f.write("="*60 + "\n")
        f.write(f"Accuracy Difference: {abs(results1['accuracy'] - results2['accuracy']):.4f}\n")
        f.write(f"ROC AUC Difference: {abs(results1['roc_auc'] - results2['roc_auc']):.4f}\n")
        f.write(f"Speed Difference: {abs(results1['avg_inference_time'] - results2['avg_inference_time']):.2f}s\n")
        
        if results1['accuracy'] > results2['accuracy']:
            f.write(f"\nWinner (Accuracy): GRU + InceptionV3\n")
        else:
            f.write(f"\nWinner (Accuracy): LSTM + DFT + CNN\n")
        
        if results1['avg_inference_time'] < results2['avg_inference_time']:
            f.write(f"Faster Model: GRU + InceptionV3\n")
        else:
            f.write(f"Faster Model: LSTM + DFT + CNN\n")

print(f"[OK] Comparison report saved to {report_path}")

print("\n" + "="*60)
print("COMPARISON COMPLETE!")
print("="*60)
print(f"\nResults saved in: {RESULTS_DIR}/")
print(f"  - comparison_results.json")
print(f"  - roc_curve_comparison.png")
print(f"  - confusion_matrix_comparison.png")
print(f"  - metrics_comparison.png")
print(f"  - comparison_report.txt")

"""
Compare Top 3 Checkpoints (Batches 9, 10, 11)
Evaluates and visualizes performance differences across training progression
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
import time

# Constants
IMG_SIZE = 224
MAX_SEQ_LENGTH = 20
NUM_FEATURES = 2048

# Paths
CHECKPOINT_DIR = './model/checkpoints'
CHECKPOINT_MODELS = {
    'Batch 9 (72.29%)': os.path.join(CHECKPOINT_DIR, 'checkpoint_batch9_valacc0.7229.h5'),
    'Batch 10 (75.90%)': os.path.join(CHECKPOINT_DIR, 'checkpoint_batch10_valacc0.7590.h5'),
    'Batch 11 (78.31%)': os.path.join(CHECKPOINT_DIR, 'checkpoint_batch11_valacc0.7831.h5')
}

DATASET_PATH = './dataset/Dataset2/train_sample_videos-20251120T040916Z-1-001/train_sample_videos'
RESULTS_DIR = './comparison_results/checkpoints'

os.makedirs(RESULTS_DIR, exist_ok=True)

def build_feature_extractor():
    """Build InceptionV3 feature extractor"""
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

def crop_center_square(frame):
    """Crop center square from frame"""
    y, x = frame.shape[0:2]
    min_dim = min(y, x)
    start_x = (x // 2) - (min_dim // 2)
    start_y = (y // 2) - (min_dim // 2)
    return frame[start_y : start_y + min_dim, start_x : start_x + min_dim]

def load_video(path, max_frames=MAX_SEQ_LENGTH, resize=(IMG_SIZE, IMG_SIZE)):
    """Load and preprocess video"""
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

def prepare_video(video_path, feature_extractor):
    """Prepare video for model prediction"""
    try:
        frames = load_video(video_path)
        if len(frames) == 0:
            return None, None
        
        frame_features = np.zeros((1, MAX_SEQ_LENGTH, NUM_FEATURES), dtype="float32")
        frame_mask = np.zeros((1, MAX_SEQ_LENGTH), dtype="bool")
        
        video_length = min(len(frames), MAX_SEQ_LENGTH)
        for i in range(video_length):
            frame_features[0, i, :] = feature_extractor.predict(frames[None, i, :], verbose=0)
        frame_mask[0, :video_length] = 1
        
        return frame_features, frame_mask
    except Exception as e:
        print(f"Error processing {video_path}: {str(e)}")
        return None, None

def load_validation_data():
    """Load validation dataset"""
    print("\n" + "="*60)
    print("Loading Validation Dataset")
    print("="*60)
    
    import glob
    video_paths = glob.glob(os.path.join(DATASET_PATH, '*.mp4'))
    
    # Load metadata
    metadata_path = os.path.join(os.path.dirname(DATASET_PATH), 'metadata.json')
    if not os.path.exists(metadata_path):
        metadata_path = os.path.join(DATASET_PATH, 'metadata.json')
    
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    # Prepare labels
    video_labels = []
    valid_paths = []
    for path in video_paths:
        filename = os.path.basename(path)
        if filename in metadata:
            label = 0 if metadata[filename]['label'] == 'REAL' else 1
            valid_paths.append(path)
            video_labels.append(label)
    
    # Use 20% for validation (same split as training)
    from sklearn.model_selection import train_test_split
    _, val_paths, _, val_labels = train_test_split(
        valid_paths, video_labels, test_size=0.2, random_state=42, stratify=video_labels
    )
    
    print(f"Validation videos: {len(val_paths)}")
    print(f"  REAL: {val_labels.count(0)}")
    print(f"  FAKE: {val_labels.count(1)}")
    
    return val_paths, val_labels

def evaluate_model(model, model_name, val_paths, val_labels, feature_extractor):
    """Evaluate a single checkpoint model"""
    print(f"\n{'='*60}")
    print(f"Evaluating: {model_name}")
    print(f"{'='*60}")
    
    predictions = []
    true_labels = []
    inference_times = []
    
    for i, (path, label) in enumerate(zip(val_paths, val_labels)):
        if (i + 1) % 10 == 0:
            print(f"Processing video {i+1}/{len(val_paths)}...")
        
        features, mask = prepare_video(path, feature_extractor)
        if features is None:
            continue
        
        start_time = time.time()
        pred = model.predict([features, mask], verbose=0)[0][0]
        inference_times.append(time.time() - start_time)
        
        predictions.append(pred)
        true_labels.append(label)
    
    predictions = np.array(predictions)
    true_labels = np.array(true_labels)
    pred_labels = (predictions > 0.5).astype(int)
    
    # Calculate metrics
    accuracy = np.mean(pred_labels == true_labels)
    fpr, tpr, _ = roc_curve(true_labels, predictions)
    roc_auc = auc(fpr, tpr)
    avg_inference_time = np.mean(inference_times)
    
    print(f"\n✓ Accuracy: {accuracy:.4f}")
    print(f"✓ AUC: {roc_auc:.4f}")
    print(f"✓ Avg Inference Time: {avg_inference_time:.4f}s")
    
    return {
        'name': model_name,
        'predictions': predictions,
        'true_labels': true_labels,
        'pred_labels': pred_labels,
        'accuracy': accuracy,
        'roc_auc': roc_auc,
        'fpr': fpr,
        'tpr': tpr,
        'avg_inference_time': avg_inference_time,
        'inference_times': inference_times
    }

def plot_comparison(results):
    """Generate comprehensive comparison visualizations"""
    print("\n" + "="*60)
    print("Generating Comparison Visualizations")
    print("="*60)
    
    # 1. ROC Curves Comparison
    plt.figure(figsize=(10, 8))
    colors = ['#e74c3c', '#f39c12', '#27ae60']
    
    for i, result in enumerate(results):
        plt.plot(result['fpr'], result['tpr'], 
                color=colors[i], lw=2, 
                label=f"{result['name']} (AUC = {result['roc_auc']:.3f})")
    
    plt.plot([0, 1], [0, 1], 'k--', lw=1, label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves - Checkpoint Comparison', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'roc_curves_checkpoints.png'), dpi=300)
    print("✓ Saved: roc_curves_checkpoints.png")
    plt.close()
    
    # 2. Confusion Matrices
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for i, (ax, result) in enumerate(zip(axes, results)):
        cm = confusion_matrix(result['true_labels'], result['pred_labels'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=['REAL', 'FAKE'],
                   yticklabels=['REAL', 'FAKE'])
        ax.set_title(f"{result['name']}\nAccuracy: {result['accuracy']:.2%}", 
                    fontsize=12, fontweight='bold')
        ax.set_ylabel('True Label', fontsize=10)
        ax.set_xlabel('Predicted Label', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'confusion_matrices_checkpoints.png'), dpi=300)
    print("✓ Saved: confusion_matrices_checkpoints.png")
    plt.close()
    
    # 3. Performance Metrics Comparison
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    model_names = [r['name'].split(' (')[0] for r in results]
    accuracies = [r['accuracy'] for r in results]
    aucs = [r['roc_auc'] for r in results]
    inference_times = [r['avg_inference_time'] for r in results]
    
    # Accuracy bars
    axes[0, 0].bar(model_names, accuracies, color=['#e74c3c', '#f39c12', '#27ae60'], alpha=0.8)
    axes[0, 0].set_ylabel('Accuracy', fontsize=11)
    axes[0, 0].set_title('Validation Accuracy', fontsize=12, fontweight='bold')
    axes[0, 0].set_ylim([0.6, 0.85])
    for i, v in enumerate(accuracies):
        axes[0, 0].text(i, v + 0.01, f'{v:.2%}', ha='center', fontsize=10)
    
    # AUC bars
    axes[0, 1].bar(model_names, aucs, color=['#e74c3c', '#f39c12', '#27ae60'], alpha=0.8)
    axes[0, 1].set_ylabel('AUC Score', fontsize=11)
    axes[0, 1].set_title('ROC AUC Score', fontsize=12, fontweight='bold')
    axes[0, 1].set_ylim([0.6, 0.9])
    for i, v in enumerate(aucs):
        axes[0, 1].text(i, v + 0.01, f'{v:.3f}', ha='center', fontsize=10)
    
    # Inference time bars
    axes[1, 0].bar(model_names, inference_times, color=['#e74c3c', '#f39c12', '#27ae60'], alpha=0.8)
    axes[1, 0].set_ylabel('Time (seconds)', fontsize=11)
    axes[1, 0].set_title('Average Inference Time', fontsize=12, fontweight='bold')
    for i, v in enumerate(inference_times):
        axes[1, 0].text(i, v + 0.01, f'{v:.3f}s', ha='center', fontsize=10)
    
    # Accuracy progression line
    batch_nums = [9, 10, 11]
    axes[1, 1].plot(batch_nums, accuracies, marker='o', linewidth=2, markersize=8, color='#27ae60')
    axes[1, 1].fill_between(batch_nums, accuracies, alpha=0.3, color='#27ae60')
    axes[1, 1].set_xlabel('Batch Number', fontsize=11)
    axes[1, 1].set_ylabel('Accuracy', fontsize=11)
    axes[1, 1].set_title('Training Progression', fontsize=12, fontweight='bold')
    axes[1, 1].grid(alpha=0.3)
    for i, (x, y) in enumerate(zip(batch_nums, accuracies)):
        axes[1, 1].text(x, y + 0.01, f'{y:.2%}', ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'metrics_comparison_checkpoints.png'), dpi=300)
    print("✓ Saved: metrics_comparison_checkpoints.png")
    plt.close()
    
    # 4. Detailed Classification Reports
    report_text = "="*80 + "\n"
    report_text += "CHECKPOINT COMPARISON - DETAILED CLASSIFICATION REPORTS\n"
    report_text += "="*80 + "\n\n"
    
    for result in results:
        report_text += f"\n{'='*80}\n"
        report_text += f"{result['name']}\n"
        report_text += f"{'='*80}\n"
        report_text += f"Accuracy: {result['accuracy']:.4f}\n"
        report_text += f"AUC Score: {result['roc_auc']:.4f}\n"
        report_text += f"Avg Inference Time: {result['avg_inference_time']:.4f}s\n\n"
        report_text += classification_report(result['true_labels'], result['pred_labels'], 
                                            target_names=['REAL', 'FAKE'])
        report_text += "\n"
    
    # Summary comparison
    report_text += "\n" + "="*80 + "\n"
    report_text += "SUMMARY COMPARISON\n"
    report_text += "="*80 + "\n"
    report_text += f"{'Checkpoint':<25} {'Accuracy':<12} {'AUC':<10} {'Speed':<15}\n"
    report_text += "-"*80 + "\n"
    
    for result in results:
        name = result['name'].split(' (')[0]
        report_text += f"{name:<25} {result['accuracy']:.2%}       {result['roc_auc']:.4f}    {result['avg_inference_time']:.4f}s\n"
    
    report_text += "\n" + "="*80 + "\n"
    report_text += "KEY INSIGHTS\n"
    report_text += "="*80 + "\n"
    
    acc_improvement = ((results[-1]['accuracy'] - results[0]['accuracy']) / results[0]['accuracy']) * 100
    report_text += f"• Accuracy improved by {acc_improvement:.2f}% from Batch 9 to Batch 11\n"
    report_text += f"• Best checkpoint: {results[-1]['name']} with {results[-1]['accuracy']:.2%} accuracy\n"
    report_text += f"• Most consistent improvement in AUC: {results[0]['roc_auc']:.4f} → {results[-1]['roc_auc']:.4f}\n"
    report_text += f"• Average inference time: {np.mean([r['avg_inference_time'] for r in results]):.4f}s\n"
    
    with open(os.path.join(RESULTS_DIR, 'checkpoint_comparison_report.txt'), 'w') as f:
        f.write(report_text)
    print("✓ Saved: checkpoint_comparison_report.txt")
    
    # Save JSON results
    json_results = {
        'checkpoints': [
            {
                'name': r['name'],
                'accuracy': float(r['accuracy']),
                'roc_auc': float(r['roc_auc']),
                'avg_inference_time': float(r['avg_inference_time'])
            }
            for r in results
        ]
    }
    
    with open(os.path.join(RESULTS_DIR, 'checkpoint_comparison_results.json'), 'w') as f:
        json.dump(json_results, f, indent=2)
    print("✓ Saved: checkpoint_comparison_results.json")

def main():
    print("\n" + "="*80)
    print(" "*20 + "CHECKPOINT COMPARISON ANALYSIS")
    print(" "*15 + "Comparing Training Progression (Batches 9, 10, 11)")
    print("="*80)
    
    # Build feature extractor
    print("\nBuilding feature extractor...")
    feature_extractor = build_feature_extractor()
    
    # Load validation data
    val_paths, val_labels = load_validation_data()
    
    # Evaluate each checkpoint
    results = []
    for model_name, model_path in CHECKPOINT_MODELS.items():
        print(f"\nLoading model: {model_path}")
        model = keras.models.load_model(model_path)
        result = evaluate_model(model, model_name, val_paths, val_labels, feature_extractor)
        results.append(result)
    
    # Generate visualizations
    plot_comparison(results)
    
    print("\n" + "="*80)
    print("✓ CHECKPOINT COMPARISON COMPLETE!")
    print("="*80)
    print(f"\nResults saved to: {RESULTS_DIR}/")
    print("  • roc_curves_checkpoints.png")
    print("  • confusion_matrices_checkpoints.png")
    print("  • metrics_comparison_checkpoints.png")
    print("  • checkpoint_comparison_report.txt")
    print("  • checkpoint_comparison_results.json")
    print("\n" + "="*80)

if __name__ == "__main__":
    main()

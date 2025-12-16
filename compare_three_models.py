"""
Compare Three Model Architectures
1. Original Base Model (before additional training)
2. Improved GRU+InceptionV3 Model (after 411 videos training)
3. LSTM+DFT+CNN Model (frequency domain analysis)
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
IMG_SIZE_INCEPTION = 224
IMG_SIZE_LSTM_DFT = 64  # Updated from 128 - matches extreme optimization
MAX_SEQ_LENGTH_INCEPTION = 20
MAX_SEQ_LENGTH_LSTM_DFT = 10  # Updated from 20 - matches extreme optimization
NUM_FEATURES = 2048

# Model paths
MODEL_PATHS = {
    'Original Base': './model/model/deepfake_video_model.h5',
    'Improved GRU+InceptionV3': './model/model/deepfake_video_model_improved.h5',
    'LSTM+DFT+CNN': './model/model/deepfake_video_model_lstm_dft.h5'
}

DATASET_PATH = './dataset/Dataset2/train_sample_videos-20251120T040916Z-1-001/train_sample_videos'
RESULTS_DIR = './comparison_results/architectures'

os.makedirs(RESULTS_DIR, exist_ok=True)

def build_feature_extractor():
    """Build InceptionV3 feature extractor for InceptionV3-based models"""
    feature_extractor = keras.applications.InceptionV3(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(IMG_SIZE_INCEPTION, IMG_SIZE_INCEPTION, 3),
    )
    preprocess_input = keras.applications.inception_v3.preprocess_input
    
    inputs = keras.Input((IMG_SIZE_INCEPTION, IMG_SIZE_INCEPTION, 3))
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

def load_video(path, max_frames=MAX_SEQ_LENGTH_INCEPTION, resize=(IMG_SIZE_INCEPTION, IMG_SIZE_INCEPTION)):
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

def apply_dft(frame):
    """Apply Discrete Fourier Transform to frame"""
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    dft = cv2.dft(np.float32(gray), flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)
    magnitude_spectrum = 20 * np.log(cv2.magnitude(dft_shift[:, :, 0], dft_shift[:, :, 1]) + 1)
    magnitude_spectrum = cv2.normalize(magnitude_spectrum, None, 0, 255, cv2.NORM_MINMAX)
    return magnitude_spectrum.astype(np.uint8)

def prepare_video_inception(video_path, feature_extractor):
    """Prepare video for InceptionV3-based models"""
    try:
        frames = load_video(video_path, resize=(IMG_SIZE_INCEPTION, IMG_SIZE_INCEPTION))
        if len(frames) == 0:
            return None, None
        
        frame_features = np.zeros((1, MAX_SEQ_LENGTH_INCEPTION, NUM_FEATURES), dtype="float32")
        frame_mask = np.zeros((1, MAX_SEQ_LENGTH_INCEPTION), dtype="bool")
        
        video_length = min(len(frames), MAX_SEQ_LENGTH_INCEPTION)
        for i in range(video_length):
            frame_features[0, i, :] = feature_extractor.predict(frames[None, i, :], verbose=0)
        frame_mask[0, :video_length] = 1
        
        return frame_features, frame_mask
    except Exception as e:
        print(f"Error processing {video_path}: {str(e)}")
        return None, None

def prepare_video_lstm_dft(video_path):
    """Prepare video for LSTM+DFT+CNN model (spatial + frequency)"""
    try:
        frames = load_video(video_path, resize=(IMG_SIZE_LSTM_DFT, IMG_SIZE_LSTM_DFT))
        if len(frames) == 0:
            return None, None
        
        video_length = min(len(frames), MAX_SEQ_LENGTH_LSTM_DFT)
        
        # Spatial features (RGB)
        spatial_features = np.zeros((1, MAX_SEQ_LENGTH_LSTM_DFT, IMG_SIZE_LSTM_DFT, IMG_SIZE_LSTM_DFT, 3), dtype="float32")
        # Frequency features (DFT magnitude spectrum)
        freq_features = np.zeros((1, MAX_SEQ_LENGTH_LSTM_DFT, IMG_SIZE_LSTM_DFT, IMG_SIZE_LSTM_DFT, 1), dtype="float32")
        
        for i in range(video_length):
            # Normalize spatial
            spatial_features[0, i] = frames[i] / 255.0
            # Apply DFT
            dft_mag = apply_dft(frames[i])
            freq_features[0, i, :, :, 0] = dft_mag / 255.0
        
        # Pad remaining frames if needed
        if video_length < MAX_SEQ_LENGTH_LSTM_DFT:
            for i in range(video_length, MAX_SEQ_LENGTH_LSTM_DFT):
                spatial_features[0, i] = spatial_features[0, video_length - 1]
                freq_features[0, i] = freq_features[0, video_length - 1]
        
        return [spatial_features, freq_features], None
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

def evaluate_inception_model(model, model_name, val_paths, val_labels, feature_extractor):
    """Evaluate InceptionV3-based model"""
    print(f"\n{'='*60}")
    print(f"Evaluating: {model_name}")
    print(f"{'='*60}")
    
    predictions = []
    true_labels = []
    inference_times = []
    
    for i, (path, label) in enumerate(zip(val_paths, val_labels)):
        if (i + 1) % 10 == 0:
            print(f"Processing video {i+1}/{len(val_paths)}...")
        
        features, mask = prepare_video_inception(path, feature_extractor)
        if features is None:
            continue
        
        start_time = time.time()
        pred = model.predict([features, mask], verbose=0)[0][0]
        inference_times.append(time.time() - start_time)
        
        predictions.append(pred)
        true_labels.append(label)
    
    return process_results(model_name, predictions, true_labels, inference_times)

def evaluate_lstm_dft_model(model, model_name, val_paths, val_labels):
    """Evaluate LSTM+DFT+CNN model"""
    print(f"\n{'='*60}")
    print(f"Evaluating: {model_name}")
    print(f"{'='*60}")
    
    predictions = []
    true_labels = []
    inference_times = []
    
    for i, (path, label) in enumerate(zip(val_paths, val_labels)):
        if (i + 1) % 10 == 0:
            print(f"Processing video {i+1}/{len(val_paths)}...")
        
        features, _ = prepare_video_lstm_dft(path)
        if features is None:
            continue
        
        start_time = time.time()
        pred = model.predict(features, verbose=0)[0][0]
        inference_times.append(time.time() - start_time)
        
        predictions.append(pred)
        true_labels.append(label)
    
    return process_results(model_name, predictions, true_labels, inference_times)

def process_results(model_name, predictions, true_labels, inference_times):
    """Process evaluation results"""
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
    colors = ['#3498db', '#e74c3c', '#9b59b6']
    
    for i, result in enumerate(results):
        plt.plot(result['fpr'], result['tpr'], 
                color=colors[i], lw=2, 
                label=f"{result['name']} (AUC = {result['roc_auc']:.3f})")
    
    plt.plot([0, 1], [0, 1], 'k--', lw=1, label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves - Architecture Comparison', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'roc_curves_architectures.png'), dpi=300)
    print("✓ Saved: roc_curves_architectures.png")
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
    plt.savefig(os.path.join(RESULTS_DIR, 'confusion_matrices_architectures.png'), dpi=300)
    print("✓ Saved: confusion_matrices_architectures.png")
    plt.close()
    
    # 3. Performance Metrics Comparison
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    model_names = [r['name'] for r in results]
    short_names = ['Original\nBase', 'Improved\nGRU+InceptionV3', 'LSTM+DFT\n+CNN']
    accuracies = [r['accuracy'] for r in results]
    aucs = [r['roc_auc'] for r in results]
    inference_times = [r['avg_inference_time'] for r in results]
    
    # Accuracy bars
    bars1 = axes[0, 0].bar(short_names, accuracies, color=colors, alpha=0.8)
    axes[0, 0].set_ylabel('Accuracy', fontsize=11)
    axes[0, 0].set_title('Validation Accuracy', fontsize=12, fontweight='bold')
    axes[0, 0].set_ylim([0, 1.0])
    for i, v in enumerate(accuracies):
        axes[0, 0].text(i, v + 0.02, f'{v:.2%}', ha='center', fontsize=10)
    
    # AUC bars
    bars2 = axes[0, 1].bar(short_names, aucs, color=colors, alpha=0.8)
    axes[0, 1].set_ylabel('AUC Score', fontsize=11)
    axes[0, 1].set_title('ROC AUC Score', fontsize=12, fontweight='bold')
    axes[0, 1].set_ylim([0, 1.0])
    for i, v in enumerate(aucs):
        axes[0, 1].text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=10)
    
    # Inference time bars
    bars3 = axes[1, 0].bar(short_names, inference_times, color=colors, alpha=0.8)
    axes[1, 0].set_ylabel('Time (seconds)', fontsize=11)
    axes[1, 0].set_title('Average Inference Time', fontsize=12, fontweight='bold')
    for i, v in enumerate(inference_times):
        axes[1, 0].text(i, v + 0.05, f'{v:.3f}s', ha='center', fontsize=10)
    
    # Overall comparison radar (normalized metrics)
    axes[1, 1].remove()
    ax_radar = fig.add_subplot(2, 2, 4, projection='polar')
    
    categories = ['Accuracy', 'AUC', 'Speed\n(inverse)']
    N = len(categories)
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]
    
    for i, result in enumerate(results):
        values = [
            result['accuracy'],
            result['roc_auc'],
            1 - (result['avg_inference_time'] / max(inference_times))  # Inverse for "higher is better"
        ]
        values += values[:1]
        
        ax_radar.plot(angles, values, 'o-', linewidth=2, label=short_names[i], color=colors[i])
        ax_radar.fill(angles, values, alpha=0.15, color=colors[i])
    
    ax_radar.set_xticks(angles[:-1])
    ax_radar.set_xticklabels(categories, fontsize=10)
    ax_radar.set_ylim(0, 1)
    ax_radar.set_title('Overall Performance', fontsize=12, fontweight='bold', pad=20)
    ax_radar.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0), fontsize=9)
    ax_radar.grid(True)
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'metrics_comparison_architectures.png'), dpi=300)
    print("✓ Saved: metrics_comparison_architectures.png")
    plt.close()
    
    # 4. Detailed Report
    report_text = "="*80 + "\n"
    report_text += "ARCHITECTURE COMPARISON - DETAILED ANALYSIS\n"
    report_text += "="*80 + "\n\n"
    
    for result in results:
        report_text += f"\n{'='*80}\n"
        report_text += f"{result['name']}\n"
        report_text += f"{'='*80}\n"
        report_text += f"Accuracy: {result['accuracy']:.4f} ({result['accuracy']*100:.2f}%)\n"
        report_text += f"AUC Score: {result['roc_auc']:.4f}\n"
        report_text += f"Avg Inference Time: {result['avg_inference_time']:.4f}s\n\n"
        report_text += classification_report(result['true_labels'], result['pred_labels'], 
                                            target_names=['REAL', 'FAKE'])
        report_text += "\n"
    
    # Summary comparison table
    report_text += "\n" + "="*80 + "\n"
    report_text += "SUMMARY COMPARISON\n"
    report_text += "="*80 + "\n"
    report_text += f"{'Model':<30} {'Accuracy':<12} {'AUC':<10} {'Speed':<15}\n"
    report_text += "-"*80 + "\n"
    
    for result in results:
        report_text += f"{result['name']:<30} {result['accuracy']:.2%}       {result['roc_auc']:.4f}    {result['avg_inference_time']:.4f}s\n"
    
    # Key insights
    report_text += "\n" + "="*80 + "\n"
    report_text += "KEY INSIGHTS\n"
    report_text += "="*80 + "\n"
    
    best_acc_idx = np.argmax([r['accuracy'] for r in results])
    best_auc_idx = np.argmax([r['roc_auc'] for r in results])
    fastest_idx = np.argmin([r['avg_inference_time'] for r in results])
    
    report_text += f"• Best Accuracy: {results[best_acc_idx]['name']} - {results[best_acc_idx]['accuracy']:.2%}\n"
    report_text += f"• Best AUC: {results[best_auc_idx]['name']} - {results[best_auc_idx]['roc_auc']:.4f}\n"
    report_text += f"• Fastest: {results[fastest_idx]['name']} - {results[fastest_idx]['avg_inference_time']:.4f}s\n"
    
    if len(results) >= 2:
        improvement = ((results[1]['accuracy'] - results[0]['accuracy']) / results[0]['accuracy']) * 100
        report_text += f"• Improvement (Base → Improved): {improvement:+.2f}%\n"
    
    report_text += "\nRECOMMENDATION:\n"
    report_text += "-" * 80 + "\n"
    
    if results[best_acc_idx]['name'] == results[fastest_idx]['name']:
        report_text += f"Use {results[best_acc_idx]['name']} - Best accuracy AND fastest inference\n"
    else:
        report_text += f"For accuracy: {results[best_acc_idx]['name']}\n"
        report_text += f"For speed: {results[fastest_idx]['name']}\n"
        report_text += f"Balanced choice: {results[1]['name']}\n"
    
    with open(os.path.join(RESULTS_DIR, 'architecture_comparison_report.txt'), 'w', encoding='utf-8') as f:
        f.write(report_text)
    print("✓ Saved: architecture_comparison_report.txt")
    
    # Save JSON results
    json_results = {
        'models': [
            {
                'name': r['name'],
                'accuracy': float(r['accuracy']),
                'roc_auc': float(r['roc_auc']),
                'avg_inference_time': float(r['avg_inference_time'])
            }
            for r in results
        ],
        'best_accuracy': results[best_acc_idx]['name'],
        'best_auc': results[best_auc_idx]['name'],
        'fastest': results[fastest_idx]['name']
    }
    
    with open(os.path.join(RESULTS_DIR, 'architecture_comparison_results.json'), 'w') as f:
        json.dump(json_results, f, indent=2)
    print("✓ Saved: architecture_comparison_results.json")

def main():
    print("\n" + "="*80)
    print(" "*25 + "ARCHITECTURE COMPARISON")
    print(" "*15 + "Comparing Different Model Architectures")
    print("="*80)
    
    # Load validation data
    val_paths, val_labels = load_validation_data()
    
    # Build feature extractor for InceptionV3 models
    print("\nBuilding feature extractor for InceptionV3 models...")
    feature_extractor = build_feature_extractor()
    
    results = []
    
    # Evaluate each model
    for model_name, model_path in MODEL_PATHS.items():
        if not os.path.exists(model_path):
            print(f"\n⚠️  Warning: {model_name} not found at {model_path}")
            print(f"   Skipping this model...")
            continue
        
        print(f"\nLoading model: {model_path}")
        model = keras.models.load_model(model_path)
        
        if 'LSTM+DFT' in model_name:
            result = evaluate_lstm_dft_model(model, model_name, val_paths, val_labels)
        else:
            result = evaluate_inception_model(model, model_name, val_paths, val_labels, feature_extractor)
        
        results.append(result)
    
    if len(results) == 0:
        print("\n❌ No models found to compare!")
        return
    
    # Generate visualizations
    plot_comparison(results)
    
    print("\n" + "="*80)
    print("✓ ARCHITECTURE COMPARISON COMPLETE!")
    print("="*80)
    print(f"\nResults saved to: {RESULTS_DIR}/")
    print("  • roc_curves_architectures.png")
    print("  • confusion_matrices_architectures.png")
    print("  • metrics_comparison_architectures.png")
    print("  • architecture_comparison_report.txt")
    print("  • architecture_comparison_results.json")
    print("\n" + "="*80)

if __name__ == "__main__":
    main()

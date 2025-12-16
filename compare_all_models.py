"""
Comprehensive Comparison of All Four Models:
1. Original Base Model
2. Improved GRU+InceptionV3 (Model 1)
3. LSTM+DFT+CNN (Model 2)
4. Enhanced GRU+InceptionV3+Attention+DFT (Model 1.5)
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
IMG_SIZE_LSTM_DFT = 64
MAX_SEQ_LENGTH_INCEPTION = 20
MAX_SEQ_LENGTH_LSTM_DFT = 10
NUM_FEATURES = 2048

# Model paths
MODEL_PATHS = {
    'Original Base': './model/model/deepfake_video_model.h5',
    'Model 1 (GRU+InceptionV3)': './model/model/deepfake_video_model_improved.h5',
    'Model 2 (LSTM+DFT+CNN)': './model/model/deepfake_video_model_lstm_dft.h5',
    'Model 1.5 (Enhanced)': './model/model/deepfake_video_model_enhanced.h5'
}

DATASET_PATH = './dataset/Dataset2/train_sample_videos-20251120T040916Z-1-001/train_sample_videos'
RESULTS_DIR = './comparison_results/final'

os.makedirs(RESULTS_DIR, exist_ok=True)

print("\n" + "="*80)
print(" "*20 + "COMPREHENSIVE MODEL COMPARISON")
print(" "*25 + "All 4 Model Architectures")
print("="*80)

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

def load_video(path, max_frames=MAX_SEQ_LENGTH_INCEPTION, resize=(IMG_SIZE_INCEPTION, IMG_SIZE_INCEPTION)):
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
    """Apply Discrete Fourier Transform"""
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    dft = cv2.dft(np.float32(gray), flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)
    magnitude_spectrum = 20 * np.log(cv2.magnitude(dft_shift[:,:,0], dft_shift[:,:,1]) + 1)
    magnitude_spectrum = cv2.normalize(magnitude_spectrum, None, 0, 255, cv2.NORM_MINMAX)
    return magnitude_spectrum.astype(np.uint8)

def build_feature_extractor():
    """Build InceptionV3 feature extractor"""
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

# ============================================================================
# DATA PREPARATION
# ============================================================================

def prepare_video_inception(video_path, feature_extractor):
    """Prepare video for InceptionV3-based models (Original Base, Model 1)"""
    try:
        frames = load_video(video_path, max_frames=MAX_SEQ_LENGTH_INCEPTION, 
                          resize=(IMG_SIZE_INCEPTION, IMG_SIZE_INCEPTION))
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
    """Prepare video for LSTM+DFT+CNN model (Model 2)"""
    try:
        frames = load_video(video_path, max_frames=MAX_SEQ_LENGTH_LSTM_DFT, 
                          resize=(IMG_SIZE_LSTM_DFT, IMG_SIZE_LSTM_DFT))
        if len(frames) == 0:
            return None, None
        
        video_length = min(len(frames), MAX_SEQ_LENGTH_LSTM_DFT)
        
        spatial_features = np.zeros((1, MAX_SEQ_LENGTH_LSTM_DFT, IMG_SIZE_LSTM_DFT, IMG_SIZE_LSTM_DFT, 3), dtype="float32")
        freq_features = np.zeros((1, MAX_SEQ_LENGTH_LSTM_DFT, IMG_SIZE_LSTM_DFT, IMG_SIZE_LSTM_DFT, 1), dtype="float32")
        
        for i in range(video_length):
            spatial_features[0, i] = frames[i] / 255.0
            frame_bgr = cv2.cvtColor(frames[i], cv2.COLOR_RGB2BGR)
            dft_mag = apply_dft(frame_bgr)
            freq_features[0, i, :, :, 0] = dft_mag / 255.0
        
        if video_length < MAX_SEQ_LENGTH_LSTM_DFT:
            for i in range(video_length, MAX_SEQ_LENGTH_LSTM_DFT):
                spatial_features[0, i] = spatial_features[0, video_length - 1]
                freq_features[0, i] = freq_features[0, video_length - 1]
        
        return [spatial_features, freq_features], None
    except Exception as e:
        print(f"Error processing {video_path}: {str(e)}")
        return None, None

def prepare_video_enhanced(video_path, feature_extractor):
    """Prepare video for Enhanced model (Model 1.5)"""
    try:
        frames = load_video(video_path, max_frames=MAX_SEQ_LENGTH_INCEPTION, 
                          resize=(IMG_SIZE_INCEPTION, IMG_SIZE_INCEPTION))
        if len(frames) == 0:
            return None, None
        
        video_length = min(len(frames), MAX_SEQ_LENGTH_INCEPTION)
        
        # Spatial features from InceptionV3
        spatial_features = np.zeros((1, MAX_SEQ_LENGTH_INCEPTION, NUM_FEATURES), dtype="float32")
        # Frequency features from DFT
        freq_features = np.zeros((1, MAX_SEQ_LENGTH_INCEPTION, 128), dtype="float32")
        mask = np.zeros((1, MAX_SEQ_LENGTH_INCEPTION), dtype="bool")
        
        for i in range(video_length):
            # Extract InceptionV3 features
            spatial_features[0, i] = feature_extractor.predict(frames[None, i, :], verbose=0)[0]
            
            # Extract DFT features
            frame_bgr = cv2.cvtColor(frames[i], cv2.COLOR_RGB2BGR)
            dft_mag = apply_dft(frame_bgr)
            dft_resized = cv2.resize(dft_mag, (16, 8))
            freq_features[0, i] = dft_resized.flatten() / 255.0
        
        mask[0, :video_length] = 1
        
        if video_length < MAX_SEQ_LENGTH_INCEPTION:
            for i in range(video_length, MAX_SEQ_LENGTH_INCEPTION):
                spatial_features[0, i] = spatial_features[0, video_length - 1]
                freq_features[0, i] = freq_features[0, video_length - 1]
        
        return [spatial_features, freq_features, mask], None
    except Exception as e:
        print(f"Error processing {video_path}: {str(e)}")
        return None, None

# ============================================================================
# DATA LOADING
# ============================================================================

def load_validation_data():
    """Load validation dataset"""
    print("\n" + "="*60)
    print("Loading Validation Dataset")
    print("="*60)
    
    import glob
    video_paths = glob.glob(os.path.join(DATASET_PATH, '*.mp4'))
    
    metadata_path = os.path.join(DATASET_PATH, 'metadata.json')
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    from sklearn.model_selection import train_test_split
    
    all_paths = []
    all_labels = []
    
    for video_file, info in metadata.items():
        video_path = os.path.join(DATASET_PATH, video_file)
        if os.path.exists(video_path):
            all_paths.append(video_path)
            all_labels.append(1 if info['label'] == 'FAKE' else 0)
    
    _, val_paths, _, val_labels = train_test_split(
        all_paths, all_labels, test_size=0.2, random_state=42, stratify=all_labels
    )
    
    print(f"Validation videos: {len(val_paths)}")
    print(f"  REAL: {sum(1 for l in val_labels if l == 0)}")
    print(f"  FAKE: {sum(1 for l in val_labels if l == 1)}")
    
    return val_paths, np.array(val_labels)

# ============================================================================
# EVALUATION FUNCTIONS
# ============================================================================

def evaluate_inception_model(model, model_name, val_paths, val_labels, feature_extractor):
    """Evaluate InceptionV3-based models (Original Base, Model 1)"""
    print("\n" + "="*60)
    print(f"Evaluating: {model_name}")
    print("="*60)
    
    predictions = []
    true_labels = []
    inference_times = []
    
    for idx, (video_path, label) in enumerate(zip(val_paths, val_labels)):
        if (idx + 1) % 10 == 0:
            print(f"Processing video {idx + 1}/{len(val_paths)}...")
        
        features, mask = prepare_video_inception(video_path, feature_extractor)
        if features is None:
            continue
        
        start_time = time.time()
        pred = model.predict([features, mask], verbose=0)[0][0]
        inference_times.append(time.time() - start_time)
        
        predictions.append(pred)
        true_labels.append(label)
    
    return compute_metrics(model_name, predictions, true_labels, inference_times)

def evaluate_lstm_dft_model(model, model_name, val_paths, val_labels):
    """Evaluate LSTM+DFT+CNN model (Model 2)"""
    print("\n" + "="*60)
    print(f"Evaluating: {model_name}")
    print("="*60)
    
    predictions = []
    true_labels = []
    inference_times = []
    
    for idx, (video_path, label) in enumerate(zip(val_paths, val_labels)):
        if (idx + 1) % 10 == 0:
            print(f"Processing video {idx + 1}/{len(val_paths)}...")
        
        features, _ = prepare_video_lstm_dft(video_path)
        if features is None:
            continue
        
        start_time = time.time()
        pred = model.predict(features, verbose=0)[0][0]
        inference_times.append(time.time() - start_time)
        
        predictions.append(pred)
        true_labels.append(label)
    
    return compute_metrics(model_name, predictions, true_labels, inference_times)

def evaluate_enhanced_model(model, model_name, val_paths, val_labels, feature_extractor):
    """Evaluate Enhanced model (Model 1.5)"""
    print("\n" + "="*60)
    print(f"Evaluating: {model_name}")
    print("="*60)
    
    predictions = []
    true_labels = []
    inference_times = []
    
    for idx, (video_path, label) in enumerate(zip(val_paths, val_labels)):
        if (idx + 1) % 10 == 0:
            print(f"Processing video {idx + 1}/{len(val_paths)}...")
        
        features, _ = prepare_video_enhanced(video_path, feature_extractor)
        if features is None:
            continue
        
        start_time = time.time()
        pred = model.predict(features, verbose=0)[0][0]
        inference_times.append(time.time() - start_time)
        
        predictions.append(pred)
        true_labels.append(label)
    
    return compute_metrics(model_name, predictions, true_labels, inference_times)

def compute_metrics(model_name, predictions, true_labels, inference_times):
    """Compute evaluation metrics"""
    predictions = np.array(predictions)
    true_labels = np.array(true_labels)
    pred_labels = (predictions > 0.5).astype(int)
    
    from sklearn.metrics import accuracy_score, roc_auc_score, precision_recall_fscore_support
    
    accuracy = accuracy_score(true_labels, pred_labels)
    try:
        roc_auc = roc_auc_score(true_labels, predictions)
    except:
        roc_auc = 0.0
    
    precision, recall, f1, _ = precision_recall_fscore_support(true_labels, pred_labels, average='binary', zero_division=0)
    avg_inference_time = np.mean(inference_times)
    
    print(f"\n✓ Accuracy: {accuracy:.4f}")
    print(f"✓ AUC: {roc_auc:.4f}")
    print(f"✓ Precision: {precision:.4f}")
    print(f"✓ Recall: {recall:.4f}")
    print(f"✓ F1-Score: {f1:.4f}")
    print(f"✓ Avg Inference Time: {avg_inference_time:.4f}s")
    
    return {
        'name': model_name,
        'predictions': predictions,
        'true_labels': true_labels,
        'pred_labels': pred_labels,
        'accuracy': accuracy,
        'auc': roc_auc,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'inference_time': avg_inference_time
    }

# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_comprehensive_comparison(results):
    """Generate comprehensive comparison visualizations"""
    print("\n" + "="*60)
    print("Generating Comprehensive Visualizations")
    print("="*60)
    
    sns.set_style("whitegrid")
    colors = ['#95a5a6', '#3498db', '#e74c3c', '#2ecc71']  # Gray, Blue, Red, Green
    
    # 1. ROC Curves
    plt.figure(figsize=(12, 8))
    for idx, result in enumerate(results):
        fpr, tpr, _ = roc_curve(result['true_labels'], result['predictions'])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{result['name']} (AUC = {roc_auc:.3f})", 
                linewidth=2.5, color=colors[idx])
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier', linewidth=1.5)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=13, fontweight='bold')
    plt.ylabel('True Positive Rate', fontsize=13, fontweight='bold')
    plt.title('ROC Curves - All Model Comparison', fontsize=15, fontweight='bold')
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'roc_curves_all_models.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: roc_curves_all_models.png")
    
    # 2. Confusion Matrices
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))
    axes = axes.flatten()
    
    for idx, result in enumerate(results):
        cm = confusion_matrix(result['true_labels'], result['pred_labels'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                   xticklabels=['REAL', 'FAKE'], yticklabels=['REAL', 'FAKE'],
                   cbar_kws={'label': 'Count'})
        axes[idx].set_title(f"{result['name']}\nAccuracy: {result['accuracy']:.2%}", 
                          fontsize=12, fontweight='bold')
        axes[idx].set_ylabel('True Label', fontsize=11)
        axes[idx].set_xlabel('Predicted Label', fontsize=11)
    
    plt.suptitle('Confusion Matrices - All Models', fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'confusion_matrices_all_models.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: confusion_matrices_all_models.png")
    
    # 3. Metrics Comparison
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc', 'inference_time']
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC', 'Inference Time (s)']
    
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    axes = axes.flatten()
    
    for idx, (metric, name) in enumerate(zip(metrics, metric_names)):
        values = [result[metric] for result in results]
        names = [result['name'] for result in results]
        
        bars = axes[idx].bar(range(len(names)), values, color=colors, alpha=0.8, edgecolor='black', linewidth=1.5)
        axes[idx].set_ylabel(name, fontsize=12, fontweight='bold')
        axes[idx].set_xticks(range(len(names)))
        axes[idx].set_xticklabels(names, rotation=20, ha='right', fontsize=10)
        
        if metric != 'inference_time':
            axes[idx].set_ylim(0, 1.1)
        
        axes[idx].grid(axis='y', alpha=0.3)
        
        # Add value labels
        for i, bar in enumerate(bars):
            height = bar.get_height()
            axes[idx].text(bar.get_x() + bar.get_width()/2., height,
                         f'{height:.3f}' if metric != 'inference_time' else f'{height:.4f}s',
                         ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        # Highlight best
        best_idx = max(range(len(values)), key=lambda i: values[i]) if metric != 'inference_time' else min(range(len(values)), key=lambda i: values[i])
        bars[best_idx].set_edgecolor('gold')
        bars[best_idx].set_linewidth(3)
    
    plt.suptitle('Performance Metrics Comparison - All Models', fontsize=17, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'metrics_comparison_all_models.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: metrics_comparison_all_models.png")
    
    # 4. Generate comprehensive report
    generate_report(results)
    
    # 5. Save JSON results
    save_json_results(results)

def generate_report(results):
    """Generate comprehensive text report"""
    report = "="*80 + "\n"
    report += "COMPREHENSIVE MODEL COMPARISON REPORT\n"
    report += "All 4 Deepfake Detection Models\n"
    report += "="*80 + "\n\n"
    
    # Individual model results
    for result in results:
        report += f"\n{result['name']}:\n"
        report += "-" * 40 + "\n"
        report += f"  Accuracy:        {result['accuracy']:.4f} ({result['accuracy']*100:.2f}%)\n"
        report += f"  Precision:       {result['precision']:.4f}\n"
        report += f"  Recall:          {result['recall']:.4f}\n"
        report += f"  F1-Score:        {result['f1']:.4f}\n"
        report += f"  AUC:             {result['auc']:.4f}\n"
        report += f"  Inference Time:  {result['inference_time']:.4f}s\n"
        
        cm = confusion_matrix(result['true_labels'], result['pred_labels'])
        report += f"\n  Confusion Matrix:\n"
        report += f"                Predicted REAL  Predicted FAKE\n"
        report += f"  Actual REAL:        {cm[0][0]:4d}            {cm[0][1]:4d}\n"
        report += f"  Actual FAKE:        {cm[1][0]:4d}            {cm[1][1]:4d}\n"
    
    # Comparison summary
    report += "\n" + "="*80 + "\n"
    report += "COMPARISON SUMMARY\n"
    report += "="*80 + "\n\n"
    
    best_acc = max(results, key=lambda x: x['accuracy'])
    best_auc = max(results, key=lambda x: x['auc'])
    best_f1 = max(results, key=lambda x: x['f1'])
    fastest = min(results, key=lambda x: x['inference_time'])
    
    report += f"🏆 Best Accuracy:        {best_acc['name']} ({best_acc['accuracy']:.2%})\n"
    report += f"🏆 Best AUC:             {best_auc['name']} ({best_auc['auc']:.4f})\n"
    report += f"🏆 Best F1-Score:        {best_f1['name']} ({best_f1['f1']:.4f})\n"
    report += f"⚡ Fastest Inference:    {fastest['name']} ({fastest['inference_time']:.4f}s)\n"
    
    # Model architecture info
    report += "\n" + "="*80 + "\n"
    report += "MODEL ARCHITECTURE DETAILS\n"
    report += "="*80 + "\n\n"
    
    report += "Original Base Model:\n"
    report += "  • Architecture: GRU + InceptionV3 (pre-trained)\n"
    report += "  • Training: Limited initial dataset\n"
    report += "  • Features: Spatial only (no frequency analysis)\n\n"
    
    report += "Model 1 (GRU+InceptionV3):\n"
    report += "  • Architecture: GRU + InceptionV3 (transfer learning)\n"
    report += "  • Training: 330 videos (11 batches)\n"
    report += "  • Features: Spatial (224×224, 20 frames)\n"
    report += "  • Training Val Accuracy: 78.31%\n\n"
    
    report += "Model 2 (LSTM+DFT+CNN):\n"
    report += "  • Architecture: Dual-branch LSTM + DFT + CNN\n"
    report += "  • Training: 90 videos (3 batches, partial due to crashes)\n"
    report += "  • Features: Spatial + Frequency (64×64, 10 frames)\n"
    report += "  • Training Val Accuracy: 100% (overfitting)\n\n"
    
    report += "Model 1.5 (Enhanced):\n"
    report += "  • Architecture: Bi-GRU + InceptionV3 + Attention + DFT\n"
    report += "  • Training: 315 videos (11 batches)\n"
    report += "  • Features: Spatial + Frequency + Attention (224×224, 20 frames)\n"
    report += "  • Training Val Accuracy: 82.28%\n"
    report += "  • Innovations: Self-attention, dual-stream fusion\n\n"
    
    # Key insights
    report += "="*80 + "\n"
    report += "KEY INSIGHTS\n"
    report += "="*80 + "\n\n"
    
    # Calculate improvements
    base_acc = results[0]['accuracy']
    model1_acc = results[1]['accuracy']
    model2_acc = results[2]['accuracy']
    model15_acc = results[3]['accuracy']
    
    report += f"• Model 1 improved by {(model1_acc - base_acc)*100:+.2f}% over Original Base\n"
    report += f"• Model 2 improved by {(model2_acc - base_acc)*100:+.2f}% over Original Base\n"
    report += f"• Model 1.5 improved by {(model15_acc - base_acc)*100:+.2f}% over Original Base\n"
    report += f"• Model 1.5 improved by {(model15_acc - model1_acc)*100:+.2f}% over Model 1\n\n"
    
    report += "Training Stability:\n"
    report += "  ✅ Original Base: Stable (pre-trained)\n"
    report += "  ✅ Model 1: Stable (11/11 batches completed)\n"
    report += "  ❌ Model 2: Unstable (crashed at batch 6-7, only 3 batches usable)\n"
    report += "  ✅ Model 1.5: Stable (11/11 batches completed)\n\n"
    
    report += "Generalization (AUC indicates generalization ability):\n"
    for r in sorted(results, key=lambda x: x['auc'], reverse=True):
        status = "✅ Good" if r['auc'] > 0.65 else "⚠️ Concerning"
        report += f"  {status} {r['name']}: {r['auc']:.4f}\n"
    
    # Recommendation
    report += "\n" + "="*80 + "\n"
    report += "FINAL RECOMMENDATION\n"
    report += "="*80 + "\n\n"
    
    if model15_acc == max([r['accuracy'] for r in results]) and results[3]['auc'] > 0.65:
        report += "🌟 RECOMMENDED: Model 1.5 (Enhanced)\n\n"
        report += "Reasons:\n"
        report += f"  • Highest accuracy ({model15_acc:.2%})\n"
        report += f"  • Good generalization (AUC: {results[3]['auc']:.4f})\n"
        report += f"  • Stable training (all 11 batches completed)\n"
        report += f"  • Advanced features (attention + dual-stream)\n"
        report += f"  • Reasonable inference time ({results[3]['inference_time']:.4f}s)\n\n"
        report += "Use Cases:\n"
        report += "  • Production deployment\n"
        report += "  • Real-time detection systems\n"
        report += "  • High-accuracy applications\n"
    else:
        report += "🌟 RECOMMENDED: Model 1 (GRU+InceptionV3)\n\n"
        report += "Reasons:\n"
        report += "  • Best balance of accuracy and generalization\n"
        report += "  • Proven stability\n"
        report += "  • Simpler architecture (easier to maintain)\n"
    
    report += "\n" + "="*80 + "\n"
    report += "END OF REPORT\n"
    report += "="*80 + "\n"
    
    with open(os.path.join(RESULTS_DIR, 'comprehensive_report.txt'), 'w', encoding='utf-8') as f:
        f.write(report)
    print("✓ Saved: comprehensive_report.txt")

def save_json_results(results):
    """Save results as JSON"""
    json_results = []
    for result in results:
        json_results.append({
            'name': result['name'],
            'accuracy': float(result['accuracy']),
            'precision': float(result['precision']),
            'recall': float(result['recall']),
            'f1_score': float(result['f1']),
            'auc': float(result['auc']),
            'inference_time': float(result['inference_time'])
        })
    
    with open(os.path.join(RESULTS_DIR, 'comprehensive_results.json'), 'w') as f:
        json.dump(json_results, f, indent=2)
    print("✓ Saved: comprehensive_results.json")

# ============================================================================
# MAIN
# ============================================================================

def main():
    # Load validation data
    val_paths, val_labels = load_validation_data()
    
    # Build feature extractor
    print("\n🔧 Building InceptionV3 feature extractor...")
    feature_extractor = build_feature_extractor()
    
    results = []
    
    # Evaluate all models
    print("\n" + "="*80)
    print("EVALUATING ALL MODELS")
    print("="*80)
    
    # 1. Original Base
    try:
        print(f"\n📦 Loading: Original Base Model")
        model_base = keras.models.load_model(MODEL_PATHS['Original Base'])
        result_base = evaluate_inception_model(model_base, 'Original Base', val_paths, val_labels, feature_extractor)
        results.append(result_base)
    except Exception as e:
        print(f"❌ Error loading Original Base: {str(e)}")
    
    # 2. Model 1
    try:
        print(f"\n📦 Loading: Model 1 (GRU+InceptionV3)")
        model1 = keras.models.load_model(MODEL_PATHS['Model 1 (GRU+InceptionV3)'])
        result1 = evaluate_inception_model(model1, 'Model 1 (GRU+InceptionV3)', val_paths, val_labels, feature_extractor)
        results.append(result1)
    except Exception as e:
        print(f"❌ Error loading Model 1: {str(e)}")
    
    # 3. Model 2
    try:
        print(f"\n📦 Loading: Model 2 (LSTM+DFT+CNN)")
        model2 = keras.models.load_model(MODEL_PATHS['Model 2 (LSTM+DFT+CNN)'])
        result2 = evaluate_lstm_dft_model(model2, 'Model 2 (LSTM+DFT+CNN)', val_paths, val_labels)
        results.append(result2)
    except Exception as e:
        print(f"❌ Error loading Model 2: {str(e)}")
    
    # 4. Model 1.5
    try:
        print(f"\n📦 Loading: Model 1.5 (Enhanced)")
        model15 = keras.models.load_model(MODEL_PATHS['Model 1.5 (Enhanced)'])
        result15 = evaluate_enhanced_model(model15, 'Model 1.5 (Enhanced)', val_paths, val_labels, feature_extractor)
        results.append(result15)
    except Exception as e:
        print(f"❌ Error loading Model 1.5: {str(e)}")
    
    # Generate visualizations
    if len(results) > 0:
        plot_comprehensive_comparison(results)
    
    print("\n" + "="*80)
    print("✅ COMPREHENSIVE COMPARISON COMPLETE!")
    print("="*80)
    print(f"\nResults saved to: {RESULTS_DIR}/")
    print("  • roc_curves_all_models.png")
    print("  • confusion_matrices_all_models.png")
    print("  • metrics_comparison_all_models.png")
    print("  • comprehensive_report.txt")
    print("  • comprehensive_results.json")
    print("\n" + "="*80)

if __name__ == "__main__":
    main()

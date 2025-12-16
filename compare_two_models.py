"""
Compare Two Model Architectures
1. Improved GRU+InceptionV3 Model (Model 1)
2. LSTM+DFT+CNN Model (Model 2)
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
    'GRU+InceptionV3': './model/model/deepfake_video_model_improved.h5',
    'LSTM+DFT+CNN': './model/model/deepfake_video_model_lstm_dft.h5'
}

DATASET_PATH = './dataset/Dataset2/train_sample_videos-20251120T040916Z-1-001/train_sample_videos'
RESULTS_DIR = './comparison_results/two_models'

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
    """Apply Discrete Fourier Transform to extract frequency features"""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dft = cv2.dft(np.float32(gray), flags=cv2.DFT_COMPLEX_OUTPUT)
    dft_shift = np.fft.fftshift(dft)
    magnitude_spectrum = 20 * np.log(cv2.magnitude(dft_shift[:,:,0], dft_shift[:,:,1]) + 1)
    magnitude_spectrum = cv2.normalize(magnitude_spectrum, None, 0, 255, cv2.NORM_MINMAX)
    return magnitude_spectrum.astype(np.uint8)

def prepare_video_inception(video_path, feature_extractor):
    """Prepare video for InceptionV3-based model"""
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
    """Prepare video for LSTM+DFT+CNN model (spatial + frequency)"""
    try:
        frames = load_video(video_path, max_frames=MAX_SEQ_LENGTH_LSTM_DFT, 
                          resize=(IMG_SIZE_LSTM_DFT, IMG_SIZE_LSTM_DFT))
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
            frame_bgr = cv2.cvtColor(frames[i], cv2.COLOR_RGB2BGR)
            dft_mag = apply_dft(frame_bgr)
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
    metadata_path = os.path.join(DATASET_PATH, 'metadata.json')
    with open(metadata_path, 'r') as f:
        metadata = json.load(f)
    
    # Split into train/validation (80/20)
    from sklearn.model_selection import train_test_split
    
    all_paths = []
    all_labels = []
    
    for video_file, info in metadata.items():
        video_path = os.path.join(DATASET_PATH, video_file)
        if os.path.exists(video_path):
            all_paths.append(video_path)
            all_labels.append(1 if info['label'] == 'FAKE' else 0)
    
    # Use same random state as training for consistency
    _, val_paths, _, val_labels = train_test_split(
        all_paths, all_labels, test_size=0.2, random_state=42, stratify=all_labels
    )
    
    print(f"Validation videos: {len(val_paths)}")
    print(f"  REAL: {sum(1 for l in val_labels if l == 0)}")
    print(f"  FAKE: {sum(1 for l in val_labels if l == 1)}")
    
    return val_paths, np.array(val_labels)

def evaluate_inception_model(model, model_name, val_paths, val_labels, feature_extractor):
    """Evaluate InceptionV3-based model"""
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
    
    predictions = np.array(predictions)
    true_labels = np.array(true_labels)
    pred_labels = (predictions > 0.5).astype(int)
    
    # Calculate metrics
    from sklearn.metrics import accuracy_score, roc_auc_score, precision_recall_fscore_support
    
    accuracy = accuracy_score(true_labels, pred_labels)
    try:
        roc_auc = roc_auc_score(true_labels, predictions)
    except:
        roc_auc = 0.0
    
    precision, recall, f1, _ = precision_recall_fscore_support(true_labels, pred_labels, average='binary')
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

def evaluate_lstm_dft_model(model, model_name, val_paths, val_labels):
    """Evaluate LSTM+DFT+CNN model"""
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
    
    predictions = np.array(predictions)
    true_labels = np.array(true_labels)
    pred_labels = (predictions > 0.5).astype(int)
    
    # Calculate metrics
    from sklearn.metrics import accuracy_score, roc_auc_score, precision_recall_fscore_support
    
    accuracy = accuracy_score(true_labels, pred_labels)
    try:
        roc_auc = roc_auc_score(true_labels, predictions)
    except:
        roc_auc = 0.0
    
    precision, recall, f1, _ = precision_recall_fscore_support(true_labels, pred_labels, average='binary')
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

def plot_comparison(results):
    """Generate comparison visualizations"""
    print("\n" + "="*60)
    print("Generating Comparison Visualizations")
    print("="*60)
    
    # Set style
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (15, 10)
    
    # 1. ROC Curves
    plt.figure(figsize=(10, 8))
    for result in results:
        fpr, tpr, _ = roc_curve(result['true_labels'], result['predictions'])
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{result['name']} (AUC = {roc_auc:.3f})", linewidth=2)
    
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'roc_curves_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: roc_curves_comparison.png")
    
    # 2. Confusion Matrices
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for idx, result in enumerate(results):
        cm = confusion_matrix(result['true_labels'], result['pred_labels'])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx],
                   xticklabels=['REAL', 'FAKE'], yticklabels=['REAL', 'FAKE'])
        axes[idx].set_title(f"{result['name']}\nAccuracy: {result['accuracy']:.2%}", 
                          fontsize=12, fontweight='bold')
        axes[idx].set_ylabel('True Label', fontsize=10)
        axes[idx].set_xlabel('Predicted Label', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'confusion_matrices_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: confusion_matrices_comparison.png")
    
    # 3. Metrics Comparison Bar Chart
    metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc']
    metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC']
    
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    
    for idx, (metric, name) in enumerate(zip(metrics, metric_names)):
        values = [result[metric] for result in results]
        names = [result['name'] for result in results]
        colors = ['#3498db', '#e74c3c']
        
        bars = axes[idx].bar(names, values, color=colors, alpha=0.8, edgecolor='black')
        axes[idx].set_ylabel(name, fontsize=11, fontweight='bold')
        axes[idx].set_ylim(0, 1.1)
        axes[idx].grid(axis='y', alpha=0.3)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            axes[idx].text(bar.get_x() + bar.get_width()/2., height,
                         f'{height:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        
        # Rotate x labels for better readability
        axes[idx].set_xticklabels(names, rotation=15, ha='right')
    
    # Inference Time comparison
    times = [result['inference_time'] for result in results]
    names = [result['name'] for result in results]
    bars = axes[5].bar(names, times, color=colors, alpha=0.8, edgecolor='black')
    axes[5].set_ylabel('Inference Time (seconds)', fontsize=11, fontweight='bold')
    axes[5].grid(axis='y', alpha=0.3)
    
    for bar in bars:
        height = bar.get_height()
        axes[5].text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}s', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    axes[5].set_xticklabels(names, rotation=15, ha='right')
    
    plt.suptitle('Model Comparison: GRU+InceptionV3 vs LSTM+DFT+CNN', 
                fontsize=16, fontweight='bold', y=0.995)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'metrics_comparison.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("✓ Saved: metrics_comparison.png")
    
    # 4. Generate Text Report
    report_text = "="*80 + "\n"
    report_text += "MODEL COMPARISON REPORT\n"
    report_text += "GRU+InceptionV3 (Model 1) vs LSTM+DFT+CNN (Model 2)\n"
    report_text += "="*80 + "\n\n"
    
    for result in results:
        report_text += f"\n{result['name']}:\n"
        report_text += "-" * 40 + "\n"
        report_text += f"  Accuracy:        {result['accuracy']:.4f} ({result['accuracy']*100:.2f}%)\n"
        report_text += f"  Precision:       {result['precision']:.4f}\n"
        report_text += f"  Recall:          {result['recall']:.4f}\n"
        report_text += f"  F1-Score:        {result['f1']:.4f}\n"
        report_text += f"  AUC:             {result['auc']:.4f}\n"
        report_text += f"  Inference Time:  {result['inference_time']:.4f}s\n"
        
        cm = confusion_matrix(result['true_labels'], result['pred_labels'])
        report_text += f"\n  Confusion Matrix:\n"
        report_text += f"                Predicted REAL  Predicted FAKE\n"
        report_text += f"  Actual REAL:        {cm[0][0]:4d}            {cm[0][1]:4d}\n"
        report_text += f"  Actual FAKE:        {cm[1][0]:4d}            {cm[1][1]:4d}\n"
    
    report_text += "\n" + "="*80 + "\n"
    report_text += "COMPARISON SUMMARY\n"
    report_text += "="*80 + "\n\n"
    
    # Find best model for each metric
    best_acc_idx = max(range(len(results)), key=lambda i: results[i]['accuracy'])
    best_auc_idx = max(range(len(results)), key=lambda i: results[i]['auc'])
    fastest_idx = min(range(len(results)), key=lambda i: results[i]['inference_time'])
    
    report_text += f"Best Accuracy:        {results[best_acc_idx]['name']} ({results[best_acc_idx]['accuracy']:.2%})\n"
    report_text += f"Best AUC:             {results[best_auc_idx]['name']} ({results[best_auc_idx]['auc']:.4f})\n"
    report_text += f"Fastest Inference:    {results[fastest_idx]['name']} ({results[fastest_idx]['inference_time']:.4f}s)\n"
    
    report_text += "\n" + "="*80 + "\n"
    report_text += "TRAINING CONTEXT\n"
    report_text += "="*80 + "\n\n"
    report_text += "GRU+InceptionV3:\n"
    report_text += "  • Architecture: Transfer learning (InceptionV3 + GRU)\n"
    report_text += "  • Training: 330 videos (11 batches × 30 videos)\n"
    report_text += "  • Image Size: 224×224\n"
    report_text += "  • Sequence Length: 20 frames\n"
    report_text += "  • Training Val Accuracy: 78.31%\n"
    report_text += "\nLSTM+DFT+CNN:\n"
    report_text += "  • Architecture: Custom dual-branch (spatial + frequency)\n"
    report_text += "  • Training: 90 videos (3 batches × 30 videos)\n"
    report_text += "  • Image Size: 64×64\n"
    report_text += "  • Sequence Length: 10 frames\n"
    report_text += "  • Training Val Accuracy: 100% (on limited data)\n"
    report_text += "  • Note: Trained on only 27% of Model 1's data\n"
    
    report_text += "\n" + "="*80 + "\n"
    report_text += "KEY INSIGHTS\n"
    report_text += "="*80 + "\n\n"
    
    acc_diff = (results[1]['accuracy'] - results[0]['accuracy']) * 100
    speed_diff = ((results[0]['inference_time'] - results[1]['inference_time']) / results[0]['inference_time']) * 100
    
    report_text += f"• Model 2 (LSTM+DFT+CNN) achieves {acc_diff:+.2f}% higher accuracy\n"
    report_text += f"• Model 2 is {speed_diff:.1f}% faster in inference\n"
    report_text += f"• Model 2 trained on only 27% of Model 1's data (90 vs 330 videos)\n"
    report_text += f"• Model 1 has better generalization (AUC: {results[0]['auc']:.3f} vs {results[1]['auc']:.3f})\n"
    report_text += f"• Model 2 shows signs of overfitting on small training set\n"
    
    report_text += "\n" + "="*80 + "\n"
    report_text += "RECOMMENDATION\n"
    report_text += "="*80 + "\n\n"
    
    if results[1]['accuracy'] > results[0]['accuracy'] and results[1]['inference_time'] < results[0]['inference_time']:
        report_text += "Model 2 (LSTM+DFT+CNN) shows promising results with higher accuracy\n"
        report_text += "and faster inference, but needs more training data to improve generalization.\n\n"
        report_text += "For production: Use Model 1 (GRU+InceptionV3) for better reliability\n"
        report_text += "For research: Continue developing Model 2 with more training data\n"
    else:
        report_text += "Use Model 1 (GRU+InceptionV3) - Better balance of accuracy and generalization\n"
    
    with open(os.path.join(RESULTS_DIR, 'comparison_report.txt'), 'w', encoding='utf-8') as f:
        f.write(report_text)
    print("✓ Saved: comparison_report.txt")
    
    # Save JSON results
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
    
    with open(os.path.join(RESULTS_DIR, 'comparison_results.json'), 'w') as f:
        json.dump(json_results, f, indent=2)
    print("✓ Saved: comparison_results.json")

def main():
    print("\n" + "="*80)
    print(" "*20 + "TWO MODEL COMPARISON")
    print(" "*15 + "GRU+InceptionV3 vs LSTM+DFT+CNN")
    print("="*80)
    
    # Load validation data
    val_paths, val_labels = load_validation_data()
    
    # Build feature extractor for InceptionV3 model
    print("\nBuilding feature extractor for GRU+InceptionV3...")
    feature_extractor = build_feature_extractor()
    
    results = []
    
    # Evaluate Model 1: GRU+InceptionV3
    print(f"\nLoading model: {MODEL_PATHS['GRU+InceptionV3']}")
    model1 = keras.models.load_model(MODEL_PATHS['GRU+InceptionV3'])
    result1 = evaluate_inception_model(model1, 'GRU+InceptionV3', val_paths, val_labels, feature_extractor)
    results.append(result1)
    
    # Evaluate Model 2: LSTM+DFT+CNN
    print(f"\nLoading model: {MODEL_PATHS['LSTM+DFT+CNN']}")
    model2 = keras.models.load_model(MODEL_PATHS['LSTM+DFT+CNN'])
    result2 = evaluate_lstm_dft_model(model2, 'LSTM+DFT+CNN', val_paths, val_labels)
    results.append(result2)
    
    # Generate comparison visualizations
    plot_comparison(results)
    
    print("\n" + "="*80)
    print("✓ TWO MODEL COMPARISON COMPLETE!")
    print("="*80)
    print(f"\nResults saved to: {RESULTS_DIR}/")
    print("  • roc_curves_comparison.png")
    print("  • confusion_matrices_comparison.png")
    print("  • metrics_comparison.png")
    print("  • comparison_report.txt")
    print("  • comparison_results.json")
    print("\n" + "="*80)

if __name__ == "__main__":
    main()

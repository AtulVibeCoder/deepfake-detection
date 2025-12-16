"""
Comprehensive Evaluation of Model 1 (GRU+InceptionV3)
Calculate: Accuracy, Precision, Recall, F1-Score, ROC-AUC
"""

import os
import json
import numpy as np
import tensorflow as tf
from tensorflow import keras
import cv2
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc
)
import seaborn as sns

# Constants
IMG_SIZE = 224
MAX_SEQ_LENGTH = 20
NUM_FEATURES = 2048

# Paths
MODEL_PATH = './model/model/deepfake_video_model_improved.h5'
DATASET_PATH = './dataset/Dataset2/train_sample_videos-20251120T040916Z-1-001/train_sample_videos'
RESULTS_DIR = './evaluation_results'

os.makedirs(RESULTS_DIR, exist_ok=True)

def build_feature_extractor():
    """Build InceptionV3 feature extractor"""
    print("Building feature extractor...")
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

def evaluate_model(model, val_paths, val_labels, feature_extractor):
    """Evaluate model and calculate all metrics"""
    print("\n" + "="*60)
    print("Evaluating Model 1 (GRU+InceptionV3)")
    print("="*60)
    
    predictions = []
    true_labels = []
    
    for i, (path, label) in enumerate(zip(val_paths, val_labels)):
        if (i + 1) % 10 == 0:
            print(f"Processing video {i+1}/{len(val_paths)}...")
        
        features, mask = prepare_video(path, feature_extractor)
        if features is None:
            continue
        
        pred = model.predict([features, mask], verbose=0)[0][0]
        predictions.append(pred)
        true_labels.append(label)
    
    predictions = np.array(predictions)
    true_labels = np.array(true_labels)
    pred_labels = (predictions > 0.5).astype(int)
    
    # Calculate metrics
    accuracy = accuracy_score(true_labels, pred_labels)
    precision = precision_score(true_labels, pred_labels, zero_division=0)
    recall = recall_score(true_labels, pred_labels, zero_division=0)
    f1 = f1_score(true_labels, pred_labels, zero_division=0)
    
    # ROC curve
    fpr, tpr, thresholds = roc_curve(true_labels, predictions)
    roc_auc = auc(fpr, tpr)
    
    # Confusion matrix
    cm = confusion_matrix(true_labels, pred_labels)
    
    print("\n" + "="*60)
    print("MODEL 1 EVALUATION RESULTS")
    print("="*60)
    print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision: {precision:.4f} ({precision*100:.2f}%)")
    print(f"Recall:    {recall:.4f} ({recall*100:.2f}%)")
    print(f"F1-Score:  {f1:.4f} ({f1*100:.2f}%)")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print("="*60)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc,
        'fpr': fpr,
        'tpr': tpr,
        'confusion_matrix': cm,
        'predictions': predictions,
        'true_labels': true_labels,
        'pred_labels': pred_labels
    }

def plot_results(results):
    """Generate visualization of results"""
    print("\n" + "="*60)
    print("Generating Visualizations")
    print("="*60)
    
    # Create figure with subplots
    fig = plt.figure(figsize=(16, 10))
    
    # 1. ROC Curve
    ax1 = plt.subplot(2, 3, 1)
    ax1.plot(results['fpr'], results['tpr'], color='#e74c3c', lw=2, 
             label=f'Model 1 (AUC = {results["roc_auc"]:.3f})')
    ax1.plot([0, 1], [0, 1], 'k--', lw=1, label='Random Classifier')
    ax1.set_xlim([0.0, 1.0])
    ax1.set_ylim([0.0, 1.05])
    ax1.set_xlabel('False Positive Rate', fontsize=11)
    ax1.set_ylabel('True Positive Rate', fontsize=11)
    ax1.set_title('ROC Curve', fontsize=12, fontweight='bold')
    ax1.legend(loc="lower right", fontsize=10)
    ax1.grid(alpha=0.3)
    
    # 2. Confusion Matrix
    ax2 = plt.subplot(2, 3, 2)
    sns.heatmap(results['confusion_matrix'], annot=True, fmt='d', cmap='Blues', ax=ax2,
                xticklabels=['REAL', 'FAKE'], yticklabels=['REAL', 'FAKE'],
                cbar_kws={'label': 'Count'})
    ax2.set_title('Confusion Matrix', fontsize=12, fontweight='bold')
    ax2.set_ylabel('True Label', fontsize=11)
    ax2.set_xlabel('Predicted Label', fontsize=11)
    
    # 3. Metrics Bar Chart
    ax3 = plt.subplot(2, 3, 3)
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
    values = [results['accuracy'], results['precision'], results['recall'], 
              results['f1_score'], results['roc_auc']]
    colors = ['#3498db', '#e74c3c', '#f39c12', '#27ae60', '#9b59b6']
    bars = ax3.bar(metrics, values, color=colors, alpha=0.8)
    ax3.set_ylim([0, 1.0])
    ax3.set_ylabel('Score', fontsize=11)
    ax3.set_title('Performance Metrics', fontsize=12, fontweight='bold')
    ax3.tick_params(axis='x', rotation=45)
    for i, (bar, val) in enumerate(zip(bars, values)):
        ax3.text(bar.get_x() + bar.get_width()/2, val + 0.02, f'{val:.3f}',
                ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # 4. Prediction Distribution
    ax4 = plt.subplot(2, 3, 4)
    fake_preds = results['predictions'][results['true_labels'] == 1]
    real_preds = results['predictions'][results['true_labels'] == 0]
    ax4.hist(real_preds, bins=20, alpha=0.7, color='#27ae60', label='REAL videos', edgecolor='black')
    ax4.hist(fake_preds, bins=20, alpha=0.7, color='#e74c3c', label='FAKE videos', edgecolor='black')
    ax4.axvline(x=0.5, color='black', linestyle='--', linewidth=2, label='Decision Threshold')
    ax4.set_xlabel('Prediction Score', fontsize=11)
    ax4.set_ylabel('Frequency', fontsize=11)
    ax4.set_title('Prediction Distribution', fontsize=12, fontweight='bold')
    ax4.legend(fontsize=9)
    ax4.grid(alpha=0.3, axis='y')
    
    # 5. Precision-Recall
    ax5 = plt.subplot(2, 3, 5)
    tn, fp, fn, tp = results['confusion_matrix'].ravel()
    precision_class = [tn/(tn+fn) if (tn+fn) > 0 else 0, tp/(tp+fp) if (tp+fp) > 0 else 0]
    recall_class = [tn/(tn+fp) if (tn+fp) > 0 else 0, tp/(tp+fn) if (tp+fn) > 0 else 0]
    x = np.arange(2)
    width = 0.35
    ax5.bar(x - width/2, precision_class, width, label='Precision', color='#3498db', alpha=0.8)
    ax5.bar(x + width/2, recall_class, width, label='Recall', color='#e74c3c', alpha=0.8)
    ax5.set_ylabel('Score', fontsize=11)
    ax5.set_title('Precision & Recall by Class', fontsize=12, fontweight='bold')
    ax5.set_xticks(x)
    ax5.set_xticklabels(['REAL', 'FAKE'])
    ax5.legend(fontsize=10)
    ax5.set_ylim([0, 1.0])
    for i in range(2):
        ax5.text(i - width/2, precision_class[i] + 0.02, f'{precision_class[i]:.2f}',
                ha='center', fontsize=9)
        ax5.text(i + width/2, recall_class[i] + 0.02, f'{recall_class[i]:.2f}',
                ha='center', fontsize=9)
    
    # 6. Summary Text
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')
    summary_text = f"""
    MODEL 1: GRU + InceptionV3
    ════════════════════════════
    
    PERFORMANCE METRICS
    ────────────────────────────
    Accuracy:     {results['accuracy']:.4f}  ({results['accuracy']*100:.2f}%)
    Precision:    {results['precision']:.4f}  ({results['precision']*100:.2f}%)
    Recall:       {results['recall']:.4f}  ({results['recall']*100:.2f}%)
    F1-Score:     {results['f1_score']:.4f}  ({results['f1_score']*100:.2f}%)
    ROC-AUC:      {results['roc_auc']:.4f}
    
    CONFUSION MATRIX
    ────────────────────────────
    True Negatives:   {tn}
    False Positives:  {fp}
    False Negatives:  {fn}
    True Positives:   {tp}
    
    INTERPRETATION
    ────────────────────────────
    • {tp} of {tp+fn} FAKE videos detected
    • {tn} of {tn+fp} REAL videos verified
    • False Positive Rate: {fp/(fp+tn)*100:.1f}%
    • False Negative Rate: {fn/(fn+tp)*100:.1f}%
    """
    ax6.text(0.1, 0.95, summary_text, transform=ax6.transAxes,
            fontsize=10, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
    
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'model1_evaluation.png'), dpi=300, bbox_inches='tight')
    print("✓ Saved: model1_evaluation.png")
    plt.close()
    
    # Save detailed report
    report = "="*80 + "\n"
    report += "MODEL 1 (GRU + InceptionV3) - COMPREHENSIVE EVALUATION\n"
    report += "="*80 + "\n\n"
    
    report += "PERFORMANCE METRICS\n"
    report += "-"*80 + "\n"
    report += f"Accuracy:     {results['accuracy']:.6f}  ({results['accuracy']*100:.2f}%)\n"
    report += f"Precision:    {results['precision']:.6f}  ({results['precision']*100:.2f}%)\n"
    report += f"Recall:       {results['recall']:.6f}  ({results['recall']*100:.2f}%)\n"
    report += f"F1-Score:     {results['f1_score']:.6f}  ({results['f1_score']*100:.2f}%)\n"
    report += f"ROC-AUC:      {results['roc_auc']:.6f}\n\n"
    
    report += "CONFUSION MATRIX\n"
    report += "-"*80 + "\n"
    report += f"                 Predicted REAL    Predicted FAKE\n"
    report += f"Actual REAL      {tn:^15}    {fp:^15}\n"
    report += f"Actual FAKE      {fn:^15}    {tp:^15}\n\n"
    
    report += "DETAILED CLASSIFICATION REPORT\n"
    report += "-"*80 + "\n"
    report += classification_report(results['true_labels'], results['pred_labels'],
                                   target_names=['REAL', 'FAKE'], digits=4)
    
    report += "\n" + "="*80 + "\n"
    report += "INTERPRETATION\n"
    report += "="*80 + "\n"
    report += f"• Detection Rate (Recall for FAKE): {tp/(tp+fn)*100:.2f}%\n"
    report += f"• False Alarm Rate: {fp/(fp+tn)*100:.2f}%\n"
    report += f"• Missed Detections: {fn} out of {tp+fn} FAKE videos\n"
    report += f"• Incorrectly Flagged: {fp} out of {tn+fp} REAL videos\n"
    
    with open(os.path.join(RESULTS_DIR, 'model1_evaluation_report.txt'), 'w') as f:
        f.write(report)
    print("✓ Saved: model1_evaluation_report.txt")
    
    # Save JSON
    json_results = {
        'model': 'GRU + InceptionV3 (Improved)',
        'accuracy': float(results['accuracy']),
        'precision': float(results['precision']),
        'recall': float(results['recall']),
        'f1_score': float(results['f1_score']),
        'roc_auc': float(results['roc_auc']),
        'confusion_matrix': {
            'true_negatives': int(tn),
            'false_positives': int(fp),
            'false_negatives': int(fn),
            'true_positives': int(tp)
        }
    }
    
    with open(os.path.join(RESULTS_DIR, 'model1_metrics.json'), 'w') as f:
        json.dump(json_results, f, indent=2)
    print("✓ Saved: model1_metrics.json")

def main():
    print("\n" + "="*80)
    print(" "*20 + "MODEL 1 COMPREHENSIVE EVALUATION")
    print(" "*25 + "GRU + InceptionV3")
    print("="*80)
    
    # Load model
    print(f"\nLoading model: {MODEL_PATH}")
    model = keras.models.load_model(MODEL_PATH)
    
    # Build feature extractor
    feature_extractor = build_feature_extractor()
    
    # Load validation data
    val_paths, val_labels = load_validation_data()
    
    # Evaluate
    results = evaluate_model(model, val_paths, val_labels, feature_extractor)
    
    # Generate visualizations
    plot_results(results)
    
    print("\n" + "="*80)
    print("✓ EVALUATION COMPLETE!")
    print("="*80)
    print(f"\nResults saved to: {RESULTS_DIR}/")
    print("  • model1_evaluation.png - Comprehensive visualization")
    print("  • model1_evaluation_report.txt - Detailed text report")
    print("  • model1_metrics.json - JSON metrics")
    print("\n" + "="*80)

if __name__ == "__main__":
    main()

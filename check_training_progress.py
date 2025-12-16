"""
Quick script to check training progress
"""
import json
import os

PROGRESS_FILE = './training_progress.json'

if os.path.exists(PROGRESS_FILE):
    with open(PROGRESS_FILE, 'r') as f:
        progress = json.load(f)
    
    completed = progress.get('completed_batches', 0)
    total = progress.get('total_batches', 0)
    percent = (completed / total * 100) if total > 0 else 0
    
    print("=" * 60)
    print(f"TRAINING PROGRESS: {completed}/{total} batches ({percent:.1f}%)")
    print("=" * 60)
    print(f"Last Loss: {progress.get('last_loss', 0):.4f}")
    print(f"Last Val Loss: {progress.get('last_val_loss', 0):.4f}")
    print(f"Last Accuracy: {progress.get('last_accuracy', 0):.4f}")
    print(f"Last Val Accuracy: {progress.get('last_val_accuracy', 0):.4f}")
    print(f"Batch Time: {progress.get('batch_time_seconds', 0)/60:.1f} minutes")
    print(f"Total Time: {progress.get('total_time_seconds', 0)/60:.1f} minutes")
    
    if completed < total:
        remaining_time = (total - completed) * progress.get('batch_time_seconds', 0) / 60
        print(f"Estimated Time Remaining: {remaining_time:.1f} minutes")
    else:
        print("\n🎉 TRAINING COMPLETE! 🎉")
    print("=" * 60)
else:
    print("No progress file found. Training may not have started yet.")

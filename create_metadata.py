"""
Helper script to create metadata.json for training videos
This script helps you label videos as REAL or FAKE
"""

import os
import json
import glob

TRAIN_VIDEO_PATH = './dataset/dataset/train_sample_videos'
METADATA_PATH = os.path.join(TRAIN_VIDEO_PATH, 'metadata.json')

print("=" * 60)
print("DeepFake Detection - Metadata Creator")
print("=" * 60)

# Get all video files
video_files = sorted(glob.glob(os.path.join(TRAIN_VIDEO_PATH, '*.mp4')))

if not video_files:
    print(f"\n✗ No video files found in: {TRAIN_VIDEO_PATH}")
    exit(1)

print(f"\nFound {len(video_files)} videos to label")
print("\nFor deepfake detection datasets, common naming patterns:")
print("  - Videos starting with lowercase letters (a-z) are often REAL")
print("  - Videos with mixed case or specific patterns might be FAKE")
print("\nHowever, the safest approach is manual inspection or having")
print("the original dataset documentation.\n")

# Create metadata
metadata = {}

print("=" * 60)
print("Creating metadata with sample labels...")
print("=" * 60)

# Based on typical deepfake dataset patterns, let's create a reasonable split
# This is a placeholder - you should verify these labels manually
for video_path in video_files:
    filename = os.path.basename(video_path)
    
    # Example labeling logic - ADJUST BASED ON YOUR DATASET
    # In many deepfake datasets:
    # - Original videos have simple names
    # - Manipulated videos have specific patterns
    
    # Default: mark as REAL, but you should verify
    label = "REAL"
    
    # If the video name matches certain patterns, mark as FAKE
    # This is just an example - adjust based on your actual dataset
    # For Deepfake Detection Challenge dataset, you would need the actual metadata
    
    metadata[filename] = {
        "label": label,
        "split": "train"
    }

# Save metadata
with open(METADATA_PATH, 'w') as f:
    json.dump(metadata, f, indent=2)

print(f"\n✓ Metadata file created: {METADATA_PATH}")
print(f"\n⚠ IMPORTANT: All videos are currently labeled as 'REAL'")
print("   You MUST manually edit the metadata.json file to set correct labels!")

print("\n" + "=" * 60)
print("Videos found:")
print("=" * 60)
for i, video_path in enumerate(video_files, 1):
    filename = os.path.basename(video_path)
    size_mb = os.path.getsize(video_path) / (1024 * 1024)
    print(f"{i:2d}. {filename:20s} ({size_mb:5.2f} MB) - Label: {metadata[filename]['label']}")

print("\n" + "=" * 60)
print("Next Steps:")
print("=" * 60)
print(f"1. Open: {METADATA_PATH}")
print("2. Review each video and update the 'label' field:")
print("   - Set to 'FAKE' for deepfake/manipulated videos")
print("   - Set to 'REAL' for authentic videos")
print("3. Save the file")
print("4. Run: python train_model.py")
print("\nExample metadata.json format:")
print("""{
  "video1.mp4": {
    "label": "FAKE",
    "split": "train"
  },
  "video2.mp4": {
    "label": "REAL",
    "split": "train"
  }
}""")
print("=" * 60)

# DeepFake Detection - Training Guide

## Current Status ✓

Your DeepFake Detection app is working well! Now we're ready to improve its confidence by training with your local dataset.

## Files Created

1. **`metadata.json`** - Labels for training videos (9 FAKE, 8 REAL)
2. **`train_model.py`** - Complete training script
3. **`create_metadata.py`** - Helper to create/modify labels
4. **`auto_label_videos.py`** - Auto-labeling script (has compatibility issues)

## Dataset Summary

**Location:** `C:\Users\atulsh\vs_code\Deep Fake\dataset\dataset\train_sample_videos`

**Videos:** 17 total (80 MB)
- 9 labeled as FAKE
- 8 labeled as REAL

## How to Train the Model

### Step 1: Verify Labels (IMPORTANT!)

The `metadata.json` file has been created with sample labels. You should verify these are correct:

```powershell
# Open the metadata file
notepad .\dataset\dataset\train_sample_videos\metadata.json
```

Watch each video and ensure the label is correct:
- If a video is manipulated/deepfake → `"label": "FAKE"`
- If a video is authentic → `"label": "REAL"`

### Step 2: Install matplotlib (needed for training)

```powershell
.\deepfakedetection\Scripts\Activate.ps1
pip install matplotlib scikit-learn
```

### Step 3: Run Training

```powershell
.\deepfakedetection\Scripts\Activate.ps1
python train_model.py
```

**What happens during training:**
1. Loads the existing model
2. Processes all 17 training videos
3. Extracts features using InceptionV3
4. Fine-tunes the model for 20 epochs
5. Saves improved model as `deepfake_video_model_improved.h5`
6. Creates a `training_history.png` graph

**Expected Time:** 15-30 minutes depending on your computer

### Step 4: Use the Improved Model

After training completes, update `app.py` to use the new model:

```python
# Change line 13 in app.py from:
model = tf.keras.models.load_model('./model/model/deepfake_video_model.h5')

# To:
model = tf.keras.models.load_model('./model/model/deepfake_video_model_improved.h5')
```

Then restart your Flask app!

## Training Output Example

```
Train samples: 14 videos
Validation samples: 3 videos

Processing videos...
[1/14] Processing: aagfhgtpmv.mp4
[2/14] Processing: abqwwspghj.mp4
...

Training model...
Epoch 1/20
4/4 [==============================] - 25s 6s/step - loss: 0.6234 - accuracy: 0.6500 - auc: 0.7200
...

✓ Improved model saved to: ./model/model/deepfake_video_model_improved.h5
```

## Improving Results

### Add More Training Data

The more labeled videos you have, the better:
1. Add videos to `dataset/dataset/train_sample_videos/`
2. Update `metadata.json` with labels for new videos
3. Re-run `python train_model.py`

### Adjust Training Parameters

Edit `train_model.py` to modify:

```python
# Line 200: Number of training cycles
epochs=20  # Try 30 or 50 for more training

# Line 201: Batch size
batch_size=4  # Try 2 if you run out of memory

# Line 176: Learning rate
learning_rate=0.0001  # Try 0.00001 for slower, more careful learning
```

### Monitor Training

Watch these metrics in the output:
- **Accuracy**: Should increase (target: > 0.80)
- **Val_accuracy**: Validation accuracy (most important!)
- **Loss**: Should decrease
- **AUC**: Area under curve (target: > 0.85)

If validation accuracy stops improving, training will stop early (patience=5 epochs).

## Troubleshooting

### Out of Memory Error
```python
# Reduce batch_size in train_model.py line 201
batch_size=2  # or even 1
```

### Training Too Slow
- Close other programs
- Reduce MAX_SEQ_LENGTH from 20 to 10 (line 17)
- Train with fewer videos initially

### Model Not Improving
- Verify labels are correct in metadata.json
- Add more diverse training videos
- Increase epochs to 30-50

## Next Steps

1. ✅ Verify video labels in `metadata.json`
2. ✅ Install matplotlib: `pip install matplotlib scikit-learn`
3. ✅ Run training: `python train_model.py`
4. ✅ Update `app.py` to use improved model
5. ✅ Restart Flask app and test!

## Questions?

- **Q: How do I know which videos are fake?**
  A: Watch them carefully. Deepfakes often have:
  - Unnatural facial movements
  - Blurry edges around face
  - Mismatched lighting
  - Odd eye movements or blinking patterns

- **Q: Can I train with more videos?**
  A: Yes! Add more MP4 files to the train_sample_videos folder and update metadata.json

- **Q: Will this delete my current model?**
  A: No! It creates a NEW file: `deepfake_video_model_improved.h5`

Good luck with training! 🚀

from flask import Flask, request, jsonify, render_template, send_from_directory
import numpy as np
import tensorflow as tf
import cv2
import os
import ssl
import urllib
import time

ssl._create_default_https_context = ssl._create_unverified_context

app = Flask(__name__)

# Load both models
try:
    model1 = tf.keras.models.load_model('./model/model/deepfake_video_model_improved.h5')
    print("[OK] Model 1 (GRU+InceptionV3) loaded")
except:
    model1 = None
    print("[WARNING] Model 1 not found")

try:
    model2 = tf.keras.models.load_model('./model/model/deepfake_video_model_lstm_dft.h5')
    print("[OK] Model 2 (LSTM+DFT+CNN) loaded")
except:
    model2 = None
    print("[WARNING] Model 2 not found - train it first with train_model_lstm_dft.py")

# Constants for Model 1 (GRU+InceptionV3)
IMG_SIZE_INCEPTION = 224
MAX_SEQ_LENGTH = 20
NUM_FEATURES = 2048

# Constants for Model 2 (LSTM+DFT+CNN)
IMG_SIZE_LSTM = 128

# Build feature extractor for Model 1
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

feature_extractor = build_feature_extractor() if model1 else None

# Utility functions
def crop_center_square(frame):
    y, x = frame.shape[0:2]
    min_dim = min(y, x)
    start_x = (x // 2) - (min_dim // 2)
    start_y = (y // 2) - (min_dim // 2)
    return frame[start_y : start_y + min_dim, start_x : start_x + min_dim]

# Model 1 (GRU+InceptionV3) prediction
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

def prepare_video_inception(frames):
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

# Model 2 (LSTM+DFT+CNN) prediction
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
    if len(spatial_frames) < MAX_SEQ_LENGTH:
        pad_length = MAX_SEQ_LENGTH - len(spatial_frames)
        spatial_frames = np.vstack([spatial_frames, np.zeros((pad_length, IMG_SIZE_LSTM, IMG_SIZE_LSTM, 3))])
        frequency_frames = np.vstack([frequency_frames, np.zeros((pad_length, IMG_SIZE_LSTM, IMG_SIZE_LSTM))])
    
    spatial_frames = spatial_frames.astype(np.float32) / 255.0
    frequency_frames = frequency_frames.astype(np.float32) / 255.0
    frequency_frames = np.expand_dims(frequency_frames, axis=-1)
    
    return spatial_frames[None, ...], frequency_frames[None, ...]

@app.route('/')
def home():
    return render_template('index_comparison.html')

@app.route('/uploads/<filename>')
def serve_video(filename):
    return send_from_directory('uploads', filename)

@app.route('/predict', methods=['POST'])
def predict():
    if 'video' not in request.files:
        return jsonify({'error': 'No video file provided'}), 400
    
    video = request.files['video']
    video_filename = video.filename
    video_path = os.path.join("uploads", video_filename)
    video.save(video_path)
    
    video_url = f'/uploads/{video_filename}'
    
    results = {
        'video_url': video_url,
        'model1': None,
        'model2': None
    }
    
    try:
        # Model 1 (GRU+InceptionV3) prediction
        if model1:
            start_time = time.time()
            frames = load_video_inception(video_path)
            frame_features, frame_mask = prepare_video_inception(frames)
            prediction1 = model1.predict([frame_features, frame_mask], verbose=0)[0][0]
            inference_time1 = time.time() - start_time
            
            results['model1'] = {
                'result': 'FAKE' if prediction1 >= 0.5 else 'REAL',
                'confidence': float(prediction1),
                'inference_time': float(inference_time1),
                'model_name': 'GRU + InceptionV3'
            }
        
        # Model 2 (LSTM+DFT+CNN) prediction
        if model2:
            start_time = time.time()
            spatial_frames, frequency_frames = load_video_lstm_dft(video_path)
            spatial_input, freq_input = prepare_video_lstm_dft(spatial_frames, frequency_frames)
            prediction2 = model2.predict([spatial_input, freq_input], verbose=0)[0][0]
            inference_time2 = time.time() - start_time
            
            results['model2'] = {
                'result': 'FAKE' if prediction2 >= 0.5 else 'REAL',
                'confidence': float(prediction2),
                'inference_time': float(inference_time2),
                'model_name': 'LSTM + DFT + CNN'
            }
        
        os.remove(video_path)
        return jsonify(results)
    
    except Exception as e:
        if os.path.exists(video_path):
            os.remove(video_path)
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    if not os.path.exists('uploads'):
        os.makedirs('uploads')
    app.run(debug=False, port=5001)

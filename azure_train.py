"""
Azure AI Foundry Training Script
Trains the deepfake detection model on Azure cloud GPUs
"""

import os
import json
import numpy as np
import tensorflow as tf
import cv2
from tensorflow import keras
import glob
import random
import time
from dotenv import load_dotenv
from azureml.core import Workspace, Experiment, Environment, ScriptRunConfig, Dataset
from azureml.core.compute import ComputeTarget, AmlCompute
from azureml.core.compute_target import ComputeTargetException

# Load environment variables
load_dotenv()

# Define constants
IMG_SIZE = 224
MAX_SEQ_LENGTH = 20
NUM_FEATURES = 2048
BATCH_SIZE = 30

# Azure configuration from environment variables
AZURE_SUBSCRIPTION_ID = os.getenv("AZURE_SUBSCRIPTION_ID")
AZURE_RESOURCE_GROUP = os.getenv("AZURE_RESOURCE_GROUP", "deepfake-training-rg")
AZURE_WORKSPACE_NAME = os.getenv("AZURE_WORKSPACE_NAME", "deepfake-ml-workspace")
AZURE_REGION = os.getenv("AZURE_REGION", "eastus")
AZURE_VM_SIZE = os.getenv("AZURE_VM_SIZE", "Standard_NC6")

print("=" * 60)
print("DeepFake Detection - Azure AI Foundry Training")
print("=" * 60)

# Connect to Azure workspace (or create if doesn't exist)
try:
    ws = Workspace.get(
        name=AZURE_WORKSPACE_NAME,
        subscription_id=AZURE_SUBSCRIPTION_ID,
        resource_group=AZURE_RESOURCE_GROUP
    )
    print(f"\n[OK] Connected to workspace: {ws.name}")
except Exception as e:
    print(f"\n[INFO] Creating new workspace: {AZURE_WORKSPACE_NAME}")
    ws = Workspace.create(
        name=AZURE_WORKSPACE_NAME,
        subscription_id=AZURE_SUBSCRIPTION_ID,
        resource_group=AZURE_RESOURCE_GROUP,
        location=AZURE_REGION,
        create_resource_group=True
    )
    print(f"[OK] Workspace created: {ws.name}")

# Create or get compute cluster with GPU
compute_name = "gpu-cluster"
try:
    compute_target = ComputeTarget(workspace=ws, name=compute_name)
    print(f"[OK] Found existing compute target: {compute_name}")
except ComputeTargetException:
    print(f"[INFO] Creating new compute cluster: {compute_name}")
    
    # Configuration for GPU cluster
    # Standard_NC6 = 1x NVIDIA Tesla K80, 6 cores, 56 GB RAM (~$0.90/hour)
    # Standard_NC12 = 2x NVIDIA Tesla K80, 12 cores, 112 GB RAM (~$1.80/hour)
    # Standard_NC6s_v3 = 1x NVIDIA Tesla V100, 6 cores, 112 GB RAM (~$3.06/hour)
    
    compute_config = AmlCompute.provisioning_configuration(
        vm_size='Standard_NC6',  # GPU-enabled VM
        min_nodes=0,  # Auto-scale down to 0 when idle
        max_nodes=1,  # Maximum 1 node
        idle_seconds_before_scaledown=1800  # 30 minutes idle before scale down
    )
    
    compute_target = ComputeTarget.create(ws, compute_name, compute_config)
    compute_target.wait_for_completion(show_output=True)
    print(f"[OK] Compute cluster created: {compute_name}")

# Upload dataset to Azure
print("\n" + "=" * 60)
print("Uploading dataset to Azure...")
print("=" * 60)

datastore = ws.get_default_datastore()

# Upload Dataset 1
dataset1_path = './dataset/dataset/train_sample_videos'
if os.path.exists(dataset1_path):
    print(f"[INFO] Uploading Dataset 1...")
    datastore.upload(
        src_dir=dataset1_path,
        target_path='datasets/train_sample_videos',
        overwrite=True,
        show_progress=True
    )
    print("[OK] Dataset 1 uploaded")

# Upload Dataset 2
dataset2_path = './dataset/Dataset2/train_sample_videos-20251120T040916Z-1-001/train_sample_videos'
if os.path.exists(dataset2_path):
    print(f"[INFO] Uploading Dataset 2...")
    datastore.upload(
        src_dir=dataset2_path,
        target_path='datasets/train_sample_videos2',
        overwrite=True,
        show_progress=True
    )
    print("[OK] Dataset 2 uploaded")

# Upload base model
model_path = './model/model/deepfake_video_model.h5'
if os.path.exists(model_path):
    print(f"[INFO] Uploading base model...")
    datastore.upload_files(
        files=[model_path],
        target_path='models',
        overwrite=True,
        show_progress=True
    )
    print("[OK] Base model uploaded")

# Create environment with required packages
print("\n" + "=" * 60)
print("Setting up Azure environment...")
print("=" * 60)

env = Environment.from_pip_requirements(
    name="deepfake-env",
    file_path="requirements.txt"
)

# Register the environment
env.register(workspace=ws)
print("[OK] Environment registered")

# Create training script configuration
script_config = ScriptRunConfig(
    source_directory='.',
    script='train_model_batches.py',
    compute_target=compute_target,
    environment=env,
    arguments=[
        '--dataset1-path', datastore.path('datasets/train_sample_videos').as_mount(),
        '--dataset2-path', datastore.path('datasets/train_sample_videos2').as_mount(),
        '--model-path', datastore.path('models/deepfake_video_model.h5').as_mount(),
        '--output-path', datastore.path('outputs').as_mount()
    ]
)

# Submit the experiment
print("\n" + "=" * 60)
print("Submitting training job to Azure...")
print("=" * 60)

experiment = Experiment(workspace=ws, name='deepfake-training')
run = experiment.submit(config=script_config)

print(f"[OK] Training job submitted!")
print(f"[INFO] Run ID: {run.id}")
print(f"[INFO] Monitor at: {run.get_portal_url()}")

# Wait for completion (optional)
print("\n[INFO] Waiting for training to complete...")
print("[INFO] You can close this and monitor in Azure Portal")
print("[INFO] Or press Ctrl+C to exit (training will continue)")

try:
    run.wait_for_completion(show_output=True)
    
    # Download the trained model
    print("\n" + "=" * 60)
    print("Downloading trained model...")
    print("=" * 60)
    
    run.download_file(
        name='outputs/deepfake_video_model_improved.h5',
        output_file_path='./model/model/deepfake_video_model_improved_azure.h5'
    )
    
    print("[OK] Model downloaded successfully!")
    print(f"[OK] Saved to: ./model/model/deepfake_video_model_improved_azure.h5")
    
except KeyboardInterrupt:
    print("\n[INFO] Monitoring interrupted. Training continues in Azure.")
    print(f"[INFO] Check status at: {run.get_portal_url()}")

print("\n" + "=" * 60)
print("Azure Training Setup Complete!")
print("=" * 60)

# Azure AI Foundry Training Setup Guide

## Overview
This guide helps you train your deepfake detection model on Azure cloud GPUs while keeping your code and data on your local PC.

## Prerequisites
1. Azure account with active subscription
2. Azure CLI installed
3. Python 3.11 environment

## Step 1: Install Azure ML SDK

```bash
.\deepfakedetection\Scripts\Activate.ps1
pip install azureml-core azureml-dataset-runtime azure-ai-ml python-dotenv
```

## Step 2: Azure Setup

### Get Your Azure Credentials

1. **Install Azure CLI** (if not already installed):
   ```bash
   winget install Microsoft.AzureCLI
   ```

2. **Login to Azure**:
   ```bash
   az login
   ```

3. **Get Subscription ID**:
   ```bash
   az account show --query id -o tsv
   ```

4. **Create Resource Group** (optional, or use existing):
   ```bash
   az group create --name deepfake-detection-rg --location eastus
   ```

### Configure Credentials

1. Copy `.env.template` to `.env`:
   ```bash
   Copy-Item .env.template .env
   ```

2. Edit `.env` and fill in your Azure details:
   - `AZURE_SUBSCRIPTION_ID`: From step 3 above
   - `AZURE_TENANT_ID`: Run `az account show --query tenantId -o tsv`
   - `AZURE_RESOURCE_GROUP`: Your resource group name
   - `AZURE_WORKSPACE_NAME`: Choose a name (e.g., "deepfake-workspace")
   - `AZURE_REGION`: Your preferred region (e.g., "eastus", "westus2")

## Step 3: GPU VM Options & Pricing

### Recommended Options:

#### Budget Option: Standard_NC6
- **GPU**: 1x NVIDIA Tesla K80
- **vCPUs**: 6
- **RAM**: 56 GB
- **Cost**: ~$0.90/hour
- **Training Time**: ~2-3 hours for 411 videos
- **Total Cost**: ~$2-3

#### Performance Option: Standard_NC6s_v3
- **GPU**: 1x NVIDIA Tesla V100 (much faster)
- **vCPUs**: 6
- **RAM**: 112 GB
- **Cost**: ~$3.06/hour
- **Training Time**: ~45-60 minutes for 411 videos
- **Total Cost**: ~$3-5

#### High Performance: Standard_NC12
- **GPU**: 2x NVIDIA Tesla K80
- **vCPUs**: 12
- **RAM**: 112 GB
- **Cost**: ~$1.80/hour
- **Training Time**: ~1-1.5 hours for 411 videos
- **Total Cost**: ~$2-3

## Step 4: Run Training on Azure

### Option A: Automatic Setup (Recommended)

```bash
.\deepfakedetection\Scripts\Activate.ps1
python azure_train.py
```

This will:
1. Create Azure ML workspace
2. Create GPU compute cluster
3. Upload your datasets and base model
4. Submit training job
5. Monitor progress
6. Download trained model when complete

### Option B: Manual Azure Portal Setup

1. Go to [Azure Machine Learning Studio](https://ml.azure.com)
2. Create new workspace: "deepfake-workspace"
3. Create compute cluster with GPU
4. Upload datasets via Data tab
5. Run training notebook

## Step 5: Monitor Training

### In Terminal:
The script shows real-time progress and logs.

### In Azure Portal:
1. Go to https://ml.azure.com
2. Select your workspace
3. Click "Experiments" → "deepfake-training"
4. View metrics, logs, and GPU utilization

### Using Azure CLI:
```bash
az ml job list --workspace-name deepfake-workspace --resource-group deepfake-detection-rg
```

## Step 6: Download Trained Model

The model is automatically downloaded when training completes:
- **Location**: `./model/model/deepfake_video_model_improved_azure.h5`

Or manually download from Azure Portal:
1. Go to Experiments → deepfake-training → latest run
2. Navigate to "Outputs + logs" tab
3. Download `outputs/deepfake_video_model_improved.h5`

## Step 7: Use Trained Model

Update `app.py` to use the Azure-trained model:

```python
model = tf.keras.models.load_model('./model/model/deepfake_video_model_improved_azure.h5')
```

Restart the Flask app:
```bash
python app.py
```

## Cost Management

### Auto-Shutdown:
- Compute clusters auto-scale to 0 nodes after 30 minutes idle
- No cost when scaled down
- Only pay for actual training time

### Monitor Costs:
```bash
az consumption usage list --resource-group deepfake-detection-rg --query "[].{Date:usageEnd,Cost:pretaxCost}" -o table
```

### Set Budget Alert:
1. Azure Portal → Cost Management
2. Create budget: $10/month
3. Set alert at 80% threshold

## Troubleshooting

### Issue: "Subscription not registered for GPU VMs"
**Solution**: Register resource provider
```bash
az provider register --namespace Microsoft.Compute
az provider register --namespace Microsoft.MachineLearningServices
```

### Issue: "Quota exceeded"
**Solution**: Request quota increase
1. Azure Portal → Quotas
2. Search "NCv3" or "NC"
3. Request increase to 6+ vCPUs

### Issue: "Authentication failed"
**Solution**: Re-login
```bash
az logout
az login
```

### Issue: "Dataset upload slow"
**Solution**: Use Azure Storage Explorer for large datasets
1. Download [Azure Storage Explorer](https://azure.microsoft.com/features/storage-explorer/)
2. Upload to workspace storage container
3. Register as dataset in Azure ML

## Advanced: Monitoring from Python

```python
from azureml.core import Workspace, Experiment

ws = Workspace.from_config()
exp = Experiment(ws, 'deepfake-training')
runs = exp.get_runs()

for run in runs:
    print(f"Run ID: {run.id}")
    print(f"Status: {run.status}")
    print(f"Metrics: {run.get_metrics()}")
```

## Benefits of Azure Training

✅ **Speed**: 10-20x faster with GPUs
✅ **Cost**: Pay only for training time (~$2-5 total)
✅ **No Local Impact**: Your PC remains free
✅ **Scalability**: Add more GPUs if needed
✅ **Monitoring**: Built-in tracking and visualization
✅ **Reproducibility**: Automated environment setup

## Next Steps

1. Set up Azure credentials
2. Run `python azure_train.py`
3. Monitor training in Azure Portal
4. Download and test improved model
5. Deploy to production

## Support

- **Azure ML Docs**: https://docs.microsoft.com/azure/machine-learning/
- **Pricing Calculator**: https://azure.microsoft.com/pricing/calculator/
- **Free Trial**: $200 credit for 30 days

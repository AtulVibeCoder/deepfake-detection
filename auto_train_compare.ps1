# Automated Training and Comparison Workflow
# Monitors Model 1, starts Model 2, then runs comparison

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "AUTOMATED DEEPFAKE MODEL TRAINING & COMPARISON" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""

$model1Complete = $false
$model2Complete = $false

# Function to check if training is complete
function Check-TrainingComplete {
    param([string]$progressFile)
    
    if (Test-Path $progressFile) {
        $progress = Get-Content $progressFile | ConvertFrom-Json
        return ($progress.completed_batches -eq $progress.total_batches)
    }
    return $false
}

# Function to check if process is running
function Get-TrainingProcess {
    return Get-Process python -ErrorAction SilentlyContinue | Where-Object {$_.WorkingSet -gt 100MB}
}

Write-Host "[$(Get-Date -Format 'HH:mm:ss')] Starting monitoring..." -ForegroundColor Green
Write-Host ""

# Phase 1: Monitor Model 1 (GRU+InceptionV3)
Write-Host "PHASE 1: Monitoring Model 1 (GRU+InceptionV3) Training" -ForegroundColor Yellow
Write-Host "-------------------------------------------------------" -ForegroundColor Yellow

while (-not $model1Complete) {
    Clear-Host
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host "PHASE 1: MODEL 1 (GRU+InceptionV3) - $(Get-Date -Format 'HH:mm:ss')" -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host ""
    
    # Check progress
    python check_training_progress.py
    Write-Host ""
    
    # Check if complete
    $model1Complete = Check-TrainingComplete "training_progress.json"
    
    if ($model1Complete) {
        Write-Host ""
        Write-Host "✅ MODEL 1 TRAINING COMPLETE!" -ForegroundColor Green
        Write-Host ""
        break
    }
    
    # Check process status
    $proc = Get-TrainingProcess
    if ($proc) {
        Write-Host "Training Process Status:" -ForegroundColor Green
        $proc | Select-Object Id, @{Name='Memory(GB)';Expression={[math]::Round($_.WorkingSet/1GB,2)}}, @{Name='CPU(s)';Expression={[math]::Round($_.CPU,0)}} | Format-Table
    } else {
        Write-Host "⚠️  No active training process found!" -ForegroundColor Red
        Write-Host "Training may have crashed. Please check manually." -ForegroundColor Red
        exit
    }
    
    Write-Host "Next check in 15 minutes..." -ForegroundColor Yellow
    Write-Host ""
    Start-Sleep -Seconds 900  # 15 minutes
}

# Phase 2: Start Model 2 (LSTM+DFT+CNN)
Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "PHASE 2: Starting Model 2 (LSTM+DFT+CNN) Training" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Model 1 Results:" -ForegroundColor Green
python check_training_progress.py
Write-Host ""
Write-Host "Starting Model 2 training in new window..." -ForegroundColor Yellow
Write-Host ""

# Start Model 2 training
Start-Process pwsh -ArgumentList "-NoExit", "-Command", "cd 'C:\Users\atulsh\vs_code\Deep Fake'; .\deepfakedetection\Scripts\Activate.ps1; python train_model_lstm_dft.py"

# Wait for process to start
Start-Sleep -Seconds 10

Write-Host "✅ Model 2 training started!" -ForegroundColor Green
Write-Host ""
Write-Host "Monitoring Model 2 progress..." -ForegroundColor Yellow
Write-Host ""

# Monitor Model 2
while (-not $model2Complete) {
    Clear-Host
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host "PHASE 2: MODEL 2 (LSTM+DFT+CNN) - $(Get-Date -Format 'HH:mm:ss')" -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host ""
    
    # Check progress
    if (Test-Path "training_progress_lstm_dft.json") {
        $progress = Get-Content "training_progress_lstm_dft.json" | ConvertFrom-Json
        Write-Host "Training Progress: $($progress.completed_batches)/$($progress.total_batches) batches ($([math]::Round($progress.completed_batches/$progress.total_batches*100,1))%)" -ForegroundColor Cyan
        Write-Host "Last Val Accuracy: $([math]::Round($progress.last_val_accuracy*100,2))%" -ForegroundColor Green
        Write-Host "Total Time: $([math]::Round($progress.total_time_seconds/60,1)) minutes" -ForegroundColor Yellow
        Write-Host ""
    } else {
        Write-Host "Waiting for training to start..." -ForegroundColor Yellow
        Write-Host ""
    }
    
    # Check if complete
    $model2Complete = Check-TrainingComplete "training_progress_lstm_dft.json"
    
    if ($model2Complete) {
        Write-Host ""
        Write-Host "✅ MODEL 2 TRAINING COMPLETE!" -ForegroundColor Green
        Write-Host ""
        break
    }
    
    # Check process status
    $proc = Get-TrainingProcess
    if ($proc) {
        Write-Host "Training Process Status:" -ForegroundColor Green
        $proc | Select-Object Id, @{Name='Memory(GB)';Expression={[math]::Round($_.WorkingSet/1GB,2)}}, @{Name='CPU(s)';Expression={[math]::Round($_.CPU,0)}} | Format-Table
    } else {
        Write-Host "⚠️  No active training process found!" -ForegroundColor Red
        Write-Host "Training may have crashed. Please check manually." -ForegroundColor Red
        exit
    }
    
    Write-Host "Next check in 15 minutes..." -ForegroundColor Yellow
    Write-Host ""
    Start-Sleep -Seconds 900  # 15 minutes
}

# Phase 3: Run Comparison
Write-Host ""
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "PHASE 3: Running Model Comparison" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host ""
Write-Host "Both models trained successfully!" -ForegroundColor Green
Write-Host ""
Write-Host "Model 1 (GRU+InceptionV3) Final Results:" -ForegroundColor Yellow
python check_training_progress.py
Write-Host ""

if (Test-Path "training_progress_lstm_dft.json") {
    Write-Host "Model 2 (LSTM+DFT+CNN) Final Results:" -ForegroundColor Yellow
    $progress = Get-Content "training_progress_lstm_dft.json" | ConvertFrom-Json
    Write-Host "Completed Batches: $($progress.completed_batches)/$($progress.total_batches)" -ForegroundColor Cyan
    Write-Host "Final Val Accuracy: $([math]::Round($progress.last_val_accuracy*100,2))%" -ForegroundColor Green
    Write-Host "Total Training Time: $([math]::Round($progress.total_time_seconds/60,1)) minutes" -ForegroundColor Yellow
    Write-Host ""
}

Write-Host "Generating detailed comparison..." -ForegroundColor Yellow
Write-Host ""

# Run comparison script
python compare_models.py

Write-Host ""
Write-Host "============================================================" -ForegroundColor Green
Write-Host "✅ ALL TASKS COMPLETED!" -ForegroundColor Green
Write-Host "============================================================" -ForegroundColor Green
Write-Host ""
Write-Host "Results available in:" -ForegroundColor Cyan
Write-Host "  📊 comparison_results/comparison_report.txt" -ForegroundColor White
Write-Host "  📈 comparison_results/roc_curve_comparison.png" -ForegroundColor White
Write-Host "  📉 comparison_results/confusion_matrix_comparison.png" -ForegroundColor White
Write-Host "  📊 comparison_results/metrics_comparison.png" -ForegroundColor White
Write-Host "  📄 comparison_results/comparison_results.json" -ForegroundColor White
Write-Host ""
Write-Host "Flask Comparison App: http://localhost:5001" -ForegroundColor Cyan
Write-Host "To start: python app_comparison.py" -ForegroundColor Yellow
Write-Host ""
Write-Host "Press any key to exit..."
$null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")

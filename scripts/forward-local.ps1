$ErrorActionPreference = "Stop"

Write-Host "Starting persistent port forwards for RTI local cluster..."
Write-Host "Frontend: http://localhost:8080"
Write-Host "Backend:  http://localhost:8081"
Write-Host "Press Ctrl+C to stop."

while ($true) {
    Write-Host "`n[forward-local] Establishing port forwards..."
    
    # Start processes
    $frontendProc = Start-Process -FilePath "kubectl" -ArgumentList "port-forward", "svc/rti-frontend", "-n", "rti", "8080:80" -NoNewWindow -PassThru
    $backendProc = Start-Process -FilePath "kubectl" -ArgumentList "port-forward", "svc/rti-backend", "-n", "rti", "8081:8080" -NoNewWindow -PassThru
    
    try {
        # Loop to check if either process has exited
        while (-not $frontendProc.HasExited -and -not $backendProc.HasExited) {
            Start-Sleep -Seconds 1
        }
    }
    catch {
        # Catch pipeline stops (like Ctrl+C)
    }
    
    Write-Host "`n[forward-local] A port forward disconnected (likely due to a deployment rollout). Restarting in 3 seconds..."
    
    # Clean up processes
    if (-not $frontendProc.HasExited) {
        Stop-Process -Id $frontendProc.Id -Force -ErrorAction SilentlyContinue
    }
    if (-not $backendProc.HasExited) {
        Stop-Process -Id $backendProc.Id -Force -ErrorAction SilentlyContinue
    }
    
    Start-Sleep -Seconds 3
}

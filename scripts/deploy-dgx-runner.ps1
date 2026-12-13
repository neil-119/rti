<#
.SYNOPSIS
  Build, package, sync models, deploy, inspect, or stop the RTI CUDA runner on DGX Spark head.

.DESCRIPTION
  Automates cross-architecture (linux/arm64, NVIDIA GB10 sm_121) Docker builds and SSH deployment
  onto a DGX Spark node using the dgx-spark-ops SSH helper (Invoke-DgxSsh.ps1).

  Strict policies enforced:
  - Always connects via Invoke-DgxSsh.ps1 -Node head (strict host-key checking, DPAPI ASKPASS).
  - SyncModels strictly allows .safetensors weights + small tokenizer/config files only.
    Legacy formats (.pt, .bin, .pth, .ckpt, .pickle) are blocked.

  Actions:
    Build          - Cross-compile the linux/arm64 + CUDA 13.0 headless rti-runner container locally.
    PushImage      - Stream the compressed container image over SSH into Docker on DGX Spark head.
    DownloadModels - Download verified .safetensors models directly inside the container into the persistent /models volume on head.
    SyncModels     - Fallback: stream local .safetensors files over SSH tar stream to /home/spark-01/models/rti.
    Deploy         - Configure /home/spark-01/rti-state/runner.env and start rti-runner on DGX Spark head (mounts /models rw for persistence).
    All            - Run Build -> PushImage -> Deploy -> Status (container self-bootstraps models into persistent volume).
    Status         - Inspect container, GPU utilization, and registered runner state on control-plane.
    Logs           - Print recent container logs from DGX Spark head.
    Stop           - Stop and remove the rti-runner container on DGX Spark head (preserves models & state).

.EXAMPLE
  .\scripts\deploy-dgx-runner.ps1 Build
  .\scripts\deploy-dgx-runner.ps1 PushImage
  .\scripts\deploy-dgx-runner.ps1 DownloadModels -Models ming-3.0-tts-0.5b,minimax-h3:fl2va_pruned_int8_convrot
  .\scripts\deploy-dgx-runner.ps1 Deploy
  .\scripts\deploy-dgx-runner.ps1 Status
  .\scripts\deploy-dgx-runner.ps1 Logs
#>
[CmdletBinding()]
param(
    [Parameter(Mandatory = $true, Position = 0)]
    [ValidateSet('Build', 'PushImage', 'DownloadModels', 'SyncModels', 'Deploy', 'All', 'Status', 'Logs', 'Stop')]
    [string]$Action,

    [ValidateSet('head', 'worker')]
    [string]$Node = 'head',

    [string]$ImageName = 'rti-runner:arm64',
    [string]$ContainerName = 'rti-runner',
    [string]$RunnerName = '',
    [string]$BackendUrl = '',
    [string]$RefreshToken = 'refresh-token:local-user',
    [string]$RunnerUid = 'local-user',
    [string]$BootstrapModels = 'ming-3.0-tts-0.5b,minimax-h3-pi-2step-dwd,minimax-h3-pi-4step-dwd,ace-step-1.5',
    [string[]]$Models = @('ming-3.0-tts-0.5b', 'minimax-h3', 'ace-step-1.5'),
    [string]$RemoteModelsDir = '/home/spark-01/models/rti',
    [string]$RemoteStateDir = '/home/spark-01/rti-state',
    [string]$RemoteEnclaveDir = '/home/spark-01/rti-enclave',
    [string]$SshHelperPath = 'C:\repos\raos-e2e\.agents\skills\dgx-spark-ops\scripts\Invoke-DgxSsh.ps1',
    [int]$LogTail = 80,
    [switch]$ForcePush,
    [switch]$AutoUnloadModels
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$scriptDir = if ($PSScriptRoot) { $PSScriptRoot } else { Split-Path -Parent $MyInvocation.MyCommand.Path }
$repoRoot = Split-Path $scriptDir -Parent
Set-Location $repoRoot

if ([string]::IsNullOrWhiteSpace($RunnerName)) {
    $RunnerName = "spark-$Node"
}

$DgxHeadIp = if ($env:RTI_DGX_HEAD_IP) { $env:RTI_DGX_HEAD_IP } else { '192.168.1.100' }
$AllowedConfigExts = @('.json', '.model')
$BlockedWeightExts = @('.pt', '.pth', '.bin', '.ckpt', '.pickle', '.pkl', '.onnx', '.part')

function Assert-Prerequisites {
    if (-not (Test-Path $SshHelperPath)) {
        throw "DGX SSH helper not found at: $SshHelperPath"
    }
    if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
        throw 'Docker CLI not found on PATH.'
    }
    if (-not (Get-Command pwsh -ErrorAction SilentlyContinue)) {
        throw 'pwsh CLI not found on PATH.'
    }
}

function Invoke-DgxHeadSsh {
    param([Parameter(Mandatory = $true)][string]$Command)

    $output = & pwsh -NoProfile -NonInteractive -File $SshHelperPath -Node $Node -Command $Command
    if ($LASTEXITCODE -ne 0) {
        throw "DGX Spark ($Node) SSH command failed (exit $LASTEXITCODE): $Command"
    }
    return $output
}

function Start-DgxSshStdinProcess {
    param([Parameter(Mandatory = $true)][string]$RemoteCommand)

    $psi = [System.Diagnostics.ProcessStartInfo]::new()
    $psi.FileName = 'pwsh'
    $psi.UseShellExecute = $false
    $psi.RedirectStandardInput = $true
    $psi.RedirectStandardOutput = $true
    $psi.RedirectStandardError = $true
    $psi.CreateNoWindow = $true
    [void]$psi.ArgumentList.Add('-NoProfile')
    [void]$psi.ArgumentList.Add('-NonInteractive')
    [void]$psi.ArgumentList.Add('-File')
    [void]$psi.ArgumentList.Add($SshHelperPath)
    [void]$psi.ArgumentList.Add('-Node')
    [void]$psi.ArgumentList.Add($Node)
    [void]$psi.ArgumentList.Add('-Command')
    [void]$psi.ArgumentList.Add($RemoteCommand)

    $proc = [System.Diagnostics.Process]::new()
    $proc.StartInfo = $psi
    [void]$proc.Start()

    $stdoutTask = $proc.StandardOutput.ReadToEndAsync()
    $stderrTask = $proc.StandardError.ReadToEndAsync()

    return [pscustomobject]@{
        Process    = $proc
        StdoutTask = $stdoutTask
        StderrTask = $stderrTask
    }
}

function Complete-DgxSshStdinProcess {
    param([Parameter(Mandatory = $true)]$Handle)

    $Handle.Process.StandardInput.BaseStream.Flush()
    $Handle.Process.StandardInput.Close()
    $Handle.Process.WaitForExit()
    $stdout = $Handle.StdoutTask.GetAwaiter().GetResult()
    $stderr = $Handle.StderrTask.GetAwaiter().GetResult()

    if (-not [string]::IsNullOrWhiteSpace($stdout)) {
        Write-Host $stdout.TrimEnd()
    }
    if ($Handle.Process.ExitCode -ne 0) {
        if (-not [string]::IsNullOrWhiteSpace($stderr)) {
            Write-Host $stderr.TrimEnd() -ForegroundColor Red
        }
        throw "Remote SSH stream command failed with exit code $($Handle.Process.ExitCode)."
    }
}

function Resolve-LanBackendUrl {
    if (-not [string]::IsNullOrWhiteSpace($BackendUrl)) {
        return $BackendUrl.TrimEnd('/')
    }

    try {
        $route = Find-NetRoute -RemoteIPAddress $DgxHeadIp -ErrorAction Stop | Select-Object -First 1
        if ($route -and $route.IPAddress) {
            return "http://$($route.IPAddress):8081"
        }
    } catch {
        # Fallback below if Find-NetRoute is unavailable
    }

    $candidates = Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
        Where-Object {
            $_.IPAddress -notlike '127.*' -and
            $_.IPAddress -notlike '169.254.*' -and
            $_.AddressState -eq 'Preferred'
        } |
        Sort-Object -Property InterfaceMetric

    $preferred = $candidates | Select-Object -First 1
    if (-not $preferred) {
        throw 'Could not auto-detect LAN IPv4 address for Windows host. Pass -BackendUrl http://<host-ip>:8081 explicitly.'
    }
    return "http://$($preferred.IPAddress):8081"
}

function Invoke-BuildAction {
    Write-Host "[1/4] Building linux/arm64 CUDA image ($ImageName) via Docker Buildx..." -ForegroundColor Cyan
    $env:DOCKER_BUILDKIT = '1'
    & docker buildx build --platform linux/arm64 --load -t $ImageName -f runner/Dockerfile runner
    if ($LASTEXITCODE -ne 0) {
        throw 'Docker buildx build failed.'
    }
    Write-Host "[ok] Built image $ImageName for linux/arm64." -ForegroundColor Green
}

function Invoke-PushImageAction {
    Write-Host "[2/4] Checking local and remote image state for $ImageName..." -ForegroundColor Cyan
    $localId = (& docker image inspect $ImageName --format '{{.Id}}')
    if ($LASTEXITCODE -ne 0 -or [string]::IsNullOrWhiteSpace($localId)) {
        throw "Local image '$ImageName' not found. Run '.\scripts\deploy-dgx-runner.ps1 Build' first."
    }
    $localId = $localId.Trim()

    if (-not $ForcePush) {
        $remoteId = (Invoke-DgxHeadSsh "docker image inspect '$ImageName' --format '{{.Id}}' 2>/dev/null || true" | Out-String).Trim()
        if ($remoteId -eq $localId) {
            Write-Host "[ok] DGX Spark head already has up-to-date $ImageName ($localId). Skipping transfer." -ForegroundColor Green
            return
        }
    }

    Write-Host "[push] Streaming gzipped image '$ImageName' over SSH to DGX Spark head..." -ForegroundColor Cyan
    $sshHandle = Start-DgxSshStdinProcess -RemoteCommand 'gzip -dc | docker load'

    $savePsi = [System.Diagnostics.ProcessStartInfo]::new()
    $savePsi.FileName = 'docker'
    $savePsi.UseShellExecute = $false
    $savePsi.RedirectStandardOutput = $true
    $savePsi.RedirectStandardError = $true
    $savePsi.CreateNoWindow = $true
    [void]$savePsi.ArgumentList.Add('save')
    [void]$savePsi.ArgumentList.Add($ImageName)

    $saveProc = [System.Diagnostics.Process]::new()
    $saveProc.StartInfo = $savePsi
    [void]$saveProc.Start()
    $saveErrTask = $saveProc.StandardError.ReadToEndAsync()

    $gzip = [System.IO.Compression.GZipStream]::new(
        $sshHandle.Process.StandardInput.BaseStream,
        [System.IO.Compression.CompressionLevel]::Fastest,
        $true
    )

    $buffer = [byte[]]::new(4MB)
    [long]$rawBytes = 0
    $lastReport = [datetime]::UtcNow
    try {
        while (($read = $saveProc.StandardOutput.BaseStream.Read($buffer, 0, $buffer.Length)) -gt 0) {
            $gzip.Write($buffer, 0, $read)
            $rawBytes += $read
            if (([datetime]::UtcNow - $lastReport).TotalSeconds -ge 10) {
                $mb = [math]::Round($rawBytes / 1MB, 1)
                Write-Host "  streamed ${mb} MiB (uncompressed docker save)..." -ForegroundColor DarkGray
                $lastReport = [datetime]::UtcNow
            }
        }
        $gzip.Dispose()
    } finally {
        $saveProc.WaitForExit()
    }

    $saveErr = $saveErrTask.GetAwaiter().GetResult()
    if ($saveProc.ExitCode -ne 0) {
        throw "docker save failed: $saveErr"
    }

    Complete-DgxSshStdinProcess -Handle $sshHandle
    $totalMb = [math]::Round($rawBytes / 1MB, 1)
    Write-Host "[ok] Loaded $ImageName onto DGX Spark head (${totalMb} MiB raw image stream)." -ForegroundColor Green
}

function Invoke-DownloadModelsAction {
    $resolvedBackend = Resolve-LanBackendUrl
    $mirrorUrl = "$resolvedBackend/models-cache"
    Write-Host "[models] Downloading verified .safetensors models inside container into persistent volume on DGX Spark head (mirror=$mirrorUrl)..." -ForegroundColor Cyan
    $targets = @($Models | Where-Object { -not [string]::IsNullOrWhiteSpace($_) })
    if ($targets.Count -eq 0 -and -not [string]::IsNullOrWhiteSpace($BootstrapModels)) {
        $targets = @($BootstrapModels -split ',' | ForEach-Object { $_.Trim() } | Where-Object { $_ })
    }
    foreach ($entry in $targets) {
        $parts = $entry -split ':', 2
        $family = $parts[0].Trim()
        $quant = if ($parts.Count -gt 1) { $parts[1].Trim() } else { '' }
        $cmdArgs = if ($quant) { "install-model '$family' '$quant'" } else { "install-model '$family'" }
        Write-Host "  downloading $entry into ${RemoteModelsDir}..." -ForegroundColor DarkGray
        Invoke-DgxHeadSsh "mkdir -p '$RemoteModelsDir' '$RemoteEnclaveDir' && docker run --rm --gpus all --network host -e 'RTI_BACKEND_URL=$resolvedBackend' -e 'RTI_MODEL_MIRROR_URL=$mirrorUrl' -e 'RTI_RUNNER_UID=$RunnerUid' -e 'RTI_RUNNER_REFRESH_TOKEN=$RefreshToken' -v '${RemoteModelsDir}:/models' -v '${RemoteEnclaveDir}:/data/enclave' '$ImageName' $cmdArgs" | ForEach-Object { Write-Host $_ }
    }
    Write-Host "[ok] Model downloads completed in persistent volume $RemoteModelsDir." -ForegroundColor Green
}

function Invoke-SyncModelsAction {
    Write-Host "[3/4] Auditing local .safetensors models for sync to DGX Spark head..." -ForegroundColor Cyan
    $localModelsRoot = Join-Path $repoRoot 'models'
    if (-not (Test-Path $localModelsRoot)) {
        throw "Local models directory not found: $localModelsRoot"
    }

    $localFiles = @()
    foreach ($family in $Models) {
        $familyDir = Join-Path $localModelsRoot $family
        if (-not (Test-Path $familyDir)) {
            Write-Host "[warn] Model directory not found, skipping: $familyDir" -ForegroundColor Yellow
            continue
        }
        $candidates = Get-ChildItem -Path $familyDir -Recurse -File
        foreach ($f in $candidates) {
            $rel = [System.IO.Path]::GetRelativePath($localModelsRoot, $f.FullName).Replace('\', '/')
            if ($rel -match '(^|/)\.cache(/|$)') { continue }
            $ext = $f.Extension.ToLowerInvariant()
            if ($BlockedWeightExts -contains $ext) {
                throw "Security Policy Violation: Legacy or unsafe file extension blocked by AGENTS.md: $rel"
            }
            if ($ext -eq '.safetensors' -or ($AllowedConfigExts -contains $ext)) {
                $localFiles += [pscustomobject]@{
                    RelPath = $rel
                    Length  = [long]$f.Length
                }
            }
        }
    }

    if ($localFiles.Count -eq 0) {
        Write-Host '[warn] No eligible .safetensors models or configs found to sync.' -ForegroundColor Yellow
        return
    }

    $remoteListingRaw = Invoke-DgxHeadSsh "mkdir -p '$RemoteModelsDir' && find '$RemoteModelsDir' -type f -printf '%P\t%s\n' 2>/dev/null || true"
    $remoteSizes = @{}
    foreach ($line in ($remoteListingRaw -split "`r?`n")) {
        if ([string]::IsNullOrWhiteSpace($line)) { continue }
        $parts = $line -split "`t", 2
        if ($parts.Count -eq 2) {
            $remoteSizes[$parts[0].Trim()] = [long]$parts[1].Trim()
        }
    }

    $toSync = @()
    [long]$bytesToSend = 0
    foreach ($item in $localFiles) {
        if ($remoteSizes.ContainsKey($item.RelPath) -and $remoteSizes[$item.RelPath] -eq $item.Length) {
            Write-Host "  [skip] $($item.RelPath) ($([math]::Round($item.Length / 1MB, 1)) MiB already matches)" -ForegroundColor DarkGray
        } else {
            $toSync += $item
            $bytesToSend += $item.Length
        }
    }

    if ($toSync.Count -eq 0) {
        Write-Host "[ok] All requested .safetensors model files are already up to date on DGX Spark head." -ForegroundColor Green
        return
    }

    $totalGb = [math]::Round($bytesToSend / 1GB, 2)
    Write-Host "[sync] Streaming $($toSync.Count) file(s) (${totalGb} GiB) over SSH tar stream..." -ForegroundColor Cyan

    $relPaths = @($toSync | ForEach-Object { $_.RelPath })
    $sshHandle = Start-DgxSshStdinProcess -RemoteCommand "mkdir -p '$RemoteModelsDir' && tar -xf - -C '$RemoteModelsDir'"

    $tarPsi = [System.Diagnostics.ProcessStartInfo]::new()
    $tarPsi.FileName = 'tar.exe'
    $tarPsi.UseShellExecute = $false
    $tarPsi.RedirectStandardOutput = $true
    $tarPsi.RedirectStandardError = $true
    $tarPsi.CreateNoWindow = $true
    [void]$tarPsi.ArgumentList.Add('-cf')
    [void]$tarPsi.ArgumentList.Add('-')
    [void]$tarPsi.ArgumentList.Add('-C')
    [void]$tarPsi.ArgumentList.Add($localModelsRoot)
    foreach ($rp in $relPaths) {
        [void]$tarPsi.ArgumentList.Add($rp)
    }

    $tarProc = [System.Diagnostics.Process]::new()
    $tarProc.StartInfo = $tarPsi
    [void]$tarProc.Start()
    $tarErrTask = $tarProc.StandardError.ReadToEndAsync()

    $buffer = [byte[]]::new(4MB)
    [long]$sentBytes = 0
    $lastReport = [datetime]::UtcNow
    try {
        while (($read = $tarProc.StandardOutput.BaseStream.Read($buffer, 0, $buffer.Length)) -gt 0) {
            $sshHandle.Process.StandardInput.BaseStream.Write($buffer, 0, $read)
            $sentBytes += $read
            if (([datetime]::UtcNow - $lastReport).TotalSeconds -ge 10) {
                $gbDone = [math]::Round($sentBytes / 1GB, 2)
                Write-Host "  streamed ${gbDone} / ${totalGb} GiB..." -ForegroundColor DarkGray
                $lastReport = [datetime]::UtcNow
            }
        }
    } finally {
        $tarProc.WaitForExit()
    }

    $tarErr = $tarErrTask.GetAwaiter().GetResult()
    if ($tarProc.ExitCode -ne 0) {
        throw "tar.exe failed: $tarErr"
    }

    Complete-DgxSshStdinProcess -Handle $sshHandle
    Write-Host "[ok] Synced $($toSync.Count) model file(s) (${totalGb} GiB) to $RemoteModelsDir." -ForegroundColor Green
}

function Invoke-DeployAction {
    $resolvedBackend = Resolve-LanBackendUrl
    Write-Host "[4/4] Deploying $ContainerName on DGX Spark head (backend=$resolvedBackend, runner=$RunnerName)..." -ForegroundColor Cyan

    $health = Invoke-DgxHeadSsh "curl -fsS --max-time 5 '$resolvedBackend/healthz'"
    Write-Host "[ok] Control-plane reachable from DGX Spark head: $health" -ForegroundColor Green

    $envLines = @(
        "RTI_BACKEND_URL=$resolvedBackend"
        "RTI_MODEL_MIRROR_URL=$resolvedBackend/models-cache"
        "RTI_TOKEN_URL=$resolvedBackend/auth/token"
        "RTI_RUNNER_NAME=$RunnerName"
        "RTI_RUNNER_UID=$RunnerUid"
        "RTI_RUNNER_REFRESH_TOKEN=$RefreshToken"
        "RTI_MODELS_DIR=/models"
        "RTI_ENCLAVE_DIR=/data/enclave"
        "RTI_STATE_DIR=/data/state"
    )
    if ($env:RTI_FIREBASE_PROJECT_ID) { $envLines += "RTI_FIREBASE_PROJECT_ID=$($env:RTI_FIREBASE_PROJECT_ID)" }
    if ($env:RTI_FIREBASE_AUTH_DOMAIN) { $envLines += "RTI_FIREBASE_AUTH_DOMAIN=$($env:RTI_FIREBASE_AUTH_DOMAIN)" }
    if ($env:RTI_FIREBASE_API_KEY) { $envLines += "RTI_FIREBASE_API_KEY=$($env:RTI_FIREBASE_API_KEY)" }
    if (-not [string]::IsNullOrWhiteSpace($BootstrapModels)) {
        $envLines += "RTI_BOOTSTRAP_MODELS=$BootstrapModels"
    }
    if ($AutoUnloadModels) {
        $envLines += 'RTI_AUTO_UNLOAD_MODELS=true'
    }
    $envPayload = ($envLines -join "`n") + "`n"
    $envBytes = [System.Text.Encoding]::UTF8.GetBytes($envPayload)

    $envHandle = Start-DgxSshStdinProcess -RemoteCommand "mkdir -p '$RemoteStateDir' '$RemoteEnclaveDir' '$RemoteModelsDir' && chmod 700 '$RemoteStateDir' && umask 077 && cat > '$RemoteStateDir/runner.env' && chmod 600 '$RemoteStateDir/runner.env'"
    $envHandle.Process.StandardInput.BaseStream.Write($envBytes, 0, $envBytes.Length)
    Complete-DgxSshStdinProcess -Handle $envHandle

    $extraArgs = if ($AutoUnloadModels) { ' --auto-unload-models' } else { '' }
    $runCmd = @(
        "docker rm -f '$ContainerName' >/dev/null 2>&1 || true"
        "docker run -d --name '$ContainerName' --restart unless-stopped --gpus all --network host -v '${RemoteModelsDir}:/models' -v '${RemoteEnclaveDir}:/data/enclave' -v '${RemoteStateDir}:/data/state' --env-file '$RemoteStateDir/runner.env' '$ImageName' --headless$extraArgs"
    ) -join ' && '

    $containerId = (Invoke-DgxHeadSsh $runCmd | Out-String).Trim()
    Write-Host "[ok] Started $ContainerName ($containerId) on DGX Spark head." -ForegroundColor Green
}

function Invoke-StatusAction {
    Write-Host '=== DGX Spark Head Container & GPU ===' -ForegroundColor Cyan
    Invoke-DgxHeadSsh "docker ps -a --filter name=^/${ContainerName}$ --format 'table {{.Names}}\t{{.Status}}\t{{.Image}}' && echo '---' && nvidia-smi --query-gpu=name,driver_version,utilization.gpu,temperature.gpu --format=csv,noheader" | ForEach-Object { Write-Host $_ }

    Write-Host ''
    Write-Host '=== Local Control-Plane Registered Runners ===' -ForegroundColor Cyan
    try {
        $runners = Invoke-RestMethod -Uri 'http://127.0.0.1:8081/runners' -Headers @{ 'Authorization' = 'Bearer test-token:local-user'; 'x-rti-tenant-id' = 'default-tenant' } -TimeoutSec 5
        $runners | Select-Object id, name, status, last_seen | Format-Table -AutoSize
    } catch {
        Write-Host "[warn] Could not query http://127.0.0.1:8081/runners: $($_.Exception.Message)" -ForegroundColor Yellow
    }
}

Assert-Prerequisites

switch ($Action) {
    'Build' { Invoke-BuildAction }
    'PushImage' { Invoke-PushImageAction }
    'DownloadModels' { Invoke-DownloadModelsAction }
    'SyncModels' { Invoke-SyncModelsAction }
    'Deploy' { Invoke-DeployAction }
    'All' {
        Invoke-BuildAction
        Invoke-PushImageAction
        Invoke-DeployAction
        Invoke-StatusAction
    }
    'Status' { Invoke-StatusAction }
    'Logs' {
        Invoke-DgxHeadSsh "docker logs --tail=$LogTail '$ContainerName'" | ForEach-Object { Write-Host $_ }
    }
    'Stop' {
        Invoke-DgxHeadSsh "docker rm -f '$ContainerName' >/dev/null 2>&1 || true"
        Write-Host "[ok] Stopped and removed $ContainerName on DGX Spark head (models & state preserved)." -ForegroundColor Green
    }
}
